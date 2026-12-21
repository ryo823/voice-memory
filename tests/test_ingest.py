import os
import json
import math
import sqlite3
import struct
import wave
from pathlib import Path

import anyio
import pytest

from test_mcp_server import data, params
from mcp import Client

from voice_memory import database as db
from voice_memory.ingest import pipeline
from voice_memory.ingest.audio import InvalidAudioError
from voice_memory.ingest.pipeline import IngestError, process_file
from voice_memory.ingest.summarize import Summary, SummarizeError, parse_summary
from voice_memory.ingest.transcribe import TranscribeError


def make_wav(path: Path, seconds=1.0, freq=440):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / 16000)))
                               for i in range(int(16000 * seconds))))
    return path


class FakeSTT:
    def __init__(self, text="Firebaseの認証方式について話した。Googleログインを採用する。", fail=None):
        self.text, self.fail, self.calls = text, fail, 0

    def transcribe(self, path):
        self.calls += 1
        if self.fail:
            raise self.fail
        return self.text


class FakeLLM:
    def __init__(self, fail=None, tags=("firebase", "認証")):
        self.fail, self.tags, self.calls, self.seen_tags = fail, tags, 0, None

    def summarize(self, transcript, existing_tags):
        self.calls += 1
        self.seen_tags = existing_tags
        if self.fail:
            raise self.fail
        return Summary("認証方式の決定", "決定事項: Googleログイン", list(self.tags))


@pytest.fixture
def env(tmp_path, db_path):
    return dict(db_path=db_path, recordings=tmp_path / "rec"), make_wav(tmp_path / "a.wav")


def run(f, env_, stt=None, llm=None):
    kw, _ = env_
    return process_file(f, stt or FakeSTT(), llm, **kw)


def ingest_row(db_path):
    c = db.connect(db_path)
    return dict(c.execute("SELECT * FROM ingested_files").fetchone())


def test_happy_path_saves_everything(env):
    kw, f = env
    db.save_memory("既存", "x", tags=["firebase"], db_path=kw["db_path"])
    llm = FakeLLM()
    r = run(f, env, llm=llm)
    assert r["status"] == "done"
    m = db.get_memory(r["memory_id"], kw["db_path"])
    assert m["transcript"].startswith("Firebase")
    assert m["summary"] == "決定事項: Googleログイン"
    assert m["tags"] == ["firebase", "認証"]
    assert m["source"] == "audio-ingest"
    assert (kw["recordings"] / m["audio_path"]).is_file()
    assert "firebase" in llm.seen_tags  # existing tags offered for reuse
    assert {t["name"]: t["count"] for t in db.list_tags(kw["db_path"])}["firebase"] == 2
    assert f.exists()


def test_found_via_mcp_tools(env):
    kw, f = env
    r = run(f, env, llm=FakeLLM())

    async def go():
        async with Client(params(kw["db_path"])) as c:
            s = data(await c.call_tool("search_voice_memories", {"query": "Googleログイン"}))
            assert s["count"] == 1 and s["results"][0]["id"] == r["memory_id"]
            g = data(await c.call_tool("get_voice_memory", {"memory_id": r["memory_id"]}))
            assert g["memory"]["audio_path"] == r["audio_path"]
    anyio.run(go)


def test_ingest_into_db_without_fts_indexes_old_and_new(env):
    kw, f = env
    db.save_memory("既存の記録", "旧データの本文", db_path=kw["db_path"])
    with sqlite3.connect(kw["db_path"]) as c:
        c.execute("DROP TABLE memories_fts")  # DB created before FTS; ingest runs before init
    r = run(f, env, llm=FakeLLM())
    assert r["status"] == "done"
    assert [x["title"] for x in db.search_memories("旧データ", db_path=kw["db_path"])] == ["既存の記録"]
    assert [x["id"] for x in db.search_memories("Googleログイン", db_path=kw["db_path"])] == [r["memory_id"]]
    with sqlite3.connect(kw["db_path"]) as c:
        assert c.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0] == 2


def test_duplicate_is_skipped(env):
    kw, f = env
    stt = FakeSTT()
    first = run(f, env, stt, FakeLLM())
    copy = f.with_name("renamed.wav"); copy.write_bytes(f.read_bytes())
    second = run(copy, env, stt, FakeLLM())
    assert second["status"] == "skipped" and second["memory_id"] == first["memory_id"]
    assert stt.calls == 1
    assert len(db.recent_memories(db_path=kw["db_path"])) == 1


def test_stt_failure_keeps_file_and_retry_works(env):
    kw, f = env
    with pytest.raises(IngestError):
        run(f, env, FakeSTT(fail=TranscribeError("boom")), FakeLLM())
    assert f.exists()
    assert list(kw["recordings"].rglob("*.wav"))  # stored copy kept
    assert ingest_row(kw["db_path"])["status"] == "failed"
    assert db.recent_memories(db_path=kw["db_path"]) == []
    assert run(f, env, FakeSTT(), FakeLLM())["status"] == "done"


def test_summary_failure_resumes_without_retranscribing(env):
    kw, f = env
    stt = FakeSTT()
    with pytest.raises(IngestError):
        run(f, env, stt, FakeLLM(fail=SummarizeError("rate limit")))
    assert ingest_row(kw["db_path"])["status"] == "transcribed"
    assert db.recent_memories(db_path=kw["db_path"]) == []
    assert run(f, env, stt, FakeLLM())["status"] == "done"
    assert stt.calls == 1


def test_no_summarizer_stores_transcript_only(env):
    kw, f = env
    r = run(f, env, llm=None)
    m = db.get_memory(r["memory_id"], kw["db_path"])
    assert m["summary"] == "" and m["tags"] == [] and m["transcript"]
    assert m["title"].startswith("a ")


def test_empty_transcript_is_failure(env):
    kw, f = env
    with pytest.raises(IngestError, match="empty"):
        run(f, env, FakeSTT(text="  "), FakeLLM())
    assert ingest_row(kw["db_path"])["status"] == "failed"


def test_db_error_rolls_back_atomically(env, monkeypatch):
    kw, f = env
    orig = db.save_memory

    def broken(*a, conn=None, **k):
        orig(*a, conn=conn, **k)  # insert succeeds inside the transaction...
        raise sqlite3.OperationalError("disk full")  # ...then the transaction fails
    monkeypatch.setattr(pipeline.db, "save_memory", broken)
    with pytest.raises(IngestError):
        run(f, env, FakeSTT(), FakeLLM())
    assert db.recent_memories(db_path=kw["db_path"]) == []  # rolled back
    assert ingest_row(kw["db_path"])["status"] == "transcribed"
    monkeypatch.undo()
    assert run(f, env, FakeSTT(), FakeLLM())["status"] == "done"


def test_empty_and_unsupported_files(env, tmp_path):
    kw, _ = env
    empty = tmp_path / "e.wav"; empty.write_bytes(b"")
    junk = tmp_path / "j.wav"; junk.write_bytes(b"not audio at all" * 100)
    for bad in (empty, junk, tmp_path / "missing.wav"):
        with pytest.raises(InvalidAudioError):
            run(bad, env)
    assert not kw["recordings"].exists() or not list(kw["recordings"].rglob("*.*"))


def test_stale_processing_is_taken_over_fresh_is_skipped(env):
    kw, f = env
    with pytest.raises(IngestError):
        run(f, env, FakeSTT(fail=TranscribeError("x")), FakeLLM())
    c = db.connect(kw["db_path"])
    c.execute("UPDATE ingested_files SET status='processing'"); c.commit()
    r = run(f, env, FakeSTT(), FakeLLM())
    assert r["status"] == "skipped" and r["reason"] == "processing"  # deferral, not terminal
    c.execute("UPDATE ingested_files SET updated_at='2000-01-01T00:00:00+00:00'"); c.commit()
    assert run(f, env, FakeSTT(), FakeLLM())["status"] == "done"


def test_parse_summary_tolerates_bad_tags_and_fences():
    s = parse_summary('```json\n{"title":"t","summary":"s","tags":"oops"}\n```')
    assert (s.title, s.summary, s.tags) == ("t", "s", [])
    s = parse_summary('{"title":"t","summary":"s","tags":["a","a"," b ","c","d","e","f"]}')
    assert s.tags == ["a", "b", "c", "d", "e"]
    with pytest.raises(SummarizeError):
        parse_summary("no json")


def test_api_key_never_logged(env, monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SECRET")
    kw, f = env
    with pytest.raises(IngestError):
        run(f, env, FakeSTT(fail=TranscribeError("boom")), FakeLLM())
    assert "SECRET" not in caplog.text


# --- clip_sync ---
def _fake_clip(tmp_path, clip_state="IDLE", sessions=("20261024115101",), fetch_ok=True, charging=False,
               battery=72, duration=0, ble=None):
    """ble: one (parts_on_disk_after, total) per BLE helper call; None = helper fails hard (rc 3, no output)."""
    import json
    import subprocess
    from voice_memory.ingest import clip_sync

    calls = []
    box = {"state": clip_state}
    ble_plan = list(ble or [])

    def runner(cmd, timeout):
        calls.append(cmd)
        name = cmd[0]
        if cmd[1].endswith("clip_ble_sync.py"):
            if not ble_plan:
                return subprocess.CompletedProcess(cmd, 3, "", "boom")
            parts, total = ble_plan.pop(0)
            d = Path(cmd[4])
            d.mkdir(parents=True, exist_ok=True)
            before = len(list(d.glob("[0-9][0-9][0-9][0-9].opus")))
            for i in range(1, parts + 1):
                (d / f"{i:04d}.opus").write_bytes(b"o")
            done = parts >= total
            if done:
                (d / f"{cmd[3]}.ogg").write_bytes(b"x")
            rep = {"complete": done, "files_before": before, "files_after": max(parts, before), "total": total}
            return subprocess.CompletedProcess(cmd, 0 if done else 2, "noise\n" + json.dumps(rep), "")
        if cmd[1].endswith("clip_control.py"):
            if box["state"] is None:
                return subprocess.CompletedProcess(cmd, 1, "", "ConnectionError")
            if cmd[3] == "stop" and box["state"] == "RECORDING":
                box["state"] = "IDLE"
            if cmd[3] == "start" and box["state"] == "IDLE":
                box["state"] = "RECORDING"
            out = json.dumps({"state": box["state"], "charging": charging, "battery": battery, "duration": duration})
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if name.endswith("clip_wifi_sync.sh"):
            if fetch_ok:
                d = tmp_path / "recordings" / "Clip" / cmd[1]
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{cmd[1]}.ogg").write_bytes(b"x")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        out = f"Sessions: {len(sessions)}\n" + "".join(f"  {s}: 1 files, 155.5 KB\n" for s in sessions)
        return subprocess.CompletedProcess(cmd, 0, out, "")

    return clip_sync.Clip(runner=runner, sdk=tmp_path), calls


def test_clip_sync_ingests_new_session_once(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path)
    state, ingested = {}, []
    ingest = lambda p: ingested.append(p) or {"memory_id": "m1"}
    r = clip_sync.sync(clip, state, ingest, Path("clip_wifi_sync.sh"))
    assert r["done"] == ["20261024115101"] and len(ingested) == 1
    assert state["20261024115101"]["status"] == "done"
    n = len(calls)
    r = clip_sync.sync(clip, state, ingest, Path("clip_wifi_sync.sh"))  # second run: nothing new
    assert r["new"] == [] and len(ingested) == 1
    assert not any(c[0].endswith("clip_wifi_sync.sh") for c in calls[n:])


def test_clip_sync_quiet_when_out_of_range_or_recording(tmp_path):
    from voice_memory.ingest import clip_sync

    for st in (None, "RECORDING"):
        clip, calls = _fake_clip(tmp_path, clip_state=st, charging=True)
        r = clip_sync.sync(clip, {}, lambda p: {}, Path("s.sh"), follow_charger=False)
        assert r["new"] == [] and not any(c[0].endswith("s.sh") for c in calls)
    for st in (None, "WIFI_SYNC"):
        clip, calls = _fake_clip(tmp_path, clip_state=st)
        r = clip_sync.sync(clip, {}, lambda p: {}, Path("s.sh"))
        assert r["new"] == [] and not any(c[0].endswith("s.sh") for c in calls)


def test_clip_sync_ignored_and_retry_limit(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, _ = _fake_clip(tmp_path, sessions=("20261024032642", "20261024115101"), fetch_ok=False)
    state = {"20261024032642": {"status": "ignored"}}
    for _ in range(clip_sync.MAX_ATTEMPTS + 2):
        r = clip_sync.sync(clip, state, lambda p: {}, Path("s.sh"), follow_charger=False)
    assert state["20261024115101"]["attempts"] == clip_sync.MAX_ATTEMPTS
    assert state["20261024115101"]["status"] == "failed" and r["new"] == []
    assert "20261024032642" not in r["new"]


def test_clip_sync_dry_run_changes_nothing(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path)
    state = {}
    r = clip_sync.sync(clip, state, lambda p: {}, Path("s.sh"), dry_run=True)
    assert r["new"] == ["20261024115101"] and state == {}
    assert not any(c[0].endswith("s.sh") for c in calls)


def test_clip_sync_stops_recording_on_charger_then_fetches(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path, clip_state="RECORDING", charging=True)
    r = clip_sync.sync(clip, {}, lambda p: {"memory_id": "m1"}, Path("clip_wifi_sync.sh"))
    assert r["stopped"] is True and r["done"] == ["20261024115101"]
    assert [c[3] for c in calls if c[1].endswith("clip_control.py")] == ["state", "stop"]  # still charging: no restart


def test_clip_sync_stops_long_recording_with_full_battery_even_if_not_charging(tmp_path):
    from voice_memory.ingest import clip_sync

    ctl = lambda calls: [c[3] for c in calls if c[1].endswith("clip_control.py")]
    clip, calls = _fake_clip(tmp_path, clip_state="RECORDING", battery=100, duration=72000)
    r = clip_sync.sync(clip, {}, lambda p: {"memory_id": "m1"}, Path("clip_wifi_sync.sh"))
    assert r["stopped"] is True and r["done"] == ["20261024115101"] and r["resumed"] is True
    assert ctl(calls) == ["state", "stop", "start"]
    assert any(c[-2:] == ["wifi", "off"] for c in calls)  # AP closed before recording restarts
    for kw in ({"battery": 79, "duration": 72000}, {"battery": 100, "duration": 600}):  # low battery / short
        clip, calls = _fake_clip(tmp_path, clip_state="RECORDING", **kw)
        r = clip_sync.sync(clip, {}, lambda p: {}, Path("clip_wifi_sync.sh"))
        assert ctl(calls) == ["state"] and r["clip"] == "RECORDING"


def test_clip_sync_resumes_recording_off_charger(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path, clip_state="IDLE", charging=False)
    r = clip_sync.sync(clip, {}, lambda p: {"memory_id": "m1"}, Path("clip_wifi_sync.sh"))
    assert r["resumed"] is True
    assert [c[3] for c in calls if c[1].endswith("clip_control.py")] == ["state", "start"]
    clip, calls = _fake_clip(tmp_path, clip_state="IDLE", charging=True)  # on the charger: left idle
    r = clip_sync.sync(clip, {}, lambda p: {}, Path("clip_wifi_sync.sh"))
    assert "resumed" not in r and not any(c[3] == "start" for c in calls if c[1].endswith("clip_control.py"))


def test_clip_fetch_nonzero_exit_and_stale_ogg_are_failures(tmp_path):
    import subprocess
    from voice_memory.ingest import clip_sync

    s = "20261024115101"
    d = tmp_path / "recordings" / "Clip" / s
    d.mkdir(parents=True)
    (d / f"{s}.ogg").write_bytes(b"partial")  # left behind by an earlier, interrupted attempt

    seen = {}

    def runner(cmd, timeout):
        seen["existed_at_start"] = (d / f"{s}.ogg").exists()
        return subprocess.CompletedProcess(cmd, 124, "timeout", "")

    clip = clip_sync.Clip(runner=runner, sdk=tmp_path)
    assert clip.fetch(s, Path("x.sh")) is None  # script failed: even a written file is not trusted
    assert seen["existed_at_start"] is False  # stale file was removed before the fetch

    def writes_then_fails(cmd, timeout):
        (d / f"{s}.ogg").write_bytes(b"cut off")
        return subprocess.CompletedProcess(cmd, 124, "", "")

    assert clip_sync.Clip(runner=writes_then_fails, sdk=tmp_path).fetch(s, Path("x.sh")) is None


def test_clip_sync_failed_fetch_still_resumes_recording(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path, clip_state="IDLE", charging=False, fetch_ok=False)
    state = {}
    r = clip_sync.sync(clip, state, lambda p: {}, Path("clip_wifi_sync.sh"))
    assert r["failed"] == ["20261024115101"] and r["resumed"] is True
    assert state["20261024115101"]["status"] == "failed"


S = "20261024115101"


def _ble_calls(calls):
    return [c for c in calls if c[1].endswith("clip_ble_sync.py")]


def test_clip_sync_ble_fallback_completes(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path, fetch_ok=False, ble=[(3, 3)])
    state, ingested = {}, []
    r = clip_sync.sync(clip, state, lambda p: ingested.append(p) or {"memory_id": "m1"}, Path("clip_wifi_sync.sh"))
    assert r["done"] == [S] and r["failed"] == [] and r["partial"] == [] and len(ingested) == 1
    assert state[S]["status"] == "done" and state[S]["attempts"] == 1
    assert ingested[0] == tmp_path / "recordings" / "Clip" / S / f"{S}.ogg"
    (cmd,) = _ble_calls(calls)  # Wi-Fi was tried first, then exactly one BLE call that never deletes anything
    assert cmd[2:5] == [clip.mac, S, str(tmp_path / "recordings" / "Clip" / S)]
    assert [c[0] for c in calls].index("clip_wifi_sync.sh") < calls.index(cmd)
    clip_sync.sync(clip, state, lambda p: ingested.append(p) or {}, Path("clip_wifi_sync.sh"))
    assert len(ingested) == 1 and len(_ble_calls(calls)) == 1  # done: not fetched again


def test_clip_sync_ble_partial_with_progress_keeps_session_pending(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path, fetch_ok=False, ble=[(2, 5), (4, 5), (5, 5)])
    state, ingested = {}, []
    ingest = lambda p: ingested.append(p) or {"memory_id": "m1"}
    for n in (1, 2):  # more than MAX_ATTEMPTS-1 partial runs never spend an attempt
        r = clip_sync.sync(clip, state, ingest, Path("clip_wifi_sync.sh"), follow_charger=False)
        assert r["partial"] == [S] and r["failed"] == [] and r["done"] == [] and ingested == []
        assert state[S].get("attempts") == 0 and state[S].get("status") is None
        assert not (tmp_path / "recordings" / "Clip" / S / f"{S}.ogg").exists()
    assert state[S]["ble_files"] == 4 and state[S]["ble_total"] == 5
    r = clip_sync.sync(clip, state, ingest, Path("clip_wifi_sync.sh"), follow_charger=False)  # next run: Wi-Fi first again, then BLE resume completes
    assert r["done"] == [S] and r["partial"] == [] and len(ingested) == 1
    assert state[S]["status"] == "done" and len(_ble_calls(calls)) == 3
    assert sum(c[0].endswith("clip_wifi_sync.sh") for c in calls) == 3


def test_clip_sync_ble_without_progress_or_hard_failure_counts_attempts(tmp_path):
    from voice_memory.ingest import clip_sync

    for ble in ([(0, 5)] * 10, None):  # stalled with nothing new / helper crashes
        clip, calls = _fake_clip(tmp_path, fetch_ok=False, ble=ble)
        state = {}
        for _ in range(clip_sync.MAX_ATTEMPTS + 2):
            r = clip_sync.sync(clip, state, lambda p: {}, Path("clip_wifi_sync.sh"), follow_charger=False)
        assert state[S]["attempts"] == clip_sync.MAX_ATTEMPTS and state[S]["status"] == "failed"
        assert r["new"] == [] and len(_ble_calls(calls)) == clip_sync.MAX_ATTEMPTS
    clip, _ = _fake_clip(tmp_path, fetch_ok=False, ble=[(0, 5)])
    r = clip_sync.sync(clip, {}, lambda p: {}, Path("clip_wifi_sync.sh"), follow_charger=False)
    assert r["failed"] == [S] and r["partial"] == []


def test_clip_sync_ble_stale_progress_does_not_count_as_new_progress(tmp_path):
    from voice_memory.ingest import clip_sync

    d = tmp_path / "recordings" / "Clip" / S
    d.mkdir(parents=True)
    for i in (1, 2):
        (d / f"{i:04d}.opus").write_bytes(b"o")
    clip, _ = _fake_clip(tmp_path, fetch_ok=False, ble=[(2, 5)])  # same two files as before
    state = {}
    r = clip_sync.sync(clip, state, lambda p: {}, Path("clip_wifi_sync.sh"), follow_charger=False)
    assert r["failed"] == [S] and state[S]["attempts"] == 1


def test_clip_sync_ble_kill_switch(tmp_path, monkeypatch):
    from voice_memory.ingest import clip_sync

    monkeypatch.setenv("VOICE_MEMORY_CLIP_BLE_FALLBACK", "0")
    clip, calls = _fake_clip(tmp_path, fetch_ok=False, ble=[(3, 3)])
    state = {}
    r = clip_sync.sync(clip, state, lambda p: {}, Path("clip_wifi_sync.sh"))
    assert r["failed"] == [S] and _ble_calls(calls) == [] and state[S]["attempts"] == 1


def test_clip_sync_ble_not_used_when_wifi_succeeds_or_dry_run(tmp_path):
    from voice_memory.ingest import clip_sync

    clip, calls = _fake_clip(tmp_path, ble=[(3, 3)])
    assert clip_sync.sync(clip, {}, lambda p: {}, Path("clip_wifi_sync.sh"))["done"] == [S] and _ble_calls(calls) == []
    clip, calls = _fake_clip(tmp_path, fetch_ok=False, ble=[(3, 3)])
    clip_sync.sync(clip, {}, lambda p: {}, Path("clip_wifi_sync.sh"), dry_run=True)
    assert _ble_calls(calls) == []


def test_clip_ble_completed_exit_with_incomplete_report_is_not_trusted(tmp_path):
    import subprocess
    from voice_memory.ingest import clip_sync

    d = tmp_path / "recordings" / "Clip" / S
    d.mkdir(parents=True)

    def runner(cmd, timeout):
        if cmd[1].endswith("clip_ble_sync.py"):  # rc 0 + an ogg on disk, but the report says incomplete
            (d / f"{S}.ogg").write_bytes(b"cut off")
            rep = {"complete": False, "files_before": 0, "files_after": 0, "total": 4}
            return subprocess.CompletedProcess(cmd, 0, __import__("json").dumps(rep), "")
        return subprocess.CompletedProcess(cmd, 3, "", "")

    clip = clip_sync.Clip(runner=runner, sdk=tmp_path)
    assert clip.fetch(S, Path("clip_wifi_sync.sh")) is None
    assert not (d / f"{S}.ogg").exists()


def _load_ble_helper():
    import importlib.util
    spec = importlib.util.spec_from_file_location("clip_ble_sync", Path(__file__).parent.parent / "scripts" / "clip_ble_sync.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_helper(tmp_path, total, have=(), delivers=(), convert_ok=True):
    import asyncio
    from types import SimpleNamespace

    h = _load_ble_helper()
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    for i in have:
        (d / f"{i:04d}.opus").write_bytes(b"o")
    (d / f"{S}.ogg").write_bytes(b"stale")
    (d / f"{S}.opus").write_bytes(b"stale")
    started = []

    async def info():
        return SimpleNamespace(files=total, channels=1, sample_rate=16000)

    async def download(start):
        started.append(start)
        for i in delivers:
            (d / f"{i:04d}.opus").write_bytes(b"o")
        (d / f"{S}.opus").write_bytes(b"partial merge")  # what the SDK leaves behind

    def convert(src, dst, rate, ch):
        if convert_ok:
            dst.write_bytes(src.read_bytes())
        return convert_ok

    code, rep = asyncio.run(h.fetch_session(S, d, info, download, convert))
    return h, d, code, rep, started


def test_ble_helper_completes_and_resumes_from_first_missing(tmp_path):
    h, d, code, rep, started = _run_helper(tmp_path, 4, have=(1, 2), delivers=(3, 4))
    assert code == h.EXIT_COMPLETE and rep == {"complete": True, "files_before": 2, "files_after": 4, "total": 4}
    assert started == ["0003.opus"] and (d / f"{S}.ogg").read_bytes() == b"o" * 4


def test_ble_helper_partial_leaves_no_merged_or_ogg_and_reports_progress(tmp_path):
    h, d, code, rep, _ = _run_helper(tmp_path, 4, have=(1,), delivers=(2, 3))
    assert code == h.EXIT_INCOMPLETE and rep == {"complete": False, "files_before": 1, "files_after": 3, "total": 4}
    assert not (d / f"{S}.ogg").exists() and not (d / f"{S}.opus").exists()


def test_ble_helper_gap_is_incomplete_even_if_count_reaches_total(tmp_path):
    h, d, code, rep, started = _run_helper(tmp_path, 3, have=(1, 3, 4), delivers=())
    assert code == h.EXIT_INCOMPLETE and not (d / f"{S}.ogg").exists() and started == ["0002.opus"]


def test_ble_helper_already_complete_skips_download_and_failures_leave_nothing(tmp_path):
    h, d, code, rep, started = _run_helper(tmp_path, 2, have=(1, 2))
    assert code == h.EXIT_COMPLETE and started == []
    (tmp_path / "x").mkdir()
    h, d, code, rep, _ = _run_helper(tmp_path / "x", 2, have=(1, 2), convert_ok=False)
    assert code == h.EXIT_ERROR and not (d / f"{S}.ogg").exists()
    (tmp_path / "y").mkdir()
    h, d, code, rep, _ = _run_helper(tmp_path / "y", 0)
    assert code == h.EXIT_ERROR and rep["complete"] is False


def test_inbox_ingests_once_and_caps_retries(tmp_path):
    from voice_memory.ingest import inbox
    box = tmp_path / "inbox"; (box / "sub").mkdir(parents=True)
    ok, bad = box / "sub" / "a.m4a", box / "b.wav"
    ok.write_bytes(b"x"); bad.write_bytes(b"y")
    (box / ".tmp.m4a").write_bytes(b"z"); (box / "note.txt").write_text("n")
    fresh = box / "new.m4a"; fresh.write_bytes(b"w")
    now = fresh.stat().st_mtime + 10  # `fresh` is still settling; the others are not
    old = now - 1000
    for p in (ok, bad, box / ".tmp.m4a"):
        os.utime(p, (old, old))
    calls = []

    def ingest(p):
        calls.append(p.name)
        if p.name == "b.wav":
            raise IngestError("boom")
        return {"status": "done", "memory_id": 1}

    state = {}
    r = inbox.run(box, state, ingest, now)
    assert r == {"done": ["sub/a.m4a"], "skipped": 0, "deferred": [], "failed": ["b.wav"]}
    for _ in range(5):
        inbox.run(box, state, ingest, now)
    assert calls.count("a.m4a") == 1 and calls.count("b.wav") == inbox.MAX_ATTEMPTS
    bad.write_bytes(b"yy"); os.utime(bad, (old, old))  # changed file gets a fresh budget
    inbox.run(box, state, ingest, now)
    assert calls.count("b.wav") == inbox.MAX_ATTEMPTS + 1


def _inbox_box(tmp_path, name="part13.ogg"):
    from voice_memory.ingest import inbox
    box = tmp_path / "inbox"; box.mkdir()
    f = box / name; f.write_bytes(b"x")
    old = f.stat().st_mtime - 1000
    os.utime(f, (old, old))
    return inbox, box, f, old + 1000


def test_inbox_processing_skip_is_deferred_not_terminal(tmp_path):
    """Regression (2026-12-21/22): a chunk claimed just before TimeoutStartSec killed the
    service came back skipped/reason=processing and was recorded terminal, never retried."""
    inbox, box, f, now = _inbox_box(tmp_path)
    results = [{"status": "skipped", "reason": "processing", "memory_id": None},
               {"status": "done", "memory_id": "m1"}]
    state = {}
    r = inbox.run(box, state, lambda p: results.pop(0), now)
    assert r["deferred"] == ["part13.ogg"] and r["done"] == [] and r["failed"] == []
    assert state["part13.ogg"]["status"] == "processing"
    assert state["part13.ogg"]["attempts"] == 0  # deferral must not burn the retry budget
    r = inbox.run(box, state, lambda p: results.pop(0), now)  # claim stale: re-presented
    assert r["done"] == ["part13.ogg"] and state["part13.ogg"]["status"] == "done"


def test_inbox_poisoned_skipped_is_represented_but_real_skips_stay_terminal(tmp_path):
    inbox, box, f, now = _inbox_box(tmp_path)
    # poisoned entry as written by the old code: skipped, no memory_id, no reason
    state = {"part13.ogg": {"size": 1, "attempts": 3, "status": "skipped",
                            "memory_id": None, "error": None}}
    calls = []
    r = inbox.run(box, state, lambda p: calls.append(p.name) or {"status": "done", "memory_id": "m"}, now)
    assert calls == ["part13.ogg"] and r["done"] == ["part13.ogg"]
    # a genuine duplicate (memory_id present) and a deleted file stay terminal
    for entry in ({"size": 1, "attempts": 1, "status": "skipped", "memory_id": "m9"},
                  {"size": 1, "attempts": 1, "status": "skipped", "memory_id": None, "reason": "deleted"}):
        state = {"part13.ogg": dict(entry)}
        calls.clear()
        inbox.run(box, state, lambda p: calls.append(p.name) or {"status": "done"}, now)
        assert calls == [], entry


def test_recorded_at_prefers_voicememo_filename_over_mtime(env, tmp_path):
    kw, f = env
    vm = tmp_path / "20200617 091051-CCAA9AFE.wav"
    f.rename(vm)
    r = run(vm, env)
    assert db.get_memory(r["memory_id"], kw["db_path"])["recorded_at"] == "2020-06-17T00:10:51+00:00"  # JST -> UTC


@pytest.mark.parametrize("name", ["20261024115101.wav", "20201399 091051-X.wav", "meeting.wav", "202006170910519.wav"])
def test_recorded_at_falls_back_to_mtime(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"x")
    os.utime(p, (1_700_000_000, 1_700_000_000))
    assert pipeline.recorded_at_for(p) == "2023-11-14T22:13:20+00:00"


def test_iter_audio_chunks_splits_long_audio_without_loading_it_whole(tmp_path):
    import wave

    from voice_memory.ingest.transcribe import iter_audio_chunks

    p = tmp_path / "long.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x10" * 16000 * 25)  # 25 s
    chunks = list(iter_audio_chunks(p, seconds=10))
    assert [round(len(c) / 16000) for c in chunks] == [10, 10, 5] and chunks[0].dtype.name == "float32"
