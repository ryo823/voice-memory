import json
import shutil
from contextlib import closing

import pytest

from test_conversation_split import LONG, NumberedLLM, TimedSTT, talk
from test_ingest import make_wav
from voice_memory import database as db
from voice_memory.ingest import diarize
from voice_memory.ingest.config import DiarizeConfig
from voice_memory.ingest.pipeline import process_file
from voice_memory.ingest.summarize import Summary
from voice_memory.ingest.transcribe import TimedTranscript

CFG = DiarizeConfig(mode="on")


# ---- pure functions -------------------------------------------------------

def test_normalize_absorbs_small_clusters_and_orders_by_speech():
    turns = [(0, 40, 7), (40, 100, 3), (100, 105, 9), (105, 110, 4)]  # 9 and 4 are under 10 s
    out = diarize.normalize_turns(turns, CFG)
    assert [k for _, _, k in out] == [1, 0, 0, 0]  # speaker 3 (60 s) is A=0; 7 is B=1; residue joins the largest


def test_normalize_caps_speakers_at_four_absorbing_smallest():
    turns = [(i * 100, i * 100 + 100 - i * 5, i) for i in range(6)]  # 100, 95, 90, 85, 80, 75 s
    out = diarize.normalize_turns(turns, CFG)
    assert sorted({k for *_, k in out}) == [0, 1, 2, 3]
    assert [k for *_, k in out][-2:] == [0, 0]  # the two smallest went into the largest


def test_gate_requires_second_speaker_of_ten_percent_and_twenty_seconds():
    assert not diarize.should_label([(0, 100, 0)], CFG)
    assert not diarize.should_label([(0, 100, 0), (100, 115, 1)], CFG)      # 15 s
    assert not diarize.should_label([(0, 300, 0), (300, 325, 1)], CFG)      # 25 s but 7.7 %
    assert diarize.should_label([(0, 100, 0), (100, 130, 1)], CFG)


def test_assign_segment_overlap_and_unknown():
    turns = [(0, 10, 0), (10, 20, 1)]
    assert diarize.assign_segment(1, 9, turns, 0.6) == 0
    assert diarize.assign_segment(8, 18, turns, 0.6) == 1      # 8 s of 10 s is speaker 1
    assert diarize.assign_segment(5, 15, turns, 0.6) is None
    assert diarize.assign_segment(30, 40, turns, 0.6) is None  # no overlap


def test_render_labeled_merges_consecutive_and_marks_unknown():
    conv = diarize.Conversation(0, 40, [(0, 20, 0), (20, 40, 1)], True)
    segs = [(0, 5, "a"), (5, 10, "b"), (22, 30, "c"), (15, 25, "d")]
    out = diarize.render_labeled(segs, [conv], CFG)
    assert out == "話者A: a b\n話者B: c\n話者?: d"


def test_render_labeled_none_without_labeled_conversation():
    conv = diarize.Conversation(0, 40, [(0, 40, 0)], False)
    assert diarize.render_labeled([(0, 5, "a")], [conv], CFG) is None


# ---- pipeline -------------------------------------------------------------

class FakeDiarizer:
    def __init__(self, turns=None, exc=None):
        self.turns, self.exc, self.calls = turns, exc, []

    def diarize(self, audio, start, end):
        self.calls.append((start, end))
        if self.exc:
            raise self.exc
        return self.turns if self.turns is not None else [(start, (start + end) / 2, 0), ((start + end) / 2, end, 1)]


class SpyLLM(NumberedLLM):
    def __init__(self):
        super().__init__()
        self.texts, self.speakers = [], []

    def summarize(self, transcript, existing_tags, *, speakers=False):
        self.texts.append(transcript)
        self.speakers.append(speakers)
        return Summary("t", "s", [])


def timed_one_talk():
    a, sa = talk(0, 300, "a")
    return TimedTranscript(a, sa)


@pytest.fixture
def env(tmp_path, db_path):
    return dict(db_path=db_path, recordings=tmp_path / "rec", split_config=LONG), make_wav(tmp_path / "x.wav")


def runs(db_path):
    with closing(db.connect(db_path)) as c:
        return [dict(r) for r in c.execute("SELECT * FROM diarization_runs")]


def transcripts(db_path):
    with closing(db.connect(db_path)) as c:
        return [r[0] for r in c.execute("SELECT transcript FROM memories")]


def test_on_labels_summary_input_but_not_stored_transcript(env):
    kw, f = env
    llm = SpyLLM()
    r = process_file(f, TimedSTT(timed_one_talk()), llm, diarize_config=CFG, diarizer=FakeDiarizer(), **kw)
    assert r["status"] == "done"
    assert llm.speakers == [True] and "話者A:" in llm.texts[0] and "話者B:" in llm.texts[0]
    assert transcripts(kw["db_path"]) == [timed_one_talk().text]
    (run,) = runs(kw["db_path"])
    assert run["status"] == "ok" and run["n_speakers"] == 2 and run["model_id"] == CFG.model_id


def test_shadow_stores_but_does_not_label(env):
    kw, f = env
    llm = SpyLLM()
    process_file(f, TimedSTT(timed_one_talk()), llm, diarize_config=DiarizeConfig(mode="shadow"),
                 diarizer=FakeDiarizer(), **kw)
    assert llm.speakers == [False] and "話者" not in llm.texts[0]
    assert runs(kw["db_path"])[0]["status"] == "ok"


def test_off_does_nothing(env):
    kw, f = env
    fake = FakeDiarizer()
    process_file(f, TimedSTT(timed_one_talk()), SpyLLM(), diarize_config=DiarizeConfig(mode="off"), diarizer=fake, **kw)
    assert fake.calls == [] and runs(kw["db_path"]) == []


def test_single_speaker_is_gated_to_plain_text(env):
    kw, f = env
    llm = SpyLLM()
    process_file(f, TimedSTT(timed_one_talk()), llm, diarize_config=CFG,
                 diarizer=FakeDiarizer([(0, 300, 0)]), **kw)
    assert llm.speakers == [False] and "話者" not in llm.texts[0]


def test_short_conversation_is_skipped(env):
    kw, f = env
    a, sa = talk(0, 40, "a")
    fake = FakeDiarizer()
    process_file(f, TimedSTT(TimedTranscript(a, sa)), SpyLLM(), diarize_config=CFG, diarizer=fake, **kw)
    assert fake.calls == [] and runs(kw["db_path"])[0]["status"] == "skipped"


def test_diarizer_failure_is_recorded_and_ingest_still_done(env):
    kw, f = env
    llm = SpyLLM()
    r = process_file(f, TimedSTT(timed_one_talk()), llm, diarize_config=CFG,
                     diarizer=FakeDiarizer(exc=RuntimeError("boom")), **kw)
    assert r["status"] == "done" and llm.speakers == [False]
    (run,) = runs(kw["db_path"])
    assert run["status"] == "failed" and "boom" in run["error"]


def test_missing_models_and_worker_crash_still_reach_done(env, tmp_path):
    kw, f = env
    missing = DiarizeConfig(mode="on", python=tmp_path / "nope", segmentation_model=tmp_path / "a",
                            embedding_model=tmp_path / "b")
    r = process_file(f, TimedSTT(timed_one_talk()), SpyLLM(), diarize_config=missing, **kw)
    assert r["status"] == "done"
    assert runs(kw["db_path"])[0]["status"] == "failed"


def test_worker_nonzero_exit_is_a_failed_run(env, tmp_path):
    kw, f = env
    crash = tmp_path / "crash.sh"
    crash.write_text("#!/bin/sh\necho oops >&2\nexit 3\n")
    crash.chmod(0o755)
    seg = tmp_path / "seg.onnx"; seg.write_bytes(b"x")
    emb = tmp_path / "emb.onnx"; emb.write_bytes(b"x")
    cfg = DiarizeConfig(mode="on", python=crash, segmentation_model=seg, embedding_model=emb)
    r = process_file(f, TimedSTT(timed_one_talk()), SpyLLM(), diarize_config=cfg, **kw)
    assert r["status"] == "done"
    (run,) = runs(kw["db_path"])
    assert run["status"] == "failed" and "exited 3" in run["error"]


def test_failed_run_is_retried_and_ok_run_is_reused(env):
    kw, f = env
    stt = TimedSTT(timed_one_talk())
    process_file(f, stt, SpyLLM(), diarize_config=CFG, diarizer=FakeDiarizer(exc=RuntimeError("x")), **kw)
    # same file again is skipped by the sha256 gate; exercise run_diarization directly on the stored row
    with closing(db.connect(kw["db_path"])) as c:
        sha = c.execute("SELECT sha256 FROM ingested_files").fetchone()[0]
        good = FakeDiarizer()
        for _ in range(2):
            out = diarize.run_diarization(c, sha, f, timed_one_talk(), LONG, CFG, good)
        assert out and len(good.calls) == 1  # failed -> retried once, then ok -> cached
        assert json.loads(c.execute("SELECT turns_json FROM diarization_runs").fetchone()[0])[0]["turns"]


def test_model_change_overwrites_run(env):
    kw, f = env
    process_file(f, TimedSTT(timed_one_talk()), SpyLLM(), diarize_config=CFG, diarizer=FakeDiarizer(), **kw)
    with closing(db.connect(kw["db_path"])) as c:
        sha = c.execute("SELECT sha256 FROM ingested_files").fetchone()[0]
        other = DiarizeConfig(mode="on", threshold=0.5)
        diarize.run_diarization(c, sha, f, timed_one_talk(), LONG, other, FakeDiarizer())
    (run,) = runs(kw["db_path"])
    assert run["model_id"] == other.model_id
