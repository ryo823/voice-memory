"""USB route of clip-sync: everything runs against a fake SD tree in tmp_path and an injected runner."""
import io
import json
import os
import struct
import subprocess
from pathlib import Path

import av
import numpy as np
import pytest

from voice_memory.ingest import clip_sync, clip_usb, inbox
from voice_memory.ingest.clip_sync import Clip
from voice_memory.ingest.pipeline import IngestError

SID = "20261212122012"  # UTC; the first chunk starts 21:20:12 JST


def _packets(seconds=5.0, rate=16000):
    buf = io.BytesIO()
    out = av.open(buf, "w", format="ogg")
    st = out.add_stream("libopus", rate=rate)
    st.layout = "mono"
    n = int(rate * seconds)
    t = np.arange(n) / rate
    x = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.random.default_rng(0).standard_normal(n)).astype(np.float32)
    fr = av.AudioFrame.from_ndarray(x.reshape(1, -1), format="flt", layout="mono")
    fr.sample_rate = rate
    for p in st.encode(fr):
        out.mux(p)
    for p in st.encode(None):
        out.mux(p)
    out.close()
    buf.seek(0)
    inp = av.open(buf)
    return [bytes(p) for p in inp.demux(inp.streams.audio[0]) if p.size]


PACKETS = _packets()


def make_session(sd: Path, sid=SID, frames=250, per_part=100, recording=False, size_off=0, files_off=0):
    """REC/<date>/<HH>/<MM>/<SS>/{session.json,marks.bin,<n>/NNNN.opus}; parts of `per_part` frames."""
    d = sd / "REC" / sid[:8] / sid[8:10] / sid[10:12] / sid[12:14]
    parts, i, n = [], 0, 0
    while i < frames:
        k = min(per_part, frames - i)
        data = b"".join(struct.pack("<H", len(p)) + p for p in (PACKETS[(i + j) % len(PACKETS)] for j in range(k)))
        i += k
        n += 1
        f = d / "0" / f"{n:04d}.opus"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        parts.append(len(data))
    (d / "marks.bin").write_bytes(b"\0" * 8)
    (d / "session.json").write_text(json.dumps({"id": sid, "duration": frames // 50, "files": n + files_off,
                                                "size": sum(parts) + size_off, "synced": 0, "channels": 1,
                                                "sample_rate": 16000, "recording": recording}))
    return d


class World:
    """Fake host + Clip. `calls` records every command; the SD tree lives at tmp/sd (also the 'mount point')."""

    def __init__(self, tmp_path, monkeypatch, *, state="IDLE", charging=False, battery=50, duration=0, device=True,
                 appears_on_usb_on=False, umount_ok=True, delete_ok=True, mounted_opts=None, clip_reachable=True,
                 dev_mounts=None, mounted_src="/dev/sdb1"):
        self.tmp, self.calls = tmp_path, []
        self.sd, self.inbox, self.rec = tmp_path / "sd", tmp_path / "data" / "inbox", tmp_path / "data" / "recordings"
        self.sd.mkdir()
        self.box = dict(state=state, charging=charging, battery=battery, duration=duration)
        self.device, self.appears, self.umount_ok, self.delete_ok = device, appears_on_usb_on, umount_ok, delete_ok
        self.mounted_opts, self.reachable, self.deleted = mounted_opts, clip_reachable, []
        self.mounted_src = mounted_src  # source device of whatever is mounted at the mount point
        self.dev_mounts = list(dev_mounts or [])  # [(target, opts)] the Clip's partition is already mounted at
        monkeypatch.setenv(clip_usb.MOUNT_POINT_ENV, str(self.sd))
        monkeypatch.delenv(clip_usb.SD_ROOT_ENV, raising=False)
        monkeypatch.delenv(clip_usb.SD_DEVICE_ENV, raising=False)
        self.clip = Clip(runner=self.runner, sdk=tmp_path / "sdk")

    def cmds(self, kind):
        return [c for c in self.calls if kind(c)]

    def ctl(self):
        return [c[3] for c in self.calls if len(c) > 3 and str(c[1]).endswith("clip_control.py")]

    def runner(self, cmd, timeout):
        self.calls.append(cmd)
        cp = lambda rc=0, out="", err="": subprocess.CompletedProcess(cmd, rc, out, err)
        if cmd[0] == "lsblk":
            disks = [{"name": "/dev/sdb", "type": "disk", "tran": "usb", "vendor": "Seeed", "model": "Clip",
                      "fstype": None, "children": [{"name": "/dev/sdb1", "type": "part", "fstype": "vfat"}]}]
            return cp(0, json.dumps({"blockdevices": disks if self.device else []}))
        if cmd[0] == "findmnt" and "-S" in cmd:
            return cp(0, "".join(f"{t.replace(' ', chr(92) + 'x20')} {o}\n" for t, o in self.dev_mounts))
        if cmd[0] == "findmnt":
            return cp(0, f"{self.mounted_src} {self.mounted_opts}\n") if self.mounted_opts else cp(1)
        if cmd[:3] == ["sudo", "-n", "mount"]:
            return cp()
        if cmd[:3] == ["sudo", "-n", "umount"]:
            if self.umount_ok:
                self.dev_mounts = [m for m in self.dev_mounts if m[0] != cmd[3]]
                if cmd[3] == str(self.sd):
                    self.mounted_opts = None
            return cp(0 if self.umount_ok else 32, "", "" if self.umount_ok else "target is busy")
        if str(cmd[1]).endswith("clip_control.py"):
            if not self.reachable:
                return cp(1, "", "ConnectionError")
            act = cmd[3]
            if act == "stop" and self.box["state"] == "RECORDING":
                self.box["state"] = "IDLE"
            if act == "start" and self.box["state"] == "IDLE":
                self.box["state"] = "RECORDING"
            if act == "usb-on" and self.appears:
                self.device = True
            if act == "usb-off":
                self.device = False
            return cp(0, json.dumps({**self.box, "usb": self.device}))
        if "delete" in cmd:
            if not self.reachable:
                return cp(1, "", "ConnectionError")
            if self.delete_ok:
                self.deleted.append(cmd[-1])
                return cp(0, f"Deleted: {cmd[-1]}\n")
            return cp(1, "Error: nope\n")
        return cp(0, "")  # clip-cli wifi off etc.

    def run(self, state=None, inbox_state=None, **kw):
        state = {} if state is None else state
        kw.setdefault("sleep", lambda s: None)
        kw.setdefault("now", "2026-12-16T12:00:00+00:00")
        out = clip_usb.run_usb(self.clip, state, inbox_dir=self.inbox, recordings=self.rec,
                               inbox_state=inbox_state or {}, runner=self.runner, **kw)
        return out, state

    def inbox_files(self):
        return sorted(p.name for p in self.inbox.glob("*")) if self.inbox.exists() else []


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(clip_usb, "CHUNK_SEC", 2)  # 100 frames
    monkeypatch.setattr(clip_usb, "CHUNK_FRAMES", 100)


@pytest.fixture
def w(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# --- requirement 1: USB is the default, Wi-Fi/BLE is opt-in -------------------------------------------------

def _main_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_CLIP_STATE", str(tmp_path / "state.json"))
    monkeypatch.delenv(clip_sync.WIFI_BLE_ENV, raising=False)
    monkeypatch.setattr(clip_sync, "_setup_logging", lambda: None)
    monkeypatch.setattr(clip_sync.config, "load_dotenv", lambda *a, **k: None)
    calls = {"usb": 0, "wifi": 0}

    def fake_usb(*a, **k):
        calls["usb"] += 1
        return {"failed": [], "done": [], "new": [], "clip": None}

    def fake_sync(*a, **k):
        calls["wifi"] += 1
        return {"failed": [], "done": [], "new": [], "clip": None}

    monkeypatch.setattr(clip_usb, "run_usb", fake_usb)
    monkeypatch.setattr(clip_sync, "sync", fake_sync)
    monkeypatch.setattr(clip_sync, "WhisperTranscriber", lambda *a: None)
    monkeypatch.setattr(clip_sync, "_report", lambda *a: None)
    monkeypatch.setattr(inbox, "state_path", lambda: tmp_path / "inbox_state.json")
    return calls


def test_default_route_is_usb_and_wifi_ble_is_opt_in(tmp_path, monkeypatch):
    calls = _main_env(tmp_path, monkeypatch)
    clip_sync.main(["--no-summary"])
    assert calls == {"usb": 1, "wifi": 0}
    clip_sync.main(["--no-summary", "--wifi-ble"])
    assert calls == {"usb": 1, "wifi": 1}
    monkeypatch.setenv(clip_sync.WIFI_BLE_ENV, "1")
    clip_sync.main(["--no-summary"])
    assert calls == {"usb": 1, "wifi": 2}


def test_usb_unavailable_does_nothing_and_never_falls_back(w):
    w.device = False
    make_session(w.sd)
    state = {}
    out, state = w.run(state)
    assert out["error"] == "usb unavailable" and state == {} and w.inbox_files() == []
    assert not [c for c in w.calls if c[0] == "sudo"]  # no mount attempted
    assert not [c for c in w.calls if "clip_wifi_sync" in str(c[0]) or "clip_ble_sync" in str(c[1:2])]


def test_usb_unavailable_keeps_charger_follow_resume_only_off_the_charger(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, device=False, charging=False)
    out, _ = w.run()
    assert w.ctl() == ["state", "usb-on", "usb-off", "start"] and out["resumed"] is True  # existing behaviour
    (tmp_path / "b").mkdir()
    w2 = World(tmp_path / "b", monkeypatch, device=False, charging=True)
    w2.run()
    assert "start" not in w2.ctl()


def test_usb_on_then_enumeration_wait_and_timeout(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, device=False, appears_on_usb_on=True)
    make_session(w.sd)
    out, state = w.run()
    assert out["usb"] is True and out["placed"] == [SID] and "usb-off" not in w.ctl()[:3]

    (tmp_path / "t").mkdir()
    w = World(tmp_path / "t", monkeypatch, device=False, appears_on_usb_on=False)
    sleeps = []
    out, _ = w.run(sleep=sleeps.append, enum_timeout=6)
    assert out["error"] == "usb unavailable" and len(sleeps) == 3 and w.ctl().count("usb-off") == 1


def test_sd_root_env_override_needs_no_mount_or_usb_on(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, device=False)
    other = tmp_path / "manual"
    make_session(other)
    monkeypatch.setenv(clip_usb.SD_ROOT_ENV, str(other))
    out, _ = w.run()
    assert out["placed"] == [SID]
    assert not [c for c in w.calls if c[0] in ("sudo", "findmnt", "lsblk")] and "usb-on" not in w.ctl()


# --- requirement 2: read-only mount, safe side on failures -----------------------------------------------------

def test_mount_is_read_only_and_unmounted(w):
    make_session(w.sd)
    w.run()
    mount = next(c for c in w.calls if c[:3] == ["sudo", "-n", "mount"])
    assert mount[3] == "-o" and "ro" in mount[4].split(",") and "/dev/sdb1" in mount
    assert any(c[:3] == ["sudo", "-n", "umount"] for c in w.calls)


def test_read_write_mounted_mount_point_is_refused(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, mounted_opts="rw,relatime")
    make_session(w.sd)
    out, state = w.run()
    assert "read-write" in out["error"] and w.inbox_files() == [] and state == {}
    assert not [c for c in w.calls if c[:3] == ["sudo", "-n", "umount"]]  # we did not mount it, we do not unmount it


AUTOMOUNT = "/media/ryo823/5A5A-9FC1"


def _sudo(w, verb):
    return [c for c in w.calls if c[:3] == ["sudo", "-n", verb]]


def test_automount_rw_is_unmounted_then_mounted_ro_at_our_mount_point(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(AUTOMOUNT, "rw,nosuid,nodev,relatime")])
    make_session(w.sd)
    out, _ = w.run()
    assert out["error"] is None and out["placed"] == [SID]
    order = [c[2:] for c in w.calls if c[:2] == ["sudo", "-n"]]
    assert order == [["umount", AUTOMOUNT], ["mount", "-o", clip_usb.MOUNT_OPTS, "/dev/sdb1", str(w.sd)],
                     ["umount", str(w.sd)]]  # automount gone first, ours unmounted after use
    assert not [c for c in w.calls if "remount" in " ".join(map(str, c))]


def test_automount_rw_with_busy_unmount_never_reads_the_rw_mount(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(AUTOMOUNT, "rw,relatime")], umount_ok=False)
    make_session(w.sd)
    out, state = w.run()
    assert "unmount" in out["error"] and out["placed"] == [] and state == {} and w.inbox_files() == []
    assert not _sudo(w, "mount")


def test_automount_rw_target_with_space_is_unmounted_by_its_real_path(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[("/media/ryo823/CLIP SD", "rw")])
    make_session(w.sd)
    w.run()
    assert _sudo(w, "umount")[0][3] == "/media/ryo823/CLIP SD"


def test_automount_ro_elsewhere_is_used_and_left_alone(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(str(tmp_path / "elsewhere"), "ro,nosuid")])
    make_session(tmp_path / "elsewhere")
    out, _ = w.run()
    assert out["placed"] == [SID] and out["error"] is None
    assert not _sudo(w, "mount") and not _sudo(w, "umount")  # not ours: neither mounted nor unmounted


def test_dry_run_with_rw_automount_reports_and_changes_nothing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(AUTOMOUNT, "rw")])
    make_session(w.sd)
    out, state = w.run(dry_run=True)
    assert "mounted read-write" in out["error"] and out["new"] == [] and state == {}
    assert not _sudo(w, "mount") and not _sudo(w, "umount") and w.dev_mounts == [(AUTOMOUNT, "rw")]


def test_dry_run_with_ro_automount_reports_would_ingest(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(str(tmp_path / "elsewhere"), "ro")])
    make_session(tmp_path / "elsewhere")
    out, _ = w.run(dry_run=True)
    assert out["new"] == [SID] and out["error"] is None and not [c for c in w.calls if c[0] == "sudo"]


def test_dry_run_with_device_not_mounted_errors_without_sudo(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    make_session(w.sd)
    out, state = w.run(dry_run=True)
    assert "not mounted" in out["error"] and out["new"] == [] and state == {}
    assert not [c for c in w.calls if c[0] == "sudo"]


def test_dry_run_with_ro_and_rw_mounts_errors_without_sudo(tmp_path, monkeypatch):
    mounts = [(str(tmp_path / "elsewhere"), "ro"), (AUTOMOUNT, "rw")]
    w = World(tmp_path, monkeypatch, dev_mounts=mounts)
    make_session(tmp_path / "elsewhere")
    out, _ = w.run(dry_run=True)
    assert "mounted read-write" in out["error"] and out["new"] == []
    assert not [c for c in w.calls if c[0] == "sudo"] and w.dev_mounts == mounts


def test_ro_and_rw_mounts_unmounts_rw_before_reading_the_ro_one(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(str(tmp_path / "elsewhere"), "ro"), (AUTOMOUNT, "rw")])
    make_session(tmp_path / "elsewhere")
    out, _ = w.run()
    assert out["new"] == [SID] and out["error"] is None
    assert [c[3] for c in _sudo(w, "umount")] == [AUTOMOUNT] and not _sudo(w, "mount")


def test_ro_and_rw_mounts_with_busy_rw_never_reads(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(str(tmp_path / "elsewhere"), "ro"), (AUTOMOUNT, "rw")], umount_ok=False)
    make_session(tmp_path / "elsewhere")
    out, state = w.run()
    assert "unmount" in out["error"] and out["placed"] == [] and state == {} and w.inbox_files() == []


def _umounts(w):
    return [c[3] for c in _sudo(w, "umount")]


def test_stale_mount_of_old_device_is_replaced_by_ro_mount_of_current_one(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, mounted_opts="ro,nosuid", mounted_src="/dev/sdc1")  # card is now /dev/sdb1
    make_session(w.sd)
    out, _ = w.run()
    assert out["error"] is None and out["placed"] == [SID]
    order = [c[2:] for c in w.calls if c[:2] == ["sudo", "-n"]]
    assert order == [["umount", str(w.sd)], ["mount", "-o", clip_usb.MOUNT_OPTS, "/dev/sdb1", str(w.sd)],
                     ["umount", str(w.sd)]]


def test_stale_mount_that_cannot_be_unmounted_is_an_error_not_an_empty_result(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, mounted_opts="ro", mounted_src="/dev/sdc1", umount_ok=False)
    out, state = w.run()
    assert "unmount" in out["error"] and out["new"] == [] and state == {} and not _sudo(w, "mount")


def test_unreadable_ro_mount_is_unmounted_and_remounted(tmp_path, monkeypatch):
    elsewhere = str(tmp_path / "elsewhere")
    w = World(tmp_path, monkeypatch, dev_mounts=[(elsewhere, "ro")])
    make_session(w.sd)
    real = clip_usb._readable
    monkeypatch.setattr(clip_usb, "_readable",
                        lambda root: "[Errno 5] Input/output error" if str(root) == elsewhere else real(root))
    out, _ = w.run()
    assert out["error"] is None and out["placed"] == [SID]
    assert _umounts(w) == [elsewhere, str(w.sd)] and len(_sudo(w, "mount")) == 1


def test_unreadable_ro_mount_at_our_mount_point_is_remounted_not_double_unmounted(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, mounted_opts="ro")
    w.dev_mounts = [(str(w.sd), "ro")]
    make_session(w.sd)
    real = clip_usb._readable
    calls = []

    def flaky(root):
        calls.append(root)
        return "[Errno 5] Input/output error" if len(calls) == 1 else real(root)

    monkeypatch.setattr(clip_usb, "_readable", flaky)
    out, _ = w.run()
    assert out["error"] is None and out["placed"] == [SID]
    assert _umounts(w) == [str(w.sd), str(w.sd)] and len(_sudo(w, "mount")) == 1


def test_mount_that_stays_unreadable_is_an_error_and_is_unmounted(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    monkeypatch.setattr(clip_usb, "_readable", lambda root: "[Errno 5] Input/output error")
    out, state = w.run()
    assert "not readable" in out["error"] and out["new"] == [] and state == {}
    assert _umounts(w) == [str(w.sd)]


def test_dry_run_with_stale_mount_reports_error_and_changes_nothing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, mounted_opts="ro", mounted_src="/dev/sdc1")
    out, state = w.run(dry_run=True)
    assert "stale" in out["error"] and out["new"] == [] and state == {}
    assert not [c for c in w.calls if c[0] == "sudo"]


def test_dry_run_with_unreadable_ro_mount_reports_error(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, dev_mounts=[(str(tmp_path / "elsewhere"), "ro")])
    monkeypatch.setattr(clip_usb, "_readable", lambda root: "[Errno 5] Input/output error")
    out, _ = w.run(dry_run=True)
    assert "not readable" in out["error"] and out["new"] == []
    assert not [c for c in w.calls if c[0] == "sudo"]


def test_unmount_failure_ingests_nothing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, umount_ok=False)
    make_session(w.sd)
    out, state = w.run()
    assert "unmount" in out["error"] and out["placed"] == [] and w.inbox_files() == []
    assert not any(e.get("status") == "usb_placed" for e in state.values())


def test_sd_card_is_not_modified(w):
    d = make_session(w.sd)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in w.sd.rglob("*") if p.is_file()}
    w.run()
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in w.sd.rglob("*") if p.is_file()}
    assert d.exists()


def test_find_device_parses_lsblk(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    assert clip_usb.find_device(w.runner) == "/dev/sdb1"
    w.device = False
    assert clip_usb.find_device(w.runner) is None


# --- requirement 3: 1-hour chunks, naming, copy kept, completeness check --------------------------------

def test_chunks_named_by_jst_start_and_copy_kept(w, small_chunks):
    make_session(w.sd, frames=250)
    out, state = w.run()
    assert out["placed"] == [SID]
    assert w.inbox_files() == [f"20261212 212012-{SID}-part01.ogg", f"20261212 212014-{SID}-part02.ogg",
                               f"20261212 212016-{SID}-part03.ogg"]
    assert state[SID]["usb"]["chunks"] == w.inbox_files() and state[SID]["status"] == "usb_placed"
    copy = w.rec / "clip-usb" / SID
    assert (copy / "session.json").is_file() and len(list(copy.rglob("*.opus"))) == 3
    from voice_memory.ingest.audio import probe
    assert 1.9 < probe(w.inbox / f"20261212 212012-{SID}-part01.ogg").duration_sec < 2.1


def test_real_chunk_length_is_one_hour_and_name_crosses_midnight():
    assert clip_usb.CHUNK_FRAMES == 180000
    from datetime import datetime, timedelta, timezone
    start = datetime(2026, 12, 12, 14, 50, tzinfo=timezone.utc) + timedelta(hours=1)
    assert clip_usb.chunk_name("20261212145000", 1, start) == "20261213 005000-20261212145000-part02.ogg"


def test_subdirectory_parts_are_joined_in_numeric_order(tmp_path):
    d = make_session(tmp_path / "x", frames=30, per_part=10)
    (d / "1").mkdir()
    (d / "0" / "0003.opus").rename(d / "1" / "0003.opus")
    assert [p.parent.name + "/" + p.name for p in clip_usb._opus_parts(d)] == ["0/0001.opus", "0/0002.opus", "1/0003.opus"]


@pytest.mark.parametrize("kw", [dict(size_off=1), dict(files_off=1)])
def test_copy_mismatch_with_session_json_is_not_ingested(w, kw):
    make_session(w.sd, **kw)
    out, state = w.run()
    assert out["failed"] == [SID] and w.inbox_files() == [] and state[SID]["usb_attempts"] == 1
    assert not (w.rec / "clip-usb" / SID).exists() and not list((w.rec / "clip-usb").glob(".*"))


def test_session_still_recording_is_skipped(w):
    make_session(w.sd, recording=True)
    out, state = w.run()
    assert out["new"] == [] and state == {}


# --- requirement 4: failed sessions are picked up, own attempt counter, idempotent ---------------------------

def test_failed_sessions_are_picked_up_beyond_wifi_attempt_limit(w, small_chunks):
    a, b = "20261215184801", "20261215200314"
    make_session(w.sd, a, frames=50)
    make_session(w.sd, b, frames=50)
    state = {a: {"attempts": 2, "status": "failed", "error": "fetch produced no .ogg"},
             b: {"attempts": clip_sync.MAX_ATTEMPTS, "status": "failed", "error": "x"}}
    out, state = w.run(state)
    assert sorted(out["placed"]) == [a, b] and state[a]["status"] == "usb_placed" and state[a]["error"] is None


def test_done_ignored_placed_and_exhausted_are_not_picked(w):
    ids = ["20261201000001", "20261201000002", "20261201000003", "20261201000004", "20261201000005"]
    for i in ids:
        make_session(w.sd, i, frames=20)
    state = {ids[0]: {"status": "done"}, ids[1]: {"status": "ignored"}, ids[2]: {"status": "usb_placed"},
             ids[3]: {"status": "failed", "usb_attempts": clip_usb.USB_MAX_ATTEMPTS}}
    out, _ = w.run(state)
    assert out["new"] == [ids[4]]


def test_idempotent_second_run_and_existing_chunk_is_not_overwritten(w, small_chunks):
    make_session(w.sd, frames=250)
    w.inbox.mkdir(parents=True)
    pre = w.inbox / f"20261212 212012-{SID}-part01.ogg"
    pre.write_bytes(b"manual")
    out, state = w.run()
    assert pre.read_bytes() == b"manual" and len(w.inbox_files()) == 3  # no duplicate part01
    names = w.inbox_files()
    out2, _ = w.run(state)
    assert out2["new"] == [] and w.inbox_files() == names


# --- requirement 5: delete only after every chunk is terminal ----------------------------------------------

def _placed(chunks, **usb):
    return {SID: {"status": "usb_placed", "usb": {"chunks": chunks, **usb}}}


@pytest.mark.parametrize("inbox_state,expect", [
    ({"a": {"status": "done"}, "b": {"status": "done"}}, True),
    ({"a": {"status": "done"}, "b": {"status": "skipped", "memory_id": "m1"}}, True),  # duplicate
    ({"a": {"status": "done"}, "b": {"status": "skipped", "reason": "deleted"}}, True),
    ({"a": {"status": "done"}, "b": {"status": "skipped"}}, False),  # poisoned: untranscribed
    ({"a": {"status": "done"}, "b": {"status": "processing"}}, False),
    ({"a": {"status": "done"}}, False),  # b not seen by the inbox yet
    ({"a": {"status": "done"}, "b": {"status": "failed", "error": "whisper crashed"}}, False),
    ({"a": {"status": "done"}, "b": {"status": "failed", "error": "transcription was empty (silence or unintelligible audio)"}}, True),
    ({"a": {"status": "done"}, "b": {"status": "transcribed"}}, False),
])
def test_delete_boundary(w, inbox_state, expect):
    out, state = w.run(_placed(["a", "b"]), inbox_state)
    assert (out["deleted"] == [SID]) is expect and (w.deleted == [SID]) is expect
    assert bool(state[SID]["usb"].get("deleted_at")) is expect


def test_copy_alone_never_deletes_and_legacy_sessions_are_never_deleted(w):
    make_session(w.sd, frames=50)
    out, state = w.run({"20260101000000": {"status": "done", "memory_id": "m"}})
    assert out["placed"] == [SID] and w.deleted == []
    out, _ = w.run({"20260101000000": {"status": "done"}}, {"x": {"status": "done"}})
    assert w.deleted == []


def test_delete_result_is_recorded_and_not_repeated(w):
    state = _placed(["a"])
    w.run(state, {"a": {"status": "done"}})
    u = state[SID]["usb"]
    assert u["deleted_at"] == "2026-12-16T12:00:00+00:00" and u["delete_error"] is None
    w.run(state, {"a": {"status": "done"}})
    assert w.deleted == [SID]  # second run did not delete again
    assert "usb-off" in w.ctl()


def test_delete_failure_is_recorded_and_retried(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, delete_ok=False, appears_on_usb_on=True)  # usb-off, then back on
    state = _placed(["a"])
    out, _ = w.run(state, {"a": {"status": "done"}})
    u = state[SID]["usb"]
    assert out["delete_failed"] == [SID] and "nope" in u["delete_error"] and not u.get("deleted_at")
    w.delete_ok = True
    out, _ = w.run(state, {"a": {"status": "done"}})
    assert out["deleted"] == [SID] and state[SID]["usb"]["delete_attempts"] == 2


def test_deletes_one_session_at_a_time_and_keeps_local_files(w, small_chunks):
    s2 = "20261212130000"
    make_session(w.sd, SID, frames=100)
    make_session(w.sd, s2, frames=100)
    out, state = w.run()
    ins = {n: {"status": "done"} for s in (SID, s2) for n in state[s]["usb"]["chunks"]}
    del ins[state[s2]["usb"]["chunks"][0]]
    out, state = w.run(state, ins)
    assert w.deleted == [SID] and (w.rec / "clip-usb" / SID).exists() and len(w.inbox_files()) == 2


def test_inbox_treats_empty_transcription_as_terminal(tmp_path):
    f = tmp_path / "in" / "a.ogg"
    f.parent.mkdir()
    f.write_bytes(b"x")
    os.utime(f, (1, 1))
    n = []

    def ingest(p):
        n.append(p)
        raise IngestError("transcription was empty (silence or unintelligible audio)")

    state = {}
    inbox.run(f.parent, state, ingest)
    inbox.run(f.parent, state, ingest)
    assert len(n) == 1 and state["a.ogg"]["attempts"] == inbox.MAX_ATTEMPTS
    other = []
    state2 = {}
    for _ in range(4):
        inbox.run(f.parent, state2, lambda p: other.append(1) or (_ for _ in ()).throw(IngestError("boom")))
    assert len(other) == inbox.MAX_ATTEMPTS  # other failures keep the old retry count


# --- requirement 6: no recording restart while USB is connected ----------------------------------------------

def test_usb_connected_idle_clip_is_never_restarted_even_if_not_charging(w):
    make_session(w.sd, frames=50)
    w.run()
    assert "start" not in w.ctl() and w.box["state"] == "IDLE"


def test_usb_connected_recording_clip_is_stopped_but_not_restarted(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, state="RECORDING", charging=False)
    make_session(w.sd, frames=50)
    out, _ = w.run()
    assert w.ctl().count("stop") == 1 and "start" not in w.ctl() and out["stopped"] is True


def test_wifi_route_does_not_resume_while_usb_is_enumerated(tmp_path):
    from test_ingest import _fake_clip
    clip, calls = _fake_clip(tmp_path, charging=False)
    r = clip_sync.sync(clip, {}, lambda p: {"memory_id": "m"}, Path("clip_wifi_sync.sh"), usb_present=lambda: True)
    assert r["done"] and "start" not in [c[3] for c in calls if c[1].endswith("clip_control.py")]
    clip, calls = _fake_clip(tmp_path, charging=False)
    r = clip_sync.sync(clip, {}, lambda p: {"memory_id": "m"}, Path("clip_wifi_sync.sh"), usb_present=lambda: False)
    assert r["resumed"] is True  # existing behaviour without USB


# --- requirement 8: dry-run changes nothing ---------------------------------------------------------------------

def test_dry_run_changes_nothing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, state="RECORDING", charging=True)
    make_session(w.sd, frames=50)
    w.dev_mounts = [(str(w.sd), "ro")]  # dry-run only reads an already read-only mount
    state = {"20261215184801": {"status": "failed", "attempts": 2}, "20260101000000": _placed(["a"])[SID]}
    snapshot = json.dumps(state, sort_keys=True)
    out, _ = w.run(state, {"a": {"status": "done"}}, dry_run=True)
    assert json.dumps(state, sort_keys=True) == snapshot
    assert out["new"] == [SID] and out["would_delete"] == ["20260101000000"]
    assert w.inbox_files() == [] and not w.rec.exists() and w.deleted == []
    assert set(w.ctl()) <= {"state"}  # no stop/start/usb-on/usb-off over BLE
    assert not [c for c in w.calls if "delete" in c]


def test_dry_run_without_usb_does_not_send_usb_on(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, device=False, appears_on_usb_on=True)
    out, _ = w.run(dry_run=True)
    assert out["error"] == "usb unavailable" and w.ctl() == ["state"]


# --- requirement 9: nothing partial in the inbox ------------------------------------------------------------------

def test_failed_verification_leaves_inbox_and_staging_clean(w, small_chunks, monkeypatch):
    make_session(w.sd, frames=250)
    monkeypatch.setattr(clip_usb.audio, "probe", lambda p: (_ for _ in ()).throw(clip_usb.InvalidAudioError("bad")))
    out, state = w.run()
    assert out["failed"] == [SID] and w.inbox_files() == [] and state[SID]["status"] == "failed"
    assert not (w.tmp / "data" / ".clip-usb-staging" / SID).exists()


def test_duration_mismatch_is_rejected(w, small_chunks, monkeypatch):
    make_session(w.sd, frames=250)
    real = clip_usb.audio.probe
    monkeypatch.setattr(clip_usb.audio, "probe",
                        lambda p: type("I", (), {"duration_sec": real(p).duration_sec + 30})())
    out, _ = w.run()
    assert out["failed"] == [SID] and w.inbox_files() == []


def test_placement_failure_rolls_back_files_already_placed(w, small_chunks, monkeypatch):
    make_session(w.sd, frames=250)
    real, n = os.replace, []

    def flaky(a, b):
        n.append(1)
        if len(n) == 3:
            raise OSError("disk full")
        return real(a, b)

    monkeypatch.setattr(clip_usb.os, "replace", flaky)
    out, state = w.run()
    assert out["failed"] == [SID] and w.inbox_files() == []
    assert state[SID]["status"] == "failed" and "usb_placed" != state[SID]["status"]
