"""USB route of voice-memory-clip-sync (the default): read the Clip's SD card through the charging cradle.

Flow of one run:
  1. Find the Clip's SD card as a USB block device (AT+USB=on over BLE makes the cradle enumerate it).
  2. Mount it READ-ONLY, copy every session that still needs ingesting to data/recordings/clip-usb/<session>/
     (checked against session.json files/size), unmount. The SD card is never written to.
  3. Join the opus parts into chunks of at most one hour (.ogg), built and verified in a staging directory
     outside the inbox, then moved into data/inbox/ as "YYYYMMDD HHMMSS-<session>-partNN.ogg" (JST start).
  4. Once voice-memory-inbox has finished EVERY chunk of a session (done, duplicate/deleted
     skipped, or silence), delete that
     session from the Clip with AT+DELETE over BLE, one session at a time. Local copies and chunks are kept.

If the USB route is unavailable nothing is fetched, ingested or deleted. The Clip is never set recording
again while its SD card is enumerated: that means it sits on the charger, whatever the charging flag says.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import struct
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from . import audio, inbox
from .audio import InvalidAudioError
from .clip_sync import Clip, Runner, _resume_recording, _run, _should_stop

log = logging.getLogger("voice_memory.ingest")

SD_ROOT_ENV = "VOICE_MEMORY_CLIP_SD_ROOT"  # directory that contains REC/ (tests, manual mounts): no mount, no AT+USB
SD_DEVICE_ENV = "VOICE_MEMORY_CLIP_SD_DEVICE"  # block device of the SD card, e.g. /dev/sdb1 (default: autodetect)
MOUNT_POINT_ENV = "VOICE_MEMORY_CLIP_MOUNT"
DEFAULT_MOUNT_POINT = "/mnt/clip-sd"
MOUNT_OPTS = "ro,nosuid,nodev,noexec"
ENUM_TIMEOUT = 20  # seconds to wait for the SD card after AT+USB=on
USB_MAX_ATTEMPTS = 3  # copy/chunk attempts per session on this route (separate from the Wi-Fi/BLE counter)
CHUNK_SEC = 3600
FRAME_SEC = 0.02
CHUNK_FRAMES = int(CHUNK_SEC / FRAME_SEC)
JST = timezone(timedelta(hours=9), "Asia/Tokyo")
SKIP_STATUS = ("done", "ignored", "usb_placed")
CLIP_VENDORS = ("seeed", "clip", "respeaker")  # lsblk VENDOR/MODEL substrings that identify the Clip's SD reader
_SESSION_ID = re.compile(r"^\d{14}$")


class UsbError(RuntimeError):
    """The USB route failed for this session (or the SD card); nothing partial is left in the inbox."""


# ---------------------------------------------------------------- device / mount (runner-injectable)

def find_device(runner: Runner) -> str | None:
    """The Clip's SD card partition (or whole disk) among USB block devices, via lsblk."""
    forced = os.environ.get(SD_DEVICE_ENV)
    if forced:
        return forced if Path(forced).exists() else None
    r = runner(["lsblk", "-J", "-p", "-o", "NAME,TYPE,TRAN,VENDOR,MODEL,FSTYPE"], 15)
    if r.returncode != 0:
        return None
    try:
        disks = json.loads(r.stdout).get("blockdevices", [])
    except ValueError:
        return None
    for d in disks:
        ident = f"{d.get('vendor') or ''} {d.get('model') or ''}".lower()
        if d.get("tran") != "usb" or not any(v in ident for v in CLIP_VENDORS):
            continue
        for part in d.get("children") or []:
            if part.get("fstype"):
                return part["name"]
        if d.get("fstype"):
            return d["name"]
    return None


def wait_for_device(runner: Runner, timeout: float, sleep: Callable[[float], None], step: float = 2.0) -> str | None:
    waited = 0.0
    while True:
        dev = find_device(runner)
        if dev or waited >= timeout:
            return dev
        sleep(step)
        waited += step


def mount_point() -> Path:
    return Path(os.environ.get(MOUNT_POINT_ENV, DEFAULT_MOUNT_POINT))


def _device_mounts(runner: Runner, dev: str) -> list[tuple[Path, list[str]]]:
    """Every current mount of `dev` as (target, mount options). Desktop automounters (udisks/gvfs) mount the
    Clip's SD card read-write under /media/<user>/ as soon as AT+USB=on enumerates it."""
    r = runner(["findmnt", "-rn", "-S", dev, "-o", "TARGET,OPTIONS"], 15)
    out = []
    if r.returncode != 0:
        return out
    for line in r.stdout.splitlines():
        target, _, opts = line.strip().rpartition(" ")
        if target:  # -r escapes spaces in the target as \x20
            out.append((Path(target.replace("\\x20", " ")), opts.split(",")))
    return out


def _readable(root: Path) -> str | None:
    """None if `root` (and REC/ when present) can be listed, else the OS error. A stale mount of a vanished device
    answers with EIO or an empty directory, which scan_sessions would otherwise take for "nothing new"."""
    try:
        names = os.listdir(root)
        if "REC" in names:
            os.listdir(root / "REC")
    except OSError as e:
        return str(e)
    return None


def _mount_point_source(runner: Runner, mp: Path) -> tuple[str, list[str]] | None:
    """(source device, mount options) of whatever is mounted exactly at `mp`, or None."""
    r = runner(["findmnt", "-rn", "-o", "SOURCE,OPTIONS", str(mp)], 15)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    src, _, opts = r.stdout.strip().splitlines()[-1].partition(" ")
    return src, opts.strip().split(",")


def mount_ro(runner: Runner, dev: str, mp: Path, dry_run: bool = False) -> tuple[Path, bool]:
    """Make the SD card readable READ-ONLY. Returns (root to read from, True if this call mounted it at `mp`
    and so must unmount it). Never returns a root that cannot be listed.

    - Only read-only mounts of `dev` exist: use a readable one as it is; it is not ours, so it is left alone.
      An unreadable one (I/O error) is unmounted and replaced.
    - Any read-write mount exists (the desktop automount; also alongside a read-only one): never read while it
      exists. Unmount each read-write mount (which also flushes anything the automounter wrote), then use a
      remaining read-only mount or mount it read-only at `mp` ourselves. This is preferred over
      `remount,ro`, which would leave the automounter's mount (and its bookkeeping) in our hands after the run.
      A busy mount makes the umount fail and the run stops; there is no fallback to the read-write mount.
    - Something else is mounted at `mp` (typically a stale mount of the Clip's previous device name, e.g.
      /dev/sdb1 after the card came back as /dev/sdc1): it is unmounted, never read.
    - Not mounted: mount it read-only at `mp`.
    In dry-run nothing is mounted, unmounted or remounted: only a readable read-only mount of `dev` may be read;
    anything else is reported as an error instead."""
    existing = _device_mounts(runner, dev)
    rw = [target for target, opts in existing if "ro" not in opts]
    at_mp = _mount_point_source(runner, mp)
    if dry_run:
        if rw:
            raise UsbError(f"{dev} is mounted read-write at {rw[0]}; a real run would unmount it and mount it read-only")
        if at_mp and at_mp[0] != dev:
            raise UsbError(f"{mp} holds a stale mount of {at_mp[0]}, not {dev}; a real run would unmount it and remount")
        if not existing:
            raise UsbError(f"{dev} is not mounted; a real run would mount it read-only at {mp}")
        err = _readable(existing[0][0])
        if err:
            raise UsbError(f"{existing[0][0]} is not readable ({err}); a real run would unmount it and remount")
        return existing[0][0], False
    for target in rw:
        unmount(runner, target)
    for target, opts in existing:
        if "ro" in opts:
            if _readable(target) is None:
                return target, False
            log.warning("read-only mount %s of %s is not readable; remounting", target, dev)
            unmount(runner, target)
    at_mp = _mount_point_source(runner, mp)  # re-read: the unmounts above may have cleared it
    if at_mp:
        src, opts = at_mp
        if src == dev and "ro" not in opts:
            raise UsbError(f"{mp} is already mounted read-write; refusing to use it")
        log.warning("%s holds a mount of %s (expected %s); unmounting it", mp, src, dev)
        unmount(runner, mp)
    r = runner(["sudo", "-n", "mount", "-o", MOUNT_OPTS, dev, str(mp)], 60)
    if r.returncode != 0:
        raise UsbError(f"read-only mount of {dev} on {mp} failed: {(r.stderr or r.stdout or '').strip()[-200:]}")
    err = _readable(mp)
    if err:
        unmount(runner, mp)
        raise UsbError(f"{dev} mounted on {mp} but is not readable: {err}")
    return mp, True


def unmount(runner: Runner, mp: Path) -> None:
    r = runner(["sudo", "-n", "umount", str(mp)], 60)
    if r.returncode != 0:
        raise UsbError(f"unmount of {mp} failed: {(r.stderr or r.stdout or '').strip()[-200:]}")


def usb_present(runner: Runner = _run) -> bool:
    """True while the Clip's SD card is enumerated, i.e. the Clip is in the cradle."""
    root = os.environ.get(SD_ROOT_ENV)
    if root:
        return (Path(root).expanduser() / "REC").is_dir()
    try:
        return find_device(runner) is not None
    except Exception:  # lsblk missing/hanging must never break recording control
        return False


# ---------------------------------------------------------------- SD card -> local copy

@dataclass
class SdSession:
    id: str
    dir: Path
    meta: dict


def scan_sessions(root: Path) -> list[SdSession]:
    """Finished sessions under <root>/REC/YYYYMMDD/HH/MM/SS/session.json (the one being recorded is skipped)."""
    out = []
    for js in sorted((root / "REC").glob("*/*/*/*/session.json")):
        try:
            meta = json.loads(js.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sid = str(meta.get("id", ""))
        if not _SESSION_ID.match(sid) or meta.get("recording") or not meta.get("files"):
            continue
        out.append(SdSession(sid, js.parent, meta))
    return out


def pending(sessions: list[SdSession], state: dict) -> list[SdSession]:
    """Sessions to ingest: new ones and failed ones (any Wi-Fi/BLE attempts), not done/ignored/already placed."""
    out = []
    for s in sessions:
        entry = state.get(s.id, {})
        if entry.get("status") in SKIP_STATUS or entry.get("usb_attempts", 0) >= USB_MAX_ATTEMPTS:
            continue
        out.append(s)
    return out


def _opus_parts(d: Path) -> list[Path]:
    key = lambda p: (int(p.parent.name) if p.parent.name.isdigit() else -1, p.name)
    return sorted((p for p in d.rglob("*.opus")), key=key)


def copy_session(s: SdSession, dest_root: Path) -> Path:
    """Copy session.json, marks.bin and the opus parts (read-only on the SD side) and check files/size."""
    dest, stage = dest_root / s.id, dest_root / f".{s.id}.part"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        for p in [*s.dir.glob("session.json"), *s.dir.glob("marks.bin"), *_opus_parts(s.dir)]:
            t = stage / p.relative_to(s.dir)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, t)
        parts = _opus_parts(stage)
        size = sum(p.stat().st_size for p in parts)
        if len(parts) != int(s.meta["files"]) or size != int(s.meta["size"]) or any(p.stat().st_size == 0 for p in parts):
            raise UsbError(f"copy of {s.id} does not match session.json: {len(parts)} files / {size} bytes, "
                           f"expected {s.meta['files']} / {s.meta['size']}")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    shutil.rmtree(dest, ignore_errors=True)
    stage.replace(dest)
    return dest


# ---------------------------------------------------------------- raw opus -> 1-hour ogg chunks

def read_frames(data: bytes) -> list[bytes]:
    """Clip format: [2-byte LE length][opus frame]... (same rules as clip-sdk's parse_raw_opus_frames)."""
    off = 0
    while off + 2 <= min(200, len(data)) and not 10 <= struct.unpack_from("<H", data, off)[0] <= 500:
        off += 2
    frames = []
    while off + 2 <= len(data):
        n = struct.unpack_from("<H", data, off)[0]
        off += 2
        if n < 10 or n > 1000 or off + n > len(data):
            break
        frames.append(data[off:off + n])
        off += n
    return frames


def _crc_table() -> list[int]:
    t = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if c & 0x80000000 else (c << 1) & 0xFFFFFFFF
        t.append(c)
    return t


_CRC = _crc_table()


def _page(serial: int, seq: int, granule: int, kind: int, data: bytes) -> bytes:
    segs, rest = [], len(data)
    while rest > 0:
        segs.append(min(255, rest))
        rest -= 255
    if data and len(data) % 255 == 0:
        segs.append(0)
    head = bytearray(b"OggS\0" + bytes([kind]) + struct.pack("<QIII", granule, serial, seq, 0))
    head += bytes([len(segs)]) + bytes(segs)
    crc = 0
    for b in bytes(head) + data:
        crc = ((crc << 8) ^ _CRC[((crc >> 24) ^ b) & 0xFF]) & 0xFFFFFFFF
    struct.pack_into("<I", head, 22, crc)
    return bytes(head) + data


class OggOpusFile:
    """Minimal Ogg Opus writer (one page per packet), same layout as clip-sdk's converter."""

    def __init__(self, path: Path, sample_rate: int, channels: int):
        self.f, self.seq, self.granule, self.serial = open(path, "wb"), 0, 0, 0x12345678
        head = b"OpusHead" + bytes([1, channels]) + struct.pack("<HIHB", 312, sample_rate, 0, 0)
        vendor = b"ReSpeaker Clip"
        tags = b"OpusTags" + struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", 0)
        self._write(0, 0x02, head)
        self._write(0, 0x00, tags)

    def _write(self, granule: int, kind: int, data: bytes) -> None:
        self.f.write(_page(self.serial, self.seq, granule, kind, data))
        self.seq += 1

    def packet(self, data: bytes) -> None:
        self.granule += 960  # 20 ms at Opus' 48 kHz granule rate
        self._write(self.granule, 0x00, data)

    def close(self) -> None:
        self.f.close()


def chunk_name(session: str, index: int, start_utc: datetime) -> str:
    return f"{start_utc.astimezone(JST).strftime('%Y%m%d %H%M%S')}-{session}-part{index + 1:02d}.ogg"


def build_chunks(copy_dir: Path, session: str, meta: dict, staging: Path) -> list[Path]:
    """Write <=1 h .ogg chunks into `staging` (created fresh) and verify each one. Raises UsbError."""
    start = datetime.strptime(session, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    rate, channels = int(meta.get("sample_rate") or 16000), int(meta.get("channels") or 1)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    chunks: list[list] = []  # [path, frames]
    cur, n = None, 0
    try:
        for part in _opus_parts(copy_dir):
            for frame in read_frames(part.read_bytes()):
                if cur is None or n >= CHUNK_FRAMES:
                    if cur:
                        cur.close()
                    path = staging / chunk_name(session, len(chunks), start + timedelta(seconds=CHUNK_SEC * len(chunks)))
                    cur, n = OggOpusFile(path, rate, channels), 0
                    chunks.append([path, 0])
                cur.packet(frame)
                n += 1
                chunks[-1][1] = n
        if cur:
            cur.close()
            cur = None
        if not chunks:
            raise UsbError(f"{session}: no opus frames found")
        for path, frames in chunks:
            if not path.is_file() or path.stat().st_size == 0:
                raise UsbError(f"{path.name}: empty chunk")
            info = audio.probe(path)  # InvalidAudioError if it does not decode
            if abs(info.duration_sec - frames * FRAME_SEC) > 2.0:
                raise UsbError(f"{path.name}: duration {info.duration_sec:.1f}s, expected {frames * FRAME_SEC:.1f}s")
    except BaseException:
        if cur:
            cur.close()
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return [p for p, _ in chunks]


def place_chunks(chunks: list[Path], inbox_dir: Path) -> list[str]:
    """Move staged chunks into the inbox. A name already there is left alone (idempotent). On failure every
    file placed by this call is removed again. Returns all chunk names of the session."""
    inbox_dir.mkdir(parents=True, exist_ok=True)
    placed: list[Path] = []
    try:
        for c in chunks:
            target = inbox_dir / c.name
            if target.exists():
                continue
            os.replace(c, target)
            placed.append(target)
    except BaseException:
        for t in placed:
            t.unlink(missing_ok=True)
        raise
    return [c.name for c in chunks]


# ---------------------------------------------------------------- deletion after transcription

def chunks_terminal(names: list[str], inbox_state: dict) -> bool:
    """Every chunk is finished: done, duplicate/deleted skipped, or silence-failed.

    A bare skipped (no memory_id, no done/deleted reason) is an untranscribed chunk that a
    killed inbox run left behind; it must never count as finished, or the session would be
    deleted from the Clip before transcription.
    """
    if not names:
        return False
    for n in names:
        e = inbox_state.get(n) or {}
        if inbox.is_terminal(e):
            continue
        if e.get("status") == "failed" and inbox.EMPTY_TRANSCRIPT in (e.get("error") or ""):
            continue
        return False
    return True


def deletable(state: dict, inbox_state: dict) -> list[str]:
    out = []
    for sid, e in state.items():
        u = e.get("usb") if isinstance(e, dict) else None
        if isinstance(u, dict) and u.get("chunks") and not u.get("deleted_at") and chunks_terminal(u["chunks"], inbox_state):
            out.append(sid)
    return out


def delete_finished(clip: Clip, state: dict, inbox_state: dict, out: dict, dry_run: bool, now: str) -> None:
    todo = deletable(state, inbox_state)
    if dry_run:
        out["would_delete"] = todo
        return
    if not todo:
        return
    if clip.usb("off") is None:  # SD reader off before touching the Clip's files; unreachable -> retry next run
        log.warning("Clip not reachable for AT+USB=off; %d session(s) stay on the Clip until the next run", len(todo))
        return
    for sid in todo:
        u = state[sid]["usb"]
        u["delete_attempts"] = u.get("delete_attempts", 0) + 1
        err = clip.delete_session(sid)
        if err is None:
            u.update(deleted_at=now, delete_error=None)
            out["deleted"].append(sid)
            log.info("deleted session %s from the Clip", sid)
        else:
            u["delete_error"] = err
            out["delete_failed"].append(sid)
            log.warning("could not delete session %s from the Clip: %s", sid, err)


# ---------------------------------------------------------------- orchestration

def run_usb(clip: Clip, state: dict, *, inbox_dir: Path, recordings: Path, inbox_state: dict | None = None,
            runner: Runner = _run, dry_run: bool = False, follow_charger: bool = True,
            sleep: Callable[[float], None] = time.sleep, enum_timeout: float = ENUM_TIMEOUT,
            now: str | None = None) -> dict:
    """Mutates `state` (not on dry-run). Returns {"clip", "usb", "new", "placed", "failed", "deleted",
    "delete_failed", "would_delete", "error"}; "done" mirrors "placed" for the shared failure notifier."""
    now = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
    out: dict = {"mode": "usb", "clip": None, "usb": False, "new": [], "placed": [], "done": [], "failed": [],
                 "deleted": [], "delete_failed": [], "would_delete": [], "error": None}
    forced_root = os.environ.get(SD_ROOT_ENV)
    dev = None
    info = clip.control("state")
    out["clip"] = info["state"] if info else None
    if not forced_root:
        dev = find_device(runner)
        if dev is None:
            dev = _bring_up_usb(clip, info, out, runner, dry_run, follow_charger, sleep, enum_timeout)
            if dev is None:
                if not dry_run:
                    _idle_charger_logic(clip, info, out, follow_charger)
                log.info("Clip SD card is not available over USB; nothing to ingest")
                out["error"] = "usb unavailable"
                return out
    out["usb"] = True
    if info and info["state"] == "RECORDING" and follow_charger and not dry_run and "stopped" not in out:
        log.info("Clip is in the cradle (USB) and recording; stopping it so the session is finalized")
        info = clip.control("stop") or info
        out["clip"], out["stopped"] = info["state"], info["state"] == "IDLE"

    copies: dict[str, tuple[SdSession, Path]] = {}
    mp = mount_point()
    mounted = False
    try:
        if forced_root:
            root = Path(forced_root).expanduser()
        else:
            root, mounted = mount_ro(runner, dev, mp, dry_run)
        todo = pending(scan_sessions(root), state)
        out["new"] = [s.id for s in todo]
        if not dry_run:
            for s in todo:
                try:
                    copies[s.id] = (s, copy_session(s, recordings / "clip-usb"))
                except (UsbError, OSError) as e:
                    _fail(state.setdefault(s.id, {}), out, s.id, e)
    except UsbError as e:
        out["error"] = str(e)
        log.error("%s", e)
    finally:
        if mounted:
            try:
                unmount(runner, mp)
            except UsbError as e:
                out["error"] = str(e)
                log.error("%s", e)
    if out["error"]:
        return out  # unmount/mount trouble: nothing from this mount is ingested

    for sid, (s, copy_dir) in copies.items():
        entry = state.setdefault(sid, {})
        staging = inbox_dir.parent / ".clip-usb-staging" / sid
        try:
            names = place_chunks(build_chunks(copy_dir, sid, s.meta, staging), inbox_dir)
            entry.update(status="usb_placed", error=None)
            entry["usb"] = {"chunks": names, "copy": str(copy_dir), "files": s.meta["files"], "size": s.meta["size"],
                            "placed_at": now}
            out["placed"].append(sid)
            out["done"].append(sid)
        except (UsbError, InvalidAudioError, OSError) as e:
            _fail(entry, out, sid, e)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    delete_finished(clip, state, inbox_state or {}, out, dry_run, now)
    return out


def _fail(entry: dict, out: dict, sid: str, e: Exception) -> None:
    entry["usb_attempts"] = entry.get("usb_attempts", 0) + 1
    entry.update(status="failed", error=f"usb: {e}"[:300])
    out["failed"].append(sid)
    log.error("session %s failed on the USB route (attempt %d/%d): %s", sid, entry["usb_attempts"],
              USB_MAX_ATTEMPTS, e)


def _bring_up_usb(clip: Clip, info: dict | None, out: dict, runner: Runner, dry_run: bool, follow_charger: bool,
                  sleep, enum_timeout: float) -> str | None:
    """AT+USB=on and wait for the SD card. A recording Clip is only touched when it is on the charger."""
    if dry_run or info is None:
        return None
    if info["state"] == "RECORDING":
        if not (follow_charger and _should_stop(info)):
            return None
        info = clip.control("stop") or info
        out["clip"], out["stopped"] = info["state"], info["state"] == "IDLE"
    if info["state"] != "IDLE":
        return None
    clip.usb("on")
    dev = wait_for_device(runner, enum_timeout, sleep)
    if dev is None:
        clip.usb("off")  # nothing enumerated: not in the cradle; leave the Clip as we found it
    return dev


def _idle_charger_logic(clip: Clip, info: dict | None, out: dict, follow_charger: bool) -> None:
    """USB not available: keep the pre-existing behaviour of setting an idle Clip recording off the charger."""
    if follow_charger and info and info["state"] == "IDLE" and not info.get("charging"):
        _resume_recording(clip, out)
