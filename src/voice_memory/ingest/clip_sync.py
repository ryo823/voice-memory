"""voice-memory-clip-sync: fetch new reSpeaker Clip sessions and ingest them.

Meant to run from a timer. The default route is USB (clip_usb.py: the cradle's SD card reader, mounted read-only,
sessions split into 1-hour chunks for data/inbox, the Clip-side session deleted over BLE once every chunk is
transcribed). The Wi-Fi -> BLE route below runs only when explicitly opted in (--wifi-ble or
VOICE_MEMORY_CLIP_WIFI_BLE=1); it never deletes anything from the Clip.

Recording follows the charger: a Clip that is recording while charging is stopped (so the session is
finalized and fetched); an idle Clip that is off the charger is set recording again after the fetch.
The charging flag is unreliable on a full battery, so a Clip that has been recording for a long time with a
high battery is treated the same way (stopped, fetched, then recording is resumed).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import notify
from ..database import PROJECT_ROOT
from . import config
from .audio import InvalidAudioError
from .cli import _setup_logging
from .pipeline import IngestError, process_file
from .summarize import ClaudeSummarizer
from .transcribe import WhisperTranscriber

log = logging.getLogger("voice_memory.ingest")

CLIP_MAC = "C3:31:EB:7C:F4:8D"
SDK = Path.home() / "clip-sdk"
MAX_ATTEMPTS = 3
UNREACHABLE_AFTER = 12 * 3600  # notify when the Clip has not answered over BLE for this long
FULL_BATTERY = 80  # percent; at or above this, a long recording is cut and fetched even if "not charging"
LONG_RECORDING = 3600  # seconds
FETCH_TIMEOUT = 1800  # a multi-hour session is ~100 MB over a slow ClipAP link
CONTROL = PROJECT_ROOT / "scripts" / "clip_control.py"
BLE_SYNC = PROJECT_ROOT / "scripts" / "clip_ble_sync.py"
BLE_FALLBACK_ENV = "VOICE_MEMORY_CLIP_BLE_FALLBACK"  # "0" disables the BLE fallback
WIFI_BLE_ENV = "VOICE_MEMORY_CLIP_WIFI_BLE"  # "1" opts in to the Wi-Fi/BLE fetch route (default: USB only)
_PART_RE = re.compile(r"^\d{4}\.opus$")
SESSION_RE = re.compile(r"^\s+(\d{14}):")

Runner = Callable[[list[str], int], subprocess.CompletedProcess]


def _run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def state_path() -> Path:
    env = os.environ.get("VOICE_MEMORY_CLIP_STATE")
    return Path(env).expanduser() if env else PROJECT_ROOT / "data" / "clip_sync_state.json"


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def parse_sessions(output: str) -> list[str]:
    return [m.group(1) for line in output.splitlines() if (m := SESSION_RE.match(line))]


def parse_ble_report(output: str) -> dict | None:
    """The BLE helper's last JSON line: {"complete", "files_before", "files_after", "total"}."""
    for line in reversed((output or "").strip().splitlines()):
        try:
            rep = json.loads(line)
        except ValueError:
            continue
        if isinstance(rep, dict) and "complete" in rep:
            return rep
    return None


class PartialFetch(Exception):
    """BLE fetch is incomplete but made progress: the session stays pending and no attempt is consumed."""

    def __init__(self, files: int, total: int | None):
        super().__init__(f"{files}/{total if total else '?'} files downloaded")
        self.files, self.total = files, total


def parse_clip_info(output: str) -> dict | None:
    try:
        info = json.loads(output.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
    return info if isinstance(info, dict) and "state" in info else None


@dataclass
class Clip:
    runner: Runner = _run
    sdk: Path = SDK
    mac: str = CLIP_MAC

    def _cli(self, *args: str, timeout: int = 60) -> subprocess.CompletedProcess:
        cmd = [str(self.sdk / "venv/bin/python"), str(self.sdk / "src/tools/clip-cli.py"),
               "--device", self.mac, "--timeout", "20", *args]
        return self.runner(cmd, timeout)

    def control(self, action: str) -> dict | None:
        """action: state | stop | start. Returns {"state", "charging", "battery"} after the action."""
        cmd = [str(self.sdk / "venv/bin/python"), str(CONTROL), self.mac, action]
        r = self.runner(cmd, 60)
        return parse_clip_info(r.stdout) if r.returncode == 0 else None

    def usb(self, action: str) -> dict | None:
        """action: on | off. AT+USB=on/off; returns {"state", ..., "usb": bool} or None if the Clip did not answer."""
        cmd = [str(self.sdk / "venv/bin/python"), str(CONTROL), self.mac, f"usb-{action}"]
        r = self.runner(cmd, 60)
        if r.returncode != 0:
            return None
        info = parse_clip_info(r.stdout)
        if info is not None:
            try:
                info["usb"] = bool(json.loads(r.stdout.strip().splitlines()[-1]).get("usb"))
            except ValueError:
                pass
        return info

    def delete_session(self, session: str) -> str | None:
        """AT+DELETE=<session> over BLE (clip-cli delete). Returns None on success, else an error text."""
        try:
            r = self._cli("delete", session, timeout=90)
        except subprocess.TimeoutExpired:
            return "delete timed out"
        if r.returncode == 0 and f"Deleted: {session}" in (r.stdout or ""):
            return None
        return ((r.stdout or "") + (r.stderr or "")).strip()[-300:] or f"exit {r.returncode}"

    def sessions(self) -> list[str] | None:
        r = self._cli("list")
        return parse_sessions(r.stdout) if r.returncode == 0 else None

    def fetch(self, session: str, script: Path) -> Path | None:
        """Wi-Fi first, then BLE. The ogg is returned only after a verified complete fetch.

        Raises PartialFetch when the BLE fallback is incomplete but downloaded more files than before.
        """
        d = self.sdk / "recordings" / "Clip" / session
        ogg = d / f"{session}.ogg"
        ogg.unlink(missing_ok=True)  # never mistake a partial file from an earlier attempt for this fetch
        r = self.runner([str(script), session], FETCH_TIMEOUT + 60)
        if r.returncode == 0 and ogg.is_file() and ogg.stat().st_size > 0:
            return ogg
        log.warning("fetch script for %s exited %d: %s", session, r.returncode, (r.stdout or "")[-300:])
        ogg.unlink(missing_ok=True)  # a non-zero Wi-Fi exit never vouches for a file it left behind
        if os.environ.get(BLE_FALLBACK_ENV) == "0":
            return None
        return self._fetch_ble(session, d, ogg)

    def _fetch_ble(self, session: str, d: Path, ogg: Path) -> Path | None:
        log.info("Wi-Fi fetch of %s failed; falling back to BLE", session)
        self._cli("wifi", "off")  # a failed Wi-Fi attempt may leave the Clip's AP up; best effort
        ogg.unlink(missing_ok=True)
        before = _count_parts(d)
        # Same budget as Wi-Fi: the helper's own deadline is FETCH_TIMEOUT, the runner's kills it only if it hangs.
        cmd = [str(self.sdk / "venv/bin/python"), str(BLE_SYNC), self.mac, session, str(d),
               "--timeout", str(FETCH_TIMEOUT)]
        try:
            r = self.runner(cmd, FETCH_TIMEOUT + 60)
            rc, rep = r.returncode, parse_ble_report(r.stdout)
        except subprocess.TimeoutExpired:
            rc, rep = -1, None
        after = _count_parts(d)
        total = rep.get("total") if rep else None
        if rep:
            before, after = rep.get("files_before", before), rep.get("files_after", after)
        if rc == 0 and rep and rep.get("complete") is True and ogg.is_file() and ogg.stat().st_size > 0:
            log.info("BLE fetch of %s complete: %s/%s files", session, after, total)
            return ogg
        ogg.unlink(missing_ok=True)  # incomplete: whatever is there must not be ingested
        log.warning("BLE fetch of %s incomplete (exit %s): %s -> %s of %s files", session, rc, before, after,
                    total if total else "?")
        if after > before:
            raise PartialFetch(after, total)
        return None


def _count_parts(d: Path) -> int:
    try:
        return sum(1 for p in d.iterdir() if _PART_RE.match(p.name) and p.stat().st_size > 0)
    except OSError:
        return 0


def sync(clip: Clip, state: dict, ingest: Callable[[Path], dict], script: Path, dry_run: bool = False,
         follow_charger: bool = True, usb_present: Callable[[], bool] | None = None) -> dict:
    """Returns {"clip": state|None, "new": [...], "done": [...], "failed": [...], "partial": [...]}.

    Mutates `state`. "partial": BLE fetch progressed but is not complete; the session stays pending."""
    out: dict = {"clip": None, "new": [], "done": [], "failed": [], "partial": []}
    info = clip.control("state")
    out["clip"] = info["state"] if info else None
    if info is None:
        log.info("Clip not reachable over BLE; nothing to do")
        return out
    if info["state"] == "RECORDING" and follow_charger and not dry_run and _should_stop(info):
        log.info("Clip is recording on the charger or with a full battery; stopping the recording")
        info = clip.control("stop") or info
        out["clip"] = info["state"]
        out["stopped"] = info["state"] == "IDLE"
    if info["state"] != "IDLE":
        log.info("Clip is %s; not touching it", info["state"])
        return out
    # A cradle's USB port means "on the charger" even when the charging flag reads false on a full battery.
    resume = follow_charger and not dry_run and not info.get("charging") and not (usb_present and usb_present())
    try:
        _fetch_new(clip, state, ingest, script, dry_run, out)
    finally:
        if resume:
            _resume_recording(clip, out)
    return out


def _should_stop(info: dict) -> bool:
    if info.get("charging"):
        return True
    return (info.get("battery") or 0) >= FULL_BATTERY and (info.get("duration") or 0) >= LONG_RECORDING


def _resume_recording(clip: Clip, out: dict) -> None:
    clip._cli("wifi", "off")  # the Clip refuses to record while its AP is up; failure is fine, start reports it
    # Right after a Wi-Fi fetch the Clip is briefly WIFI_SYNC and may refuse; the next run retries.
    info = clip.control("start")
    out["resumed"] = bool(info and info["state"] == "RECORDING")
    if not out["resumed"]:
        log.warning("could not restart recording (clip: %s)", info and info["state"])


def _fetch_new(clip: Clip, state: dict, ingest: Callable[[Path], dict], script: Path, dry_run: bool,
               out: dict) -> None:
    sessions = clip.sessions()
    if sessions is None:
        log.warning("could not list Clip sessions")
        return
    for s in sessions:
        entry = state.get(s, {})
        if entry.get("status") in ("done", "ignored", "usb_placed") or entry.get("attempts", 0) >= MAX_ATTEMPTS:
            continue
        out["new"].append(s)
    if dry_run:
        return
    for s in out["new"]:
        entry = state.setdefault(s, {})
        entry["attempts"] = entry.get("attempts", 0) + 1
        try:
            ogg = clip.fetch(s, script)
            if ogg is None:
                raise IngestError("fetch produced no .ogg")
            result = ingest(ogg)
            if result.get("status") == "skipped" and result.get("reason") == "processing":
                # Claimed by a killed run and not yet stale; retry later, do not burn an attempt
                # and do not mark done (the audio has not been transcribed).
                entry["attempts"] -= 1
                entry.update(status="failed", error="ingest already in progress; will retry")
                log.info("session %s deferred: ingest claim still fresh; will retry", s)
                continue
            entry.update(status="done", memory_id=result.get("memory_id"), error=None)
            out["done"].append(s)
        except PartialFetch as p:
            # Progress is bounded by the file count, so not charging an attempt cannot loop forever.
            entry["attempts"] -= 1
            entry.update(ble_files=p.files, ble_total=p.total)
            out["partial"].append(s)
            log.info("session %s: BLE fetch partial (%s); will resume next run", s, p)
        except (IngestError, InvalidAudioError, subprocess.TimeoutExpired, OSError) as e:
            entry.update(status="failed", error=str(e)[:300])
            out["failed"].append(s)
            log.error("session %s failed (attempt %d/%d): %s", s, entry["attempts"], MAX_ATTEMPTS, e)


def _report(result: dict, state: dict, now: float | None = None) -> None:
    """Failure notifications. Never includes transcripts or error details, only counts and session ids."""
    now = time.time() if now is None else now
    if result["failed"]:
        notify.notify("clip-sync", f"{len(result['failed'])} session(s) failed to ingest: "
                      f"{', '.join(result['failed'][:5])}; see logs/ingest.log")
    elif result["done"] or not result["new"]:
        notify.resolve("clip-sync")
    meta = state.setdefault("_meta", {})
    if result["clip"] is not None:
        meta["last_reachable"] = now
        notify.resolve("clip-unreachable")
    else:
        last = meta.setdefault("last_reachable", now)
        if now - last > UNREACHABLE_AFTER:
            notify.notify("clip-unreachable", f"Clip not reachable over BLE for {int((now - last) // 3600)}h")


def _main_usb(args, path: Path, state: dict) -> int:
    """Default route: SD card over USB. Runs under main()'s lock; transcription stays with voice-memory-inbox."""
    from . import clip_usb, inbox
    result = {}
    try:
        result = clip_usb.run_usb(Clip(), state, inbox_dir=inbox.inbox_dir(), recordings=config.recordings_dir(),
                                  inbox_state=load_state(inbox.state_path()), dry_run=args.dry_run,
                                  follow_charger=not args.no_charger_control)
        if not args.dry_run:
            _report(result, state)
    finally:
        if not args.dry_run:
            save_state(path, state)
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result.get("failed") or result.get("delete_failed") else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voice-memory-clip-sync", description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="only report what would be fetched/deleted; changes no state, inbox, SD card or Clip setting")
    ap.add_argument("--wifi-ble", action="store_true",
                    help=f"opt in to the Wi-Fi/BLE fetch route instead of USB (or set {WIFI_BLE_ENV}=1)")
    ap.add_argument("--ignore", nargs="+", metavar="SESSION", help="mark sessions as never to ingest, then exit")
    ap.add_argument("--retry", nargs="+", metavar="SESSION", help="reset failed sessions so they are tried again")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--no-charger-control", action="store_true",
                    help="never stop/start recording based on the charger")
    args = ap.parse_args(argv)

    _setup_logging()
    config.load_dotenv()
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("another clip-sync is running; exiting")
            return 0
        state = load_state(path)
        for s in args.ignore or []:
            state[s] = {"status": "ignored"}
        for s in args.retry or []:
            state.pop(s, None)
        if args.ignore or args.retry:
            save_state(path, state)
            return 0

        if not (args.wifi_ble or os.environ.get(WIFI_BLE_ENV) == "1"):
            return _main_usb(args, path, state)

        whisper = os.environ.get("VOICE_MEMORY_WHISPER_MODEL", config.DEFAULT_WHISPER_MODEL)
        claude = os.environ.get("VOICE_MEMORY_CLAUDE_MODEL", config.DEFAULT_CLAUDE_MODEL)
        transcriber = WhisperTranscriber(whisper)
        summarizer = None if args.no_summary else ClaudeSummarizer(claude)
        script = PROJECT_ROOT / "scripts" / "clip_wifi_sync.sh"
        try:
            from . import clip_usb
            result = sync(Clip(), state, lambda p: process_file(p, transcriber, summarizer), script, args.dry_run,
                          not args.no_charger_control, usb_present=clip_usb.usb_present)
            if not args.dry_run:
                _report(result, state)
        finally:
            if not args.dry_run:
                save_state(path, state)
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
