#!/usr/bin/env python3
"""BLE fallback fetch, run with the clip-sdk venv: `clip_ble_sync.py MAC SESSION OUTPUT_DIR [--timeout S]`.

OUTPUT_DIR is `<sdk>/recordings/Clip/<session>`, the directory clip-sync (and the Wi-Fi script) use, so
resumable NNNN.opus files and the final `<session>.ogg` land where clip-sync expects them.

Prints one JSON line `{"complete", "files_before", "files_after", "total"}` (plus "error" on failure).
Exit: 0 complete (ogg written) | 2 incomplete (no ogg; may still have made progress) | 3 error.

The SDK returns a partial result without error when a transfer stalls, so completeness is decided here from
the files on disk against the session's file count on the Clip: a merged .opus/.ogg exists only when every
NNNN.opus (1..total) is present. Nothing is ever deleted from the Clip (delete_after is always False).
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "clip-sdk" / "src"))

EXIT_COMPLETE, EXIT_INCOMPLETE, EXIT_ERROR = 0, 2, 3
_PART = re.compile(r"^(\d{4})\.opus$")


def local_parts(d: Path) -> set[int]:
    """Indices of the non-empty NNNN.opus files in d (the merged <session>.opus is not one of them)."""
    return {int(m.group(1)) for p in d.glob("*.opus") if (m := _PART.match(p.name)) and p.stat().st_size > 0}


def first_missing(parts: set[int], total: int) -> int | None:
    return next((i for i in range(1, total + 1) if i not in parts), None)


def merge_parts(d: Path, total: int, out: Path) -> None:
    with open(out, "wb") as f:
        for i in range(1, total + 1):
            f.write((d / f"{i:04d}.opus").read_bytes())


async def fetch_session(session, out_dir: Path, get_info, download, convert) -> tuple[int, dict]:
    """get_info() -> info(files, channels, sample_rate); download(start_file); convert(opus, ogg, rate, ch) -> bool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    merged, ogg = out_dir / f"{session}.opus", out_dir / f"{session}.ogg"
    for stale in (merged, ogg):  # never trust a merge from an earlier (possibly partial) run
        stale.unlink(missing_ok=True)
    before = local_parts(out_dir)
    report = {"complete": False, "files_before": len(before), "files_after": len(before), "total": 0}
    try:
        info = await get_info()
        report["total"] = total = info.files
        if total <= 0:
            report["error"] = "session has no files on the Clip"
            return EXIT_ERROR, report
        missing = first_missing(before, total)
        if missing is not None:
            # An explicit start file also skips the SDK's "already synced on the device" shortcut.
            await download(f"{missing:04d}.opus")
        after = local_parts(out_dir)
        report["files_after"] = len(after)
        if first_missing(after, total) is not None:
            return EXIT_INCOMPLETE, report
        merge_parts(out_dir, total, merged)
        if not convert(merged, ogg, info.sample_rate, info.channels) or not ogg.is_file() or ogg.stat().st_size == 0:
            ogg.unlink(missing_ok=True)
            report["error"] = "ogg conversion failed"
            return EXIT_ERROR, report
        report["complete"] = True
        return EXIT_COMPLETE, report
    except Exception as e:  # BLE drops etc.: still report progress made before the failure
        report["error"] = f"{type(e).__name__}: {e}"[:200]
        report["files_after"] = len(local_parts(out_dir))
        return EXIT_ERROR, report
    finally:
        if not report["complete"]:
            for partial in (merged, ogg):  # an incomplete session must leave no mergeable/ingestable file
                partial.unlink(missing_ok=True)


async def main(mac: str, session: str, out_dir: Path, timeout: float) -> tuple[int, dict]:
    from clip import ClipCommands, ClipDevice, SessionSync
    from clip.codec import convert_to_ogg_opus

    async with ClipDevice(address=mac) as device:
        cmds = ClipCommands(device)
        sync = SessionSync(device, cmds)
        return await fetch_session(
            session, out_dir,
            lambda: cmds.get_session_info(session),
            lambda start: asyncio.wait_for(
                sync.sync(session, out_dir, delete_after=False, force=True, start_file=start), timeout),
            lambda src, dst, rate, ch: convert_to_ogg_opus(src, dst, sample_rate=rate, channels=ch),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mac")
    ap.add_argument("session")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    try:
        code, rep = asyncio.run(main(a.mac, a.session, a.output_dir, a.timeout))
    except Exception as e:  # could not even connect
        code, rep = EXIT_ERROR, {"complete": False, "files_before": 0, "files_after": 0, "total": 0,
                                 "error": f"{type(e).__name__}: {e}"[:200]}
    print(json.dumps(rep))
    sys.exit(code)
