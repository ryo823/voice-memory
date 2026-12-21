"""Speaker diarization (best effort; never blocks ingestion).

Unit of work is a conversation (speech spans joined until a pause of split.gap seconds, capped at
max_conversation_sec), found before the 15-minute memory split. Turns are kept in file-absolute seconds and
assigned to memories by overlap. The engine (sherpa-onnx) runs in a subprocess in its own venv; see diarize_cli.py.

Guardrails, all pure functions of the raw turns so thresholds can change without re-running the engine:
  absorb   clusters under absorb_ratio of the speech or absorb_sec seconds merge into the largest cluster,
           then clusters beyond max_speakers (smallest first)
  gate     labels are drawn only with 2+ speakers where the 2nd has gate_ratio / gate_sec of the speech
  assign   a Whisper segment takes the speaker overlapping most; below min_overlap it is "?"
Labels (話者A, B, ...) are by descending speech and only mean something inside one conversation.
The DB transcript is never modified: labels exist only in the text handed to the summarizer.
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from . import split
from .config import DiarizeConfig
from .transcribe import SAMPLE_RATE, TimedTranscript

log = logging.getLogger("voice_memory.ingest")

Turn = tuple[float, float, int]  # start, end (file-absolute seconds), raw speaker id
UNKNOWN = "?"


class DiarizeError(RuntimeError):
    pass


class Diarizer(Protocol):
    def diarize(self, audio: Path, start: float, end: float) -> list[Turn]:
        """Turns of audio[start:end] in file-absolute seconds."""


# ---------------------------------------------------------------- pure functions

def _totals(turns: list[Turn]) -> dict[int, float]:
    t: dict[int, float] = {}
    for a, b, k in turns:
        t[k] = t.get(k, 0.0) + max(0.0, b - a)
    return t


def normalize_turns(turns: list[Turn], cfg: DiarizeConfig) -> list[Turn]:
    """Absorb small clusters and clusters beyond max_speakers into the largest; relabel 0.. by descending speech."""
    totals = _totals(turns)
    if not totals:
        return []
    all_sec = sum(totals.values())
    largest = max(totals, key=lambda k: (totals[k], -k))
    merge = {k: largest for k, v in totals.items()
             if k != largest and (v < cfg.absorb_ratio * all_sec or v < cfg.absorb_sec)}
    keep = sorted((k for k in totals if k not in merge), key=lambda k: (-totals[k], k))
    for k in keep[max(1, cfg.max_speakers):]:
        merge[k] = largest
    out = [(a, b, merge.get(k, k)) for a, b, k in turns]
    order = sorted(_totals(out).items(), key=lambda kv: (-kv[1], kv[0]))
    rank = {k: i for i, (k, _) in enumerate(order)}
    return [(a, b, rank[k]) for a, b, k in out]


def should_label(turns: list[Turn], cfg: DiarizeConfig) -> bool:
    """Drawing gate on normalized turns: a real second speaker, not residue of clustering."""
    totals = sorted(_totals(turns).values(), reverse=True)
    if len(totals) < 2:
        return False
    return totals[1] >= cfg.gate_ratio * sum(totals) and totals[1] >= cfg.gate_sec


def assign_segment(s0: float, s1: float, turns: list[Turn], min_overlap: float) -> int | None:
    """Speaker with the largest overlap, or None when its overlap is under min_overlap of the segment."""
    per: dict[int, float] = {}
    for a, b, k in turns:
        ov = min(s1, b) - max(s0, a)
        if ov > 0:
            per[k] = per.get(k, 0.0) + ov
    if not per or s1 <= s0:
        return None
    best = max(per, key=lambda k: (per[k], -k))
    return best if per[best] / (s1 - s0) >= min_overlap else None


def speaker_label(k: int | None) -> str:
    return "話者" + (UNKNOWN if k is None else chr(ord("A") + k))


@dataclass
class Conversation:
    start: float
    end: float
    turns: list[Turn]  # normalized
    labeled: bool


def prepare(raw: list[dict], cfg: DiarizeConfig) -> list[Conversation]:
    return [Conversation(c["start"], c["end"], t, should_label(t, cfg))
            for c in raw for t in [normalize_turns([tuple(x) for x in c["turns"]], cfg)]]


def render_labeled(segments: list[tuple[float, float, str]], convs: list[Conversation],
                   cfg: DiarizeConfig) -> str | None:
    """Text for the summarizer with 話者X: prefixes, consecutive same-speaker segments joined. Segments outside a
    labeled conversation stay plain. None when no segment falls in a labeled conversation (use the plain text)."""
    lines: list[list] = []  # [conversation index | None, label | None, [texts]]
    any_label = False
    for s0, s1, text in segments:
        text = text.strip()
        if not text:
            continue
        ov = [max(0.0, min(s1, c.end) - max(s0, c.start)) for c in convs]
        ci = ov.index(max(ov)) if ov and max(ov) > 0 else None
        if ci is None or not convs[ci].labeled:
            key, label = None, None
        else:
            key, label = ci, speaker_label(assign_segment(s0, s1, convs[ci].turns, cfg.min_overlap))
            any_label = True
        if lines and lines[-1][0] == key and lines[-1][1] == label:
            lines[-1][2].append(text)
        else:
            lines.append([key, label, [text]])
    if not any_label:
        return None
    return "\n".join((f"{lab}: " if lab else "") + " ".join(t) for _, lab, t in lines)


# ---------------------------------------------------------------- engine (subprocess)

def extract_wav(src: Path, start: float, end: float, dest: Path) -> None:
    """Decode src[start:end] to a mono 16 kHz wav, streaming (PyAV handles m4a, which soundfile cannot)."""
    import av

    with av.open(str(src)) as container, wave.open(str(dest), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        stream = container.streams.audio[0]
        if start > 1:
            container.seek(int((start - 1) * av.time_base))
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                t0 = float(f.pts * f.time_base) if f.pts is not None else None
                pcm = f.to_ndarray().reshape(-1)
                if t0 is None:
                    continue
                if t0 + len(pcm) / SAMPLE_RATE <= start:
                    continue
                if t0 >= end:
                    return
                lo = max(0, int(round((start - t0) * SAMPLE_RATE)))
                hi = min(len(pcm), int(round((end - t0) * SAMPLE_RATE)))
                if hi > lo:
                    w.writeframes(pcm[lo:hi].tobytes())


class SubprocessDiarizer:
    def __init__(self, cfg: DiarizeConfig):
        self.cfg = cfg

    def diarize(self, audio: Path, start: float, end: float) -> list[Turn]:
        c = self.cfg
        for what, p in (("worker python", c.python), ("segmentation model", c.segmentation_model),
                        ("embedding model", c.embedding_model)):
            if not Path(p).is_file():
                raise DiarizeError(f"{what} not found: {p}")
        worker = Path(__file__).with_name("diarize_cli.py")
        with tempfile.TemporaryDirectory(prefix="vm-diarize-") as tmp:
            wav = Path(tmp) / "chunk.wav"
            extract_wav(audio, start, end, wav)
            cmd = [str(c.python), "-I", str(worker), "--audio", str(wav),
                   "--segmentation-model", str(c.segmentation_model), "--embedding-model", str(c.embedding_model),
                   "--threshold", str(c.threshold), "--num-threads", str(c.num_threads)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5 * (end - start) + 300)
            except subprocess.TimeoutExpired as e:
                raise DiarizeError("diarization worker timed out") from e
            except OSError as e:
                raise DiarizeError(f"could not start diarization worker: {e}") from e
        if r.returncode != 0:
            raise DiarizeError(f"diarization worker exited {r.returncode}: {r.stderr.strip()[-300:]}")
        try:
            return [(start + float(a), start + float(b), int(k)) for a, b, k in json.loads(r.stdout)["turns"]]
        except (ValueError, KeyError, TypeError) as e:
            raise DiarizeError(f"bad worker output: {e}") from e


# ---------------------------------------------------------------- orchestration

def run_diarization(conn, sha: str, audio: Path, timed: TimedTranscript | None, split_cfg: split.SplitConfig,
                    cfg: DiarizeConfig, diarizer: Diarizer | None = None) -> list[dict] | None:
    """Diarize every conversation of a file and record the result in diarization_runs. Returns the raw
    conversations ([{start, end, turns}]) when status is ok, else None. NEVER raises: a failure is recorded."""
    try:
        if timed is None:
            return None
        row = conn.execute("SELECT model_id, status, turns_json FROM diarization_runs WHERE sha256 = ?",
                           (sha,)).fetchone()
        if row and row["model_id"] == cfg.model_id and row["status"] in ("ok", "skipped"):
            return json.loads(row["turns_json"]) if row["status"] == "ok" else None
        diarizer = diarizer or SubprocessDiarizer(cfg)
        convs, status, error = [], "skipped", None
        try:
            for start, end, speech in split.conversations(timed, split_cfg):
                if speech < cfg.min_total_speech_sec:
                    continue
                end = min(end, start + cfg.max_conversation_sec)
                turns = diarizer.diarize(audio, start, end)
                convs.append({"start": start, "end": end, "turns": [list(t) for t in turns]})
            if convs:
                status = "ok"
        except Exception as e:  # noqa: BLE001 - best effort by design
            status, error, convs = "failed", f"{type(e).__name__}: {e}"[:1000], []
            log.warning("diarization failed for %s: %s", audio.name, error)
        n = max((len(_totals([tuple(t) for t in c["turns"]])) for c in convs), default=0)
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO diarization_runs "
                "(sha256, model_id, status, turns_json, n_speakers, error, created_at) VALUES (?,?,?,?,?,?,?)",
                (sha, cfg.model_id, status, json.dumps(convs) if status == "ok" else None,
                 n if status == "ok" else None, error, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return convs if status == "ok" else None
    except Exception:  # noqa: BLE001 - even bookkeeping must not stop ingestion
        log.exception("diarization bookkeeping failed for %s", audio.name)
        return None
