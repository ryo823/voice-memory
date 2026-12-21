"""Settings from environment variables, optionally seeded from <project root>/.env.

Secrets are never logged. The .env file should be chmod 600.
"""
from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from ..database import PROJECT_ROOT

log = logging.getLogger("voice_memory.ingest")

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing variables."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        log.warning("%s is accessible by other users; run: chmod 600 %s", path, path)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def recordings_dir() -> Path:
    env = os.environ.get("VOICE_MEMORY_RECORDINGS")
    if env:
        return Path(env).expanduser().resolve()
    return PROJECT_ROOT / "data" / "recordings"


DIARIZATION_MODES = ("off", "shadow", "on")


@dataclass(frozen=True)
class DiarizeConfig:
    """Speaker diarization settings (VOICE_MEMORY_DIARIZATION*). `off` (default) does nothing, `shadow` runs and
    stores the turns without using them, `on` also labels speakers in the text sent to the summarizer."""
    mode: str = "off"
    python: Path = PROJECT_ROOT / ".venv-diarize" / "bin" / "python"
    segmentation_model: Path = PROJECT_ROOT / "models" / "sherpa-onnx-pyannote-segmentation-3-0" / "model.int8.onnx"
    embedding_model: Path = PROJECT_ROOT / "models" / "wespeaker_en_voxceleb_resnet34.onnx"
    threshold: float = 0.7          # clustering threshold
    num_threads: int = 2
    max_speakers: int = 4
    min_total_speech_sec: float = 60.0   # a conversation with less speech is skipped
    max_conversation_sec: float = 3600.0
    absorb_ratio: float = 0.05      # clusters under this share of the speech (or under absorb_sec) are absorbed
    absorb_sec: float = 10.0
    gate_ratio: float = 0.10        # labels are drawn only if the 2nd speaker has at least this share ...
    gate_sec: float = 20.0          # ... and this many seconds
    min_overlap: float = 0.6        # a segment needs this overlap with its best speaker, else "?"

    @property
    def model_id(self) -> str:
        return f"sherpa-pyannote3-wespeaker-r34-t{self.threshold:g}"

    @classmethod
    def from_env(cls, env=None) -> "DiarizeConfig":
        env = os.environ if env is None else env
        d = cls()

        def get(name: str, default, cast):
            raw = env.get(f"VOICE_MEMORY_DIARIZE_{name}")
            return default if raw in (None, "") else cast(raw)

        mode = env.get("VOICE_MEMORY_DIARIZATION", "off").strip().lower() or "off"
        if mode not in DIARIZATION_MODES:
            log.warning("VOICE_MEMORY_DIARIZATION=%r is not one of %s; diarization stays off", mode, DIARIZATION_MODES)
            mode = "off"
        path = lambda v: Path(v).expanduser()  # noqa: E731
        return cls(
            mode=mode,
            python=get("PYTHON", d.python, path),
            segmentation_model=get("SEGMENTATION_MODEL", d.segmentation_model, path),
            embedding_model=get("EMBEDDING_MODEL", d.embedding_model, path),
            threshold=get("THRESHOLD", d.threshold, float),
            num_threads=get("THREADS", d.num_threads, int),
            max_speakers=get("MAX_SPEAKERS", d.max_speakers, int),
            min_total_speech_sec=get("MIN_SPEECH_SEC", d.min_total_speech_sec, float),
            max_conversation_sec=get("MAX_CONVERSATION_SEC", d.max_conversation_sec, float),
            absorb_ratio=get("ABSORB_RATIO", d.absorb_ratio, float),
            absorb_sec=get("ABSORB_SEC", d.absorb_sec, float),
            gate_ratio=get("GATE_RATIO", d.gate_ratio, float),
            gate_sec=get("GATE_SEC", d.gate_sec, float),
            min_overlap=get("MIN_OVERLAP", d.min_overlap, float),
        )
