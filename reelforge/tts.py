"""Text to speech for Script mode: Kokoro-82M locally (free, CPU) or ElevenLabs (ELEVENLABS_API_KEY).

Kokoro's model files (~115 MB) download on first use into ~/.cache/reelforge/kokoro (or
KOKORO_MODEL_DIR), from the kokoro-onnx release that ai-shorts used.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import wave
from pathlib import Path

import httpx
import numpy as np

from .exceptions import ReelForgeError
from .ffmpeg_utils import run_ffmpeg

log = logging.getLogger("reelforge")

KOKORO_FILES = {
    "kokoro-v1.0.int8.onnx":
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
        "kokoro-v1.0.int8.onnx",
    "voices-v1.0.bin":
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
        "voices-v1.0.bin",
}
# Voice id → label. a = American, b = British; f/m is the voice's register.
KOKORO_VOICES = {
    "af_heart": "Heart (US, warm)",
    "af_bella": "Bella (US, bright)",
    "am_michael": "Michael (US, steady)",
    "am_fenrir": "Fenrir (US, deep)",
    "bf_emma": "Emma (UK, clear)",
    "bm_george": "George (UK, calm)",
}
ELEVEN_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice}"
ELEVEN_DEFAULT_VOICE = "21m00Tcm4TlvDq8ikWAM"  # a premade ElevenLabs voice

_kokoro = None
_kokoro_lock = threading.Lock()


class TTSError(ReelForgeError):
    """The voice engine isn't set up or failed."""


def engines() -> list[str]:
    """Engines that can run here. Kokoro always can (it downloads its model on first use)."""
    return ["kokoro"] + (["elevenlabs"] if os.environ.get("ELEVENLABS_API_KEY") else [])


def synthesize(text: str, out: Path, engine: str = "kokoro", voice: str = "",
               speed: float = 1.08) -> Path:
    """Speak *text* into a 48 kHz mono WAV at *out*, with leading/trailing silence trimmed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_name(out.stem + "_raw" + (".mp3" if engine == "elevenlabs" else ".wav"))
    if engine == "elevenlabs":
        _eleven(text, raw, voice)
    elif engine == "kokoro":
        _kokoro_say(text, raw, voice or "af_heart", speed)
    else:
        raise TTSError(f"Unknown voice engine {engine!r}")
    trim = ("silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,"
            "areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.08,"
            "areverse")
    run_ffmpeg(["-i", str(raw), "-af", trim, "-ar", "48000", "-ac", "1", str(out)],
               description="Tidy voice")
    raw.unlink(missing_ok=True)
    return out


def _model_dir() -> Path:
    return Path(os.environ.get("KOKORO_MODEL_DIR", "~/.cache/reelforge/kokoro")).expanduser()


def _ensure_kokoro():  # type: ignore[no-untyped-def]
    global _kokoro
    with _kokoro_lock:
        if _kokoro is not None:
            return _kokoro
        d = _model_dir()
        d.mkdir(parents=True, exist_ok=True)
        for name, url in KOKORO_FILES.items():
            path = d / name
            if path.exists():
                continue
            log.info("Downloading Kokoro voice model %s (first run only)", name)
            part = path.with_suffix(path.suffix + ".part")
            try:
                with httpx.stream("GET", url, timeout=600, follow_redirects=True) as r:
                    r.raise_for_status()
                    with part.open("wb") as f:
                        for chunk in r.iter_bytes(1 << 16):
                            f.write(chunk)
            except httpx.HTTPError as exc:
                part.unlink(missing_ok=True)
                raise TTSError(f"Couldn't download the Kokoro model: {exc}") from exc
            part.rename(path)
        from kokoro_onnx import Kokoro

        _kokoro = Kokoro(str(d / "kokoro-v1.0.int8.onnx"), str(d / "voices-v1.0.bin"))
        return _kokoro


def _kokoro_say(text: str, out: Path, voice: str, speed: float) -> None:
    kokoro = _ensure_kokoro()
    if voice not in KOKORO_VOICES and voice not in kokoro.get_voices():
        raise TTSError(f"Unknown Kokoro voice {voice!r}")
    lang = "en-gb" if voice.startswith("b") else "en-us"
    samples, rate = kokoro.create(text, voice=voice, speed=speed, lang=lang)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def _eleven(text: str, out: Path, voice: str) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise TTSError("ElevenLabs needs ELEVENLABS_API_KEY in .env")
    vid = voice or os.environ.get("ELEVENLABS_VOICE_ID") or ELEVEN_DEFAULT_VOICE
    if not re.fullmatch(r"[A-Za-z0-9]{8,40}", vid):  # it goes into the URL path
        raise TTSError(f"Not an ElevenLabs voice id: {vid!r}")
    try:
        r = httpx.post(ELEVEN_URL.format(voice=vid), timeout=120,
                       params={"output_format": "mp3_44100_128"},
                       headers={"xi-api-key": key},
                       json={"text": text, "model_id": "eleven_multilingual_v2"})
        r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise TTSError(f"ElevenLabs returned {exc.response.status_code}: "
                       f"{exc.response.text[:200]}") from exc
    except httpx.HTTPError as exc:
        raise TTSError(f"ElevenLabs request failed: {exc}") from exc
    out.write_bytes(r.content)
