"""Generate a trip reel's soundtrack: Google Lyria (Gemini API) or local ACE-Step 1.5."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import subprocess
from pathlib import Path

import httpx

from .config import MUSIC_ENGINES
from .exceptions import ReelForgeError

log = logging.getLogger("reelforge")

DEFAULT_PROMPT = ("upbeat cinematic travel instrumental, warm acoustic guitar, light percussion, "
                  "hand claps, bright and hopeful")
DEFAULT_BPM = 110

_LYRIA_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_ACESTEP_DIR = Path(os.environ.get("ACESTEP_DIR", "~/dev/.system/vendor/ACE-Step-1.5")).expanduser()
_RUNNER = Path(__file__).with_name("acestep_runner.py")


class MusicGenError(ReelForgeError):
    """The music generator is not set up or failed."""


def available_engines() -> list[str]:
    """Generators that are set up on this machine, so the UI only offers ones that can run."""
    engines = []
    if (_ACESTEP_DIR / ".venv" / "bin" / "python").exists():
        engines.append("acestep")
    if os.environ.get("GEMINI_API_KEY"):
        engines.append("lyria")
    return engines


def generate_music(engine: str, prompt: str, bpm: int, seconds: float, out_dir: Path) -> Path:
    """An instrumental of at least *seconds* in the mood of *prompt*, at about *bpm*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if engine == "lyria":
        return _lyria(prompt, bpm, seconds, out_dir)
    if engine == "acestep":
        return _acestep(prompt, bpm, seconds, out_dir)
    raise MusicGenError(f"Unknown music engine {engine!r}; choose from {', '.join(MUSIC_ENGINES[1:])}")


def _lyria(prompt: str, bpm: int, seconds: float, out_dir: Path) -> Path:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise MusicGenError("Lyria needs GEMINI_API_KEY in .env (create one in Google AI Studio)")
    # The clip model always returns 30 s; the full-song model runs a couple of minutes.
    model = "lyria-3-clip-preview" if seconds <= 30 else "lyria-3.5"
    text = f"{prompt}. {bpm} BPM, a clear steady beat from the very first second. " \
           "Instrumental only, no vocals."
    if model != "lyria-3-clip-preview":
        text += f" About {math.ceil(seconds)} seconds long."
    log.info("Generating music with %s", model)
    try:
        r = httpx.post(_LYRIA_URL.format(model=model), headers={"x-goog-api-key": key},
                       json={"contents": [{"parts": [{"text": text}]}]}, timeout=300)
        r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise MusicGenError(f"Lyria returned {exc.response.status_code}: "
                            f"{exc.response.text[:300]}") from exc
    except httpx.HTTPError as exc:
        raise MusicGenError(f"Lyria request failed: {exc}") from exc
    try:
        candidates = r.json().get("candidates", [])
    except ValueError as exc:
        raise MusicGenError(f"Lyria sent a response that isn't JSON: {r.text[:200]}") from exc
    for cand in candidates:
        for part in cand.get("content", {}).get("parts", []):
            if data := part.get("inlineData", {}).get("data"):
                ext = ".wav" if "wav" in part["inlineData"].get("mimeType", "") else ".mp3"
                out = out_dir / f"lyria{ext}"
                out.write_bytes(base64.b64decode(data))
                return out
    raise MusicGenError("Lyria returned no audio (the prompt may have been blocked)")


def _acestep(prompt: str, bpm: int, seconds: float, out_dir: Path) -> Path:
    python = _ACESTEP_DIR / ".venv" / "bin" / "python"
    if not python.exists():
        raise MusicGenError(
            f"ACE-Step not found at {_ACESTEP_DIR}. Install it: git clone "
            "https://github.com/ace-step/ACE-Step-1.5 there and run `uv sync`, "
            "or set ACESTEP_DIR")
    args = {"caption": prompt[:500], "bpm": bpm, "duration": max(10, math.ceil(seconds)),
            "out_dir": str(out_dir)}
    log.info("Generating music with ACE-Step (first run downloads the models)")
    try:
        # The first run also downloads ~10 GB of models. Hugging Face's Xet transfer stalled
        # mid-download here twice; plain HTTPS resumes and finishes.
        r = subprocess.run([str(python), str(_RUNNER), json.dumps(args)], cwd=_ACESTEP_DIR,
                           capture_output=True, text=True, timeout=45 * 60,
                           env={**os.environ, "HF_HUB_DISABLE_XET": "1"})
    except subprocess.TimeoutExpired as exc:
        raise MusicGenError("ACE-Step took over 45 minutes; giving up") from exc
    lines = r.stdout.strip().splitlines()
    if r.returncode != 0 or not lines or not Path(lines[-1]).exists():
        how = (f"killed by signal {-r.returncode}" if r.returncode < 0
               else f"exit {r.returncode}")
        if r.returncode == -9:
            how += ", usually macOS running out of memory or swap space"
        log_path = _ACESTEP_DIR / "reelforge-last-run.log"  # out_dir is a temp dir
        try:
            log_path.write_text(r.stderr + r.stdout)
            where = f"; full log in {log_path}"
        except OSError:  # e.g. the disk is full
            where = ""
        raise MusicGenError(f"ACE-Step failed ({how}){where}: "
                            f"{(r.stderr or r.stdout).strip()[-300:]}")
    return Path(lines[-1])
