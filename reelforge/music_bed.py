"""Choose the music bed for a talking-head reel: your song, a library track, or a generated one."""

from __future__ import annotations

import logging
import os
import random
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from .config import MusicConfig
from .music_gen import _ACESTEP_DIR, MusicGenError, generate_music

log = logging.getLogger("reelforge")

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def library_tracks(directory: Path) -> list[Path]:
    """Audio files in the music library folder (empty if it doesn't exist)."""
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir()
                  if p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("."))


def can_generate(engine: str) -> bool:
    """Whether *engine* is set up here, so a render doesn't stall on one that can't run."""
    if engine == "lyria":
        return bool(os.environ.get("GEMINI_API_KEY"))
    if engine == "acestep":
        return (_ACESTEP_DIR / ".venv" / "bin" / "python").exists()
    return False


class MusicBed:
    """Resolves the bed as soon as the reel's length is known; generation runs in the background
    while the clips are cut and graded, so it rarely adds to the render time."""

    def __init__(self, cfg: MusicConfig, base_dir: Path, song: Path | None) -> None:
        self.cfg = cfg
        self.base_dir = base_dir
        self.song = song
        self._future: Future[Path] | None = None
        self._pool: ThreadPoolExecutor | None = None
        self.source = "none"

    def start(self, seconds: float, out_dir: Path) -> None:
        if self.song:
            if self.song.exists():
                self.source = f"your song ({self.song.name})"
                return
            log.warning("Music file not found: %s", self.song)
            self.song = None
        if not self.cfg.enabled:
            return
        tracks = library_tracks(self._resolve(self.cfg.library))
        if tracks:
            self.song = random.choice(tracks)
            self.source = f"library ({self.song.name})"
            return
        engine = self.cfg.generate
        if engine == "none" or not can_generate(engine):
            log.info("No music: no song uploaded, %s is empty and %s isn't set up",
                     self.cfg.library, engine)
            return
        self.source = f"generated ({engine})"
        log.info("Generating a %d BPM music bed with %s in the background", self.cfg.bpm, engine)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future = self._pool.submit(
            generate_music, engine, self.cfg.prompt, self.cfg.bpm, seconds + 2, out_dir)

    def result(self) -> Path | None:
        """The bed to mix, or None (waits for generation if it's still running)."""
        if self._future is None:
            return self.song
        try:
            return self._future.result()
        except MusicGenError as exc:
            log.warning("No music: %s", exc)
        except Exception as exc:  # a network or decode failure shouldn't sink the render
            log.warning("No music: generation failed: %s", exc)
        finally:
            assert self._pool is not None
            self._pool.shutdown(wait=False)
        self.source = "none"
        return None

    def _resolve(self, path: str) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else self.base_dir / p
