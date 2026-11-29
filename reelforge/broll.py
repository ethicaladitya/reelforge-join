"""Stock B-roll from Pexels (free to use, no attribution required), cut to fit a moment.

Needs PEXELS_API_KEY (free at pexels.com/api). Without it, reels simply have no cutaways.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import ReelForgeConfig
from .ffmpeg_utils import INTERMEDIATE_ARGS, run_ffmpeg, scale_pad_filter
from .look import build_look_filter

log = logging.getLogger("reelforge")

SEARCH_URL = "https://api.pexels.com/videos/search"


@dataclass
class Cutaway:
    start: float   # seconds into the reel
    end: float
    query: str
    path: Path     # prepared clip: exactly end - start long, output size, graded, no audio


def available() -> bool:
    return bool(os.environ.get("PEXELS_API_KEY"))


def search(query: str, min_seconds: float, orientation: str = "portrait") -> list[dict[str, Any]]:
    """Pexels videos for *query* at least *min_seconds* long, best match first."""
    key = os.environ.get("PEXELS_API_KEY", "")
    r = httpx.get(SEARCH_URL, headers={"Authorization": key}, timeout=30,
                  params={"query": query, "orientation": orientation, "size": "medium",
                          "per_page": 10})
    r.raise_for_status()
    return [v for v in r.json().get("videos", []) if v.get("duration", 0) >= min_seconds]


def best_file(video: dict[str, Any], height: int = 1920) -> str | None:
    """The MP4 rendition closest to *height* without going far above it (keeps downloads small)."""
    files = [f for f in video.get("video_files", [])
             if f.get("file_type") == "video/mp4" and f.get("link") and f.get("height")]
    if not files:
        return None
    big_enough = [f for f in files if f["height"] >= height * 0.7]
    pool = big_enough or files
    return min(pool, key=lambda f: abs(f["height"] - height))["link"]


def _download(url: str, dest: Path) -> Path:
    with httpx.stream("GET", url, timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
    return dest


def fetch_cutaways(picks: list[Any], cfg: ReelForgeConfig, tmp: Path,
                   verbose: bool = False) -> list[Cutaway]:
    """Search, download and prepare one clip per pick (objects with start/end/query).

    A pick that finds nothing usable is skipped; the reel just stays on the speaker there.
    """
    o = cfg.output
    out: list[Cutaway] = []
    used: set[int] = set()
    tmp.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(picks):
        dur = p.end - p.start
        try:
            videos = search(p.query, dur + 1.0)
            if not videos:
                videos = search(p.query, dur + 1.0, orientation="landscape")
        except httpx.HTTPError as exc:
            log.warning("B-roll search failed for %r: %s", p.query, exc)
            continue
        video = next((v for v in videos if v.get("id") not in used), None)
        url = best_file(video, o.height) if video else None
        if not video or not url:
            log.info("No B-roll found for %r", p.query)
            continue
        used.add(video["id"])
        try:
            raw = _download(url, tmp / f"broll_raw_{i}.mp4")
        except httpx.HTTPError as exc:
            log.warning("B-roll download failed for %r: %s", p.query, exc)
            continue
        prepared = prepare(raw, dur, cfg, tmp / f"broll_{i}.mkv", verbose)
        out.append(Cutaway(start=p.start, end=p.end, query=p.query, path=prepared))
        log.info("B-roll %.1f-%.1fs: %s (Pexels %s)", p.start, p.end, p.query, video["id"])
    return out


def prepare(src: Path, seconds: float, cfg: ReelForgeConfig, dest: Path,
            verbose: bool = False) -> Path:
    """Cut *seconds* from *src* (skipping stock fade-ins), fill the frame and grade it to match."""
    o = cfg.output
    vf = ",".join(f for f in (scale_pad_filter(o.width, o.height, "crop"),
                              build_look_filter(cfg.look), f"fps={o.fps}") if f)
    run_ffmpeg(["-ss", "0.5", "-t", f"{seconds:.3f}", "-i", str(src), "-vf", vf, "-an",
                *INTERMEDIATE_ARGS, str(dest)], description="Prepare B-roll", verbose=verbose)
    return dest
