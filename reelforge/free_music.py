"""Free music from Openverse: CC0 and CC BY instrumentals (mostly Jamendo), no API key.

CC BY needs credit, so every track comes with a ready-made attribution line that ReelForge
writes next to the reel and adds to the post caption.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("reelforge")

SEARCH_URL = "https://api.openverse.org/v1/audio/"
HEADERS = {"User-Agent": "ReelForge/0.1 (reel editor; free music search)"}


@dataclass
class FreeTrack:
    path: Path
    title: str
    creator: str
    license: str          # "cc0" or "by"
    attribution: str      # Openverse's ready-made credit line
    landing_url: str

    @property
    def credit(self) -> str:
        if self.license == "cc0":
            return f'Music: "{self.title}" by {self.creator} (CC0)'
        return self.attribution or f'Music: "{self.title}" by {self.creator} (CC BY)'


def search(query: str, min_seconds: float) -> list[dict[str, Any]]:
    """Openverse music results for *query*, CC0/CC BY only, at least *min_seconds* long."""
    r = httpx.get(SEARCH_URL, headers=HEADERS, timeout=20,
                  params={"q": query, "license": "cc0,by", "category": "music",
                          "page_size": 20, "mature": "false"})
    r.raise_for_status()
    return [x for x in r.json().get("results", [])
            if x.get("url") and (x.get("duration") or 0) >= min_seconds * 1000]


def find_track(mood: str, seconds: float, out_dir: Path) -> FreeTrack | None:
    """Search a few queries from specific to broad, download one track, or None."""
    queries = [f"{mood} instrumental", mood, "instrumental"] if mood else ["instrumental"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for q in dict.fromkeys(q.strip() for q in queries if q.strip()):
        try:
            results = search(q, max(seconds, 20))
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("Openverse search failed: %s", exc)
            return None
        if not results:
            continue
        pick = random.choice(results[:10])
        dest = out_dir / f"openverse_{pick.get('id', 'track')}.mp3"
        try:
            with httpx.stream("GET", pick["url"], headers=HEADERS, timeout=120,
                              follow_redirects=True) as r:
                r.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in r.iter_bytes(1 << 16):
                        f.write(chunk)
        except httpx.HTTPError as exc:
            log.warning("Couldn't download %s: %s", pick.get("title"), exc)
            continue
        track = FreeTrack(path=dest, title=pick.get("title") or "Untitled",
                          creator=pick.get("creator") or "unknown",
                          license=pick.get("license", "by"),
                          attribution=pick.get("attribution") or "",
                          landing_url=pick.get("foreign_landing_url") or "")
        log.info("Music: %s (Openverse, %s)", track.credit, q)
        return track
    log.info("Openverse found no track for %r", mood)
    return None
