"""Claude as the trip reel's editor: rates shots, names places, writes the captions and a music brief.

Sees the candidate shots as numbered contact sheets. Uses the Anthropic API when credentials
are set (ANTHROPIC_API_KEY), otherwise the logged-in Claude Code CLI (`claude -p`).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from .exceptions import ReelForgeError

if TYPE_CHECKING:
    from .trip import Shot

log = logging.getLogger("reelforge")

MODEL = "claude-opus-5-5"
TILE, COLS, ROWS = 320, 4, 3  # contact sheet: 12 shots of 320 px per image


class DirectorError(ReelForgeError):
    """Claude could not be reached or returned nothing usable."""


class ShotNote(BaseModel):
    id: int
    score: int = Field(description="1-10: how much this shot earns a place in the reel")
    label: str = Field(description="On-screen label, at most 4 words, or empty")


class MusicBrief(BaseModel):
    prompt: str = Field(description="Brief for a music generator: genre, mood, instruments, "
                                    "energy. No artist or song names.")
    bpm: int = Field(description="Tempo, 80-140")
    instagram_songs: list[str] = Field(description="3 songs to search for in Instagram's music "
                                                   "library, as 'Artist - Title'")


class TripBrief(BaseModel):
    shots: list[ShotNote]
    title: str = Field(description="2-5 words shown over the opening shot")
    post_caption: str = Field(description="Instagram post caption, no hashtags")
    hashtags: list[str]
    music: MusicBrief


PROMPT = """You're editing a vertical Instagram reel from a trip. The images are contact \
sheets of candidate shots, each tile numbered in its top-left corner. Video shots show their \
best frame.

Shots (id: kind, when, GPS if known):
{shots}

Score every shot 1-10 for whether it earns a place: strong light, real expressions, a sense \
of place, movement and variety score high; blur, clutter, screenshots, documents, dull transit \
shots and near-repeats of a better shot score low.

Give a short on-screen label to at most one shot in four, only where it adds something: a \
place name you can tell from the GPS or an unmistakable landmark, or a moment ("first swim"). \
Never guess a place. Leave every other label empty.

Title: 2-5 words for the opening shot, specific to this trip. Post caption: 1-3 short lines \
in the traveller's own plain voice, at most one emoji, no clichés like "wanderlust" or \
"making memories". Hashtags: 5-8 specific ones, without the # sign.

Music: brief an instrumental that fits this trip's mood, and suggest 3 real songs that would \
suit it in Instagram's music library."""


def _describe(shots: list[Shot]) -> str:
    lines = []
    for i, s in enumerate(shots, 1):
        when = datetime.fromtimestamp(s.taken).strftime("%Y-%m-%d %H:%M")
        lines.append(f"{i}: {s.kind}, {when}" + (f", GPS {s.gps}" if s.gps else ""))
    return "\n".join(lines)


def contact_sheets(shots: list[Shot], out_dir: Path) -> list[Path]:
    """Numbered contact sheets (COLS x ROWS tiles) of each shot's thumbnail."""
    font = ImageFont.load_default(size=42)
    sheets = []
    per = COLS * ROWS
    for start in range(0, len(shots), per):
        sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for j, shot in enumerate(shots[start:start + per]):
            x, y = (j % COLS) * TILE, (j // COLS) * TILE
            assert shot.preview, "run_trip sets a preview on every candidate"
            with Image.open(shot.preview) as im:
                tile = im.convert("RGB")
            tile.thumbnail((TILE - 8, TILE - 8))
            sheet.paste(tile, (x + (TILE - tile.width) // 2, y + (TILE - tile.height) // 2))
            draw.rectangle((x + 4, y + 4, x + 74, y + 54), fill=(0, 0, 0))
            draw.text((x + 10, y + 6), str(start + j + 1), fill=(255, 212, 0), font=font)
        path = out_dir / f"sheet_{start // per + 1}.jpg"
        sheet.save(path, quality=85)
        sheets.append(path)
    return sheets


def direct(shots: list[Shot], tmp: Path) -> TripBrief:
    """Ask Claude to rate *shots* (in this order, ids from 1) and write the reel's words."""
    sheets = contact_sheets(shots, tmp)
    prompt = PROMPT.format(shots=_describe(shots))
    has_api = any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
    brief = _ask_api(prompt, sheets) if has_api else _ask_cli(prompt, sheets, tmp)
    if not brief.shots:
        raise DirectorError("Claude rated no shots")
    return brief


def _ask_api(prompt: str, sheets: list[Path]) -> TripBrief:
    import base64

    import anthropic

    content: list[Any] = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": base64.standard_b64encode(p.read_bytes()).decode()}}
        for p in sheets
    ]
    content.append({"type": "text", "text": prompt})
    try:
        resp = anthropic.Anthropic().beta.messages.parse(
            model=MODEL, max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "medium"},
            messages=[{"role": "user", "content": content}],
            output_format=TripBrief,
        )
    except anthropic.APIConnectionError as exc:
        raise DirectorError(f"Couldn't reach the Anthropic API: {exc}") from exc
    except anthropic.APIStatusError as exc:
        raise DirectorError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise DirectorError(f"Claude returned no brief (stop reason {resp.stop_reason})")
    return resp.parsed_output


def _ask_cli(prompt: str, sheets: list[Path], tmp: Path) -> TripBrief:
    claude = shutil.which("claude")
    if not claude:
        raise DirectorError("No ANTHROPIC_API_KEY and no `claude` CLI; skipping Claude")
    files = "\n".join(str(p) for p in sheets)
    r = subprocess.run(
        [claude, "-p", f"Read these contact sheet images first:\n{files}\n\n{prompt}",
         "--output-format", "json", "--json-schema", json.dumps(TripBrief.model_json_schema()),
         "--tools", "Read", "--allowedTools", "Read", "--add-dir", str(tmp), "--model", MODEL],
        capture_output=True, text=True, cwd=tmp, timeout=900,
    )
    try:
        out = json.loads(r.stdout)
        return TripBrief.model_validate(out["structured_output"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise DirectorError(f"claude -p gave no brief: {(r.stderr or r.stdout)[-300:]}") from exc
