"""Script mode (from ai-shorts): a topic or article becomes a voiced, captioned, scored reel.

topic / URL → Claude writes five hooks and a HOOK → PATTERN BREAK → VALUE → CTA script in
short beats, each with a stock-footage idea → a voice reads each beat (Kokoro or ElevenLabs)
→ each beat gets Pexels B-roll (or a moving gradient with its key phrase) → the normal
ReelForge pipeline adds captions, hook title, music, end card and the -14 LUFS master.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import shutil
import socket
import tempfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field

from . import broll, claude
from .config import ReelForgeConfig
from .end_card import _find_system_font, _wrap
from .exceptions import ReelForgeError
from .ffmpeg_utils import INTERMEDIATE_ARGS, probe, run_ffmpeg
from .logger import StepLogger
from .pipeline import PipelineResult, ReelPipeline
from .tts import synthesize

log = logging.getLogger("reelforge")

WORDS_PER_SECOND = 2.6
MAX_SOURCE_CHARS = 12000


class ScriptError(ReelForgeError):
    """The script couldn't be written or voiced."""


class Hook(BaseModel):
    type: str = Field(description="question | stat | contrarian | story | direct")
    text: str = Field(description="The hook line, under 15 words, spoken-word friendly")


class Beat(BaseModel):
    text: str = Field(description="What the voice says: 1-2 short sentences")
    broll: str = Field(description="2-4 word stock-footage search showing what's said: "
                                   "concrete, filmable nouns")
    on_screen: str = Field(description="A key phrase of at most 4 words to show, or empty")


class ScriptPlan(BaseModel):
    hooks: list[Hook] = Field(description="Five hooks, one of each type")
    chosen_hook: int = Field(description="0-based index of the strongest hook")
    title: str = Field(description="On-screen hook title for the first seconds, at most 6 words")
    beats: list[Beat] = Field(description="The script in order; the first beat is the chosen "
                                          "hook, the last is the call to action")
    post_caption: str = Field(description="Post caption, 1-3 short lines, no hashtags")
    hashtags: list[str] = Field(description="5-8 specific hashtags without the # sign")
    music_prompt: str = Field(description="Brief for an instrumental bed: genre, mood, "
                                          "instruments, energy. No artist or song names.")
    bpm: int = Field(description="Music tempo, 80-130")
    music_mood: str = Field(default="chill", description="One word to search free music by: "
                            "chill, upbeat, ambient, electronic, acoustic, cinematic or corporate")

    @property
    def script(self) -> str:
        return " ".join(b.text for b in self.beats)


PROMPT = """You're a short-form video scriptwriter whose reels hold attention to the last second. \
Write a vertical reel of about {seconds:.0f} seconds (about {words} spoken words) for {handle}.

TOPIC: {topic}

SOURCE MATERIAL:
{source}

Structure:
1. HOOK (0-3 s): stop the scroll. A specific, surprising statement beats a greeting or a \
question. Never open with "hey", "hi", "welcome", "today" or "in this video".
2. PATTERN BREAK (3-8 s): shift the angle; open a loop the viewer wants closed.
3. VALUE: the core insight in rapid, concrete steps. Every sentence earns the next.
4. CTA (last beat, one sentence): specific, e.g. "Follow for part two" or "Save this for your \
next launch". No "smash that like button".

Rules: write for the ear, not the page. Sentences of 5-12 words. Plain words, real numbers, no \
filler, no hype words like "game-changer". Stick to what the source supports; never invent \
statistics or claims. Re-hook every 3-5 seconds (a turn, a number, a "here's the catch"), and put \
the single strongest moment about two thirds of the way in, not at the start or the very end.

First write five hooks, one of each type (question, stat, contrarian, story, direct), and pick \
the strongest. Then write the script as beats of 1-2 sentences (about 2-4 seconds each), \
starting with the chosen hook. For each beat give a stock-footage search that shows what's \
being said, and optionally a key phrase of at most 4 words for the screen (only on the beats \
that carry a number or the main point; leave most empty).

Also write an on-screen title (at most 6 words) that sharpens the hook, the post caption, \
5-8 hashtags, and a brief for an instrumental music bed that fits."""


# ---------------------------------------------------------------------------
# Source material
# ---------------------------------------------------------------------------


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> tuple[str, str]:
    """(title, readable text) from an HTML page or fragment."""
    p = _TextExtractor()
    p.feed(html)
    return p.title.strip(), re.sub(r"\n{3,}", "\n\n", "\n".join(p.parts))


def _check_public(url: str) -> None:
    """Refuse anything but http(s) to a public address (the server fetches this for a user).

    The connection is checked again after it opens (see _peer_is_public), so a hostname that
    resolves differently the second time (DNS rebinding) can't slip through.
    """
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ScriptError("Use an http(s) link")
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ScriptError(f"Can't find {u.hostname}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ScriptError("That link points at a private address")


def _peer_is_public(r: httpx.Response) -> bool:
    stream = r.extensions.get("network_stream")
    peer = stream.get_extra_info("server_addr") if stream else None
    if not peer:
        return True  # can't tell (e.g. a test transport); the pre-check already ran
    return ipaddress.ip_address(peer[0]).is_global


def _get(url: str, client: httpx.Client) -> httpx.Response:
    for _ in range(4):  # follow redirects by hand so every hop is checked
        _check_public(url)
        with client.stream("GET", url) as r:
            if not _peer_is_public(r):
                raise ScriptError("That link points at a private address")
            r.read()
        if r.is_redirect and "location" in r.headers:
            url = urljoin(url, r.headers["location"])
            continue
        r.raise_for_status()
        return r
    raise ScriptError("Too many redirects")


def fetch_source(url: str) -> tuple[str, str]:
    """(title, text) of an article: the WordPress REST API when the site has it, else the page."""
    headers = {"User-Agent": "ReelForge/0.1 (+script mode)"}
    with httpx.Client(timeout=20, follow_redirects=False, headers=headers) as client:
        try:
            u = urlparse(url)
            slug = u.path.rstrip("/").rsplit("/", 1)[-1]
            if slug:
                api = f"{u.scheme}://{u.netloc}/wp-json/wp/v2/posts?slug={slug}"
                posts = _get(api, client).json()
                if isinstance(posts, list) and posts:
                    title, _ = html_to_text(posts[0].get("title", {}).get("rendered", ""))
                    _, text = html_to_text(posts[0].get("content", {}).get("rendered", ""))
                    if text:
                        return (title or posts[0]["title"]["rendered"]), text[:MAX_SOURCE_CHARS]
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        try:
            r = _get(url, client)
        except httpx.HTTPError as exc:
            raise ScriptError(f"Couldn't fetch {url}: {exc}") from exc
    title, text = html_to_text(r.text[:2_000_000])
    if not text.strip():
        raise ScriptError("That page has no readable text")
    return title, text[:MAX_SOURCE_CHARS]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_plan(topic: str, url: str = "", seconds: float = 30, handle: str = "") -> ScriptPlan:
    """Claude's hooks, script beats and post copy for a reel of about *seconds*."""
    topic, url = topic.strip(), url.strip()
    if not topic and not url:
        raise ScriptError("Give a topic or a link")
    source = "(none: write from general knowledge, and keep claims safe)"
    if url:
        title, text = fetch_source(url)
        topic = topic or title
        source = f"From {url}:\n{text}"
    if not claude.available():
        raise ScriptError("Script mode needs Claude (ANTHROPIC_API_KEY or the claude CLI)")
    prompt = PROMPT.format(seconds=seconds, words=int(seconds * WORDS_PER_SECOND), topic=topic,
                           source=source, handle=handle or "a creator")
    try:
        plan = claude.ask(prompt, ScriptPlan, effort="high")
    except claude.ClaudeError as exc:
        raise ScriptError(str(exc)) from exc
    plan.beats = [b for b in plan.beats if b.text.strip()]
    if not plan.beats:
        raise ScriptError("Claude wrote an empty script")
    plan.chosen_hook = min(max(plan.chosen_hook, 0), max(len(plan.hooks) - 1, 0))
    plan.hashtags = [h.lstrip("#").strip() for h in plan.hashtags if h.strip()][:10]
    return plan


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass
class ScriptResult:
    reel: PipelineResult
    plan: ScriptPlan
    caption_path: Path
    script_path: Path


def render_plan(plan: ScriptPlan, cfg: ReelForgeConfig, output: Path, *, voice_engine: str = "kokoro",
                voice: str = "", music: Path | None = None, base_dir: Path | None = None,
                verbose: bool = False) -> ScriptResult:
    """Voice each beat, give it visuals, and run the reel pipeline over the beats."""
    cfg = cfg.model_copy(deep=True)
    # Beats are already tight and clean: no pause cutting or voice cleanup, hard cuts on beats,
    # no second Claude pass (the plan already has the copy and the title).
    cfg.silence.trim_enabled = False
    cfg.audio.voice_cleanup = False
    cfg.transitions.type = "none"
    cfg.review.enabled = False
    cfg.zoom.punch_in = 1.0
    cfg.sfx.on_cuts = True  # a soft whoosh on every other beat change
    if plan.music_mood.strip():
        cfg.music.mood = plan.music_mood.strip().split()[0].lower()
    if plan.music_prompt:
        cfg.music.prompt = f"{plan.music_prompt}, instrumental bed under a voiceover"
        cfg.music.bpm = min(max(plan.bpm, 80), 130)

    with tempfile.TemporaryDirectory(prefix="reelforge_script_") as tmpdir:
        tmp = Path(tmpdir)
        beats_dir = tmp / "beats"
        beats_dir.mkdir()
        with StepLogger("Record voice", log):
            voices = []
            for i, beat in enumerate(plan.beats):
                voices.append(synthesize(beat.text, tmp / "voice" / f"beat_{i:02d}.wav",
                                         voice_engine, voice))
        with StepLogger("Find visuals", log):
            for i, (beat, wav) in enumerate(zip(plan.beats, voices, strict=True)):
                seconds = probe(wav).duration + 0.12  # a breath between beats
                visual = _beat_visual(beat, i, seconds, cfg, tmp, verbose)
                run_ffmpeg(["-i", str(visual), "-i", str(wav), "-map", "0:v", "-map", "1:a",
                            "-af", "apad", "-t", f"{seconds:.3f}", *INTERMEDIATE_ARGS,
                            str(beats_dir / f"{i + 1:03d}_beat.mkv")],
                           description=f"Beat {i + 1}", verbose=verbose)
        reel = ReelPipeline(cfg, clips_dir=beats_dir, output_path=output, music_path=music,
                            base_dir=base_dir, verbose=verbose, hook_title=plan.title).run()

    caption_path = output.with_name(f"{output.stem}_caption.txt")
    caption = f"{plan.post_caption}\n\n{' '.join('#' + h.lstrip('#') for h in plan.hashtags)}\n"
    if reel.music_credit:  # CC BY needs the credit where the reel is posted
        caption += f"\n{reel.music_credit}\n"
    caption_path.write_text(caption, encoding="utf-8")
    script_path = output.with_name(f"{output.stem}_script.json")
    script_path.write_text(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))
    return ScriptResult(reel=reel, plan=plan, caption_path=caption_path, script_path=script_path)


def _beat_visual(beat: Beat, i: int, seconds: float, cfg: ReelForgeConfig, tmp: Path,
                 verbose: bool) -> Path:
    """Pexels footage for the beat, or a slow gradient with its key phrase when there's none."""
    if broll.available() and beat.broll.strip():
        pick = type("Pick", (), {"start": 0.0, "end": seconds, "query": beat.broll})()
        got = broll.fetch_cutaways([pick], cfg, tmp / f"broll_{i:02d}", verbose)
        if got:
            return got[0].path
    return _gradient(beat.on_screen, i, seconds, cfg, tmp, verbose)


_PALETTES = [("0x1b1f3b", "0x5b2a86"), ("0x0f2027", "0x2c5364"), ("0x3a1c71", "0xd76d77"),
             ("0x134e5e", "0x71b280"), ("0x232526", "0x414345")]


def _gradient(phrase: str, i: int, seconds: float, cfg: ReelForgeConfig, tmp: Path,
              verbose: bool) -> Path:
    o = cfg.output
    c0, c1 = _PALETTES[i % len(_PALETTES)]
    vf = [f"fps={o.fps}", "format=yuv420p"]
    font = _find_system_font()
    if phrase.strip() and font:
        # Wrap to two balanced lines and size the type so the longest line fits with margins.
        lines = _wrap(" ".join(phrase.split()[:6]).upper(), 14)[:2]
        longest = max(len(line) for line in lines)
        size = int(min(o.width * 0.085, o.width * 0.82 / (longest * 0.62)))
        safe_font = font.replace("\\", "/").replace(":", "\\:")
        for j, line in enumerate(lines):
            tf = tmp / f"phrase_{i:02d}_{j}.txt"
            tf.write_text(line, encoding="utf-8")
            y = f"h*0.34+{j * int(size * 1.15)}"
            vf.append(f"drawtext=fontfile='{safe_font}':textfile='{tf}':expansion=none:"
                      f"fontsize={size}:fontcolor=white:x=(w-text_w)/2:y={y}:"
                      f"shadowcolor=black@0.5:shadowy=4:alpha='min(t/0.25,1)'")
    out = tmp / f"visual_{i:02d}.mkv"
    run_ffmpeg(["-f", "lavfi", "-i",
                f"gradients=s={o.width}x{o.height}:c0={c0}:c1={c1}:speed=0.008:"
                f"d={seconds:.3f}:r={o.fps}",
                "-vf", ",".join(vf), "-an", *INTERMEDIATE_ARGS, str(out)],
               description="Beat background", verbose=verbose)
    return out


def cleanup_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
