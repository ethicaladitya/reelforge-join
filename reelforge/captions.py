"""Caption rendering: generate ASS subtitle file from Transcript."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .config import CaptionConfig
from .transcriber import Transcript, Word

log = logging.getLogger("reelforge")


# ---------------------------------------------------------------------------
# ASS helpers
# ---------------------------------------------------------------------------


def _hex_to_ass(color: str, opacity: float = 1.0) -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR format (AA: 00 = opaque, FF = invisible)."""
    color = color.lstrip("#")
    r, g, b = color[0:2], color[2:4], color[4:6]
    alpha = round((1.0 - opacity) * 255)
    return f"&H{alpha:02X}{b}{g}{r}"


# Instagram's UI covers the top ~7% and bottom ~20% of a reel, and the like/comment rail sits
# at the right edge; side margins of 110 px keep captions out of it.
SAFE_TOP, SAFE_BOTTOM = 0.10, 0.80

_ANIMATIONS = {
    "none": "",
    # A short overshoot (86% → 104% → 100%) reads as a spring without bouncing around.
    "pop": r"{\fscx86\fscy86\t(0,90,\fscx104\fscy104)\t(90,170,\fscx100\fscy100)}",
    "fade": r"{\fad(120,0)}",
}


def _seconds_to_ass_time(secs: float) -> str:
    """Convert seconds to ASS timestamp H:MM:SS.cc"""
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = secs % 60
    return f"{h}:{m:02d}:{s:05.2f}"


@dataclass
class CaptionBlock:
    """A group of words displayed together on screen."""
    words: list[Word]
    start: float
    end: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def build_caption_blocks(transcript: Transcript, cfg: CaptionConfig) -> list[CaptionBlock]:
    """Group words into caption pages.

    A page holds at most ``words_per_block`` words (one fewer for fast talkers, over ~3 words
    a second), always closes at the end of a sentence, and breaks early across a long pause,
    so a page never straddles two thoughts.
    """
    words = transcript.all_words
    if not words:
        return []
    spoken = max(words[-1].end - words[0].start, 0.1)
    n = cfg.words_per_block
    if len(words) / spoken > 3.0:
        n = max(2, n - 1)

    blocks: list[CaptionBlock] = []
    page: list[Word] = []
    for i, w in enumerate(words):
        page.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        sentence_end = w.text.rstrip().endswith((".", "!", "?"))
        long_gap = nxt is not None and nxt.start - w.end > 0.6
        if len(page) >= n or sentence_end or long_gap or nxt is None:
            blocks.append(CaptionBlock(words=page, start=page[0].start, end=page[-1].end))
            page = []
    return blocks


# ---------------------------------------------------------------------------
# ASS file generation
# ---------------------------------------------------------------------------


_ASS_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_family},{font_size},{primary},{secondary},{outline},{back},{bold},0,0,0,100,100,0,0,{border_style},{stroke_w},{shadow},2,110,110,{margin_v},1
Style: Highlight,{font_family},{font_size},{highlight},{secondary},{outline},{back},{bold},0,0,0,100,100,0,0,{border_style},{stroke_w},{shadow},2,110,110,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def generate_ass(
    blocks: list[CaptionBlock],
    cfg: CaptionConfig,
    output_path: Path,
    width: int,
    height: int,
) -> None:
    """Write an ASS subtitle file implementing word-by-word karaoke-style captions."""
    font = cfg.font
    primary = _hex_to_ass(font.color)
    highlight = _hex_to_ass(cfg.highlight.color)
    outline = _hex_to_ass(font.stroke_color)
    back = "&H64000000"  # shadow colour: black at ~60%
    secondary = "&H00000000"
    stroke_w = font.stroke_width
    border_style = 1
    if cfg.box:
        # BorderStyle 3 = opaque box drawn in OutlineColour; Outline = padding.
        border_style = 3
        outline = _hex_to_ass(cfg.box_color, cfg.box_opacity)
        stroke_w = max(stroke_w, 14)

    position = min(max(cfg.position, SAFE_TOP), SAFE_BOTTOM)
    if position != cfg.position:
        log.warning(
            "Caption position %.2f is under Instagram's UI; using %.2f", cfg.position, position
        )
    margin_v = int(height * (1.0 - position))

    header = _ASS_HEADER.format(
        width=width,
        height=height,
        font_family=font.family,
        font_size=font.size,
        primary=primary,
        secondary=secondary,
        outline=outline,
        back=back,
        stroke_w=stroke_w,
        shadow=cfg.shadow,
        bold=-1 if cfg.bold else 0,
        border_style=border_style,
        highlight=highlight,
        margin_v=margin_v,
    )

    keywords = {k.lower() for k in cfg.highlight.keywords}
    lines: list[str] = []

    def word_text(word: Word, active: bool) -> str:
        clean = re.sub(r"[^\w]", "", word.text).lower()
        shown = word.text.upper() if cfg.uppercase else word.text
        is_number = cfg.highlight.numbers and any(c.isdigit() for c in word.text)
        if active or (cfg.highlight.enabled and (clean in keywords or is_number)):
            return f"{{\\c{highlight}}}{shown}{{\\c{primary}}}"
        return shown

    for b, block in enumerate(blocks):
        # How long the page stays up: until the next page starts, at most 0.6 s past its last word.
        next_start = blocks[b + 1].start if b + 1 < len(blocks) else block.end + 0.6
        page_end = max(block.end, min(next_start, block.end + 0.6))
        if not cfg.active_word or len(block.words) == 1:
            spans = [(block.start, page_end, -1)]
        else:
            # One event per spoken word: it keeps the highlight until the next word starts,
            # so nothing flickers in the gaps between words.
            spans = []
            for i, w in enumerate(block.words):
                start = block.start if i == 0 else w.start
                end = block.words[i + 1].start if i + 1 < len(block.words) else page_end
                spans.append((start, max(end, start + 0.04), i))
        for k, (start, end, active) in enumerate(spans):
            text = " ".join(word_text(w, i == active) for i, w in enumerate(block.words))
            if k == 0:  # only the page's first event animates in
                text = _ANIMATIONS[cfg.animation] + text
            lines.append(
                f"Dialogue: 0,{_seconds_to_ass_time(start)},{_seconds_to_ass_time(end)},"
                f"Default,,0,0,0,,{text}"
            )

    output_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    log.debug("Wrote ASS file: %s (%d events)", output_path.name, len(lines))
