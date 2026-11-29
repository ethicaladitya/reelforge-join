"""Claude as the talking-head reel's editor: checks the hook and pacing, writes the post copy,
suggests an on-screen hook line, and picks moments to cut away to B-roll.

The hook rules come from ai-shorts' retention checker: generic openers ("hey guys", "in this
video"), questions and very short first lines tend to lose viewers in the first second. Those
checks run locally too, so a reel gets a hook report even without Claude.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from . import claude
from .transcriber import Transcript

log = logging.getLogger("reelforge")

GENERIC_OPENERS = (
    "hey", "hi ", "hi,", "hello", "welcome", "today i", "today we", "in this video",
    "so today", "alright so", "okay so today", "i want to", "i'm going to", "let me tell",
    "what's up", "whats up",
)
WPS_SLOW, WPS_FAST = 2.0, 3.6  # words per second; social talking heads sit around 2.5-3.2


class BrollPick(BaseModel):
    start: float = Field(description="Seconds into the finished reel where the cutaway starts")
    end: float = Field(description="Seconds into the finished reel where it ends")
    query: str = Field(description="2-4 word stock-footage search: concrete, filmable nouns "
                                   "(e.g. 'server room lights', 'typing on laptop')")


class ReelReview(BaseModel):
    hook_score: int = Field(description="1-10: how well the first 3 seconds stop the scroll")
    hook_feedback: str = Field(description="One or two plain sentences on the opening")
    stronger_opener: str = Field(description="A better first line the speaker could record, "
                                             "at most 15 words, or empty if the opener is strong")
    best_opening_clip: int = Field(description="1-based clip number that would open strongest")
    hook_title: str = Field(description="On-screen text for the first seconds, at most 6 words, "
                                        "that sharpens the hook without repeating it word for word")
    pacing_notes: list[str] = Field(description="At most 3 short, specific editing notes")
    post_caption: str = Field(description="Instagram/TikTok caption, 1-3 short lines, no hashtags")
    hashtags: list[str] = Field(description="5-8 specific hashtags without the # sign")
    broll: list[BrollPick] = Field(description="Cutaway moments, or an empty list")


@dataclass
class HookCheck:
    """The local, rule-based part of the review."""
    first_line: str
    issues: list[str] = field(default_factory=list)
    words_per_second: float = 0.0
    first_word_at: float = 0.0


@dataclass
class ReviewResult:
    check: HookCheck
    review: ReelReview | None = None
    error: str = ""

    def to_dict(self) -> dict:
        return {"check": asdict(self.check), "error": self.error,
                "review": self.review.model_dump() if self.review else None}


PROMPT = """You're the editor on a vertical talking-head reel for Instagram Reels, TikTok and \
YouTube Shorts. Below is the finished edit's transcript with timestamps (seconds into the \
reel), split by the clips it was cut from. The reel is {duration:.1f} s long.

{transcript}

Automatic checks already found:
{issues}

1. Score the hook (first ~3 s) from 1 to 10. Judge it the way a viewer scrolling past would. \
A specific, surprising statement beats a greeting, an intro or a question.
2. If it could be stronger, write a better first line the speaker could record, in their voice.
3. Say which clip would make the strongest opener (1 if the current one is best).
4. Write an on-screen hook title of at most 6 words for the first seconds. It should sharpen \
the hook, not repeat it word for word. No emoji, no clickbait.
5. Give at most 3 specific pacing notes (e.g. a long setup to trim, a point to cut).
6. Write the post caption (1-3 short lines, plain voice, at most one emoji) and 5-8 specific \
hashtags.
7. {broll_task}"""

BROLL_TASK = """Pick {n} moments to cut away to stock B-roll while the voice keeps going. Each \
lasts 1.5-3 s, starts and ends on word boundaries from the timestamps, sits between \
{start:.1f} s and {end:.1f} s, and illustrates something concrete being said. Never overlap \
two picks. The search query names filmable things, not ideas."""


def hook_check(transcript: Transcript, duration: float) -> HookCheck:
    """Rule-based hook and pacing check (ai-shorts' retention rules, adapted for real speech)."""
    words = transcript.all_words
    if not words:
        return HookCheck(first_line="", issues=["No speech found, so there's no spoken hook"])
    first = " ".join(w.text for w in words[:20])
    m = re.search(r"^(.+?[.!?])(\s|$)", first)
    first_line = (m.group(1) if m else " ".join(w.text for w in words[:12])).strip()
    lower = first_line.lower()
    issues = []
    for opener in GENERIC_OPENERS:
        if lower.startswith(opener):
            issues.append(f"Opens with a generic “{opener.strip(' ,')}”: lead with the point instead")
            break
    if lower.endswith("?"):
        issues.append("Opens with a question: a bold statement usually holds viewers better")
    if len(first_line.split()) < 5:
        issues.append("The first line is very short; it may not give viewers a reason to stay")
    first_at = words[0].start
    if first_at > 0.6:
        issues.append(f"Speech starts {first_at:.1f} s in: the first frame should already be talking")
    spoken = max(words[-1].end - first_at, 0.1)
    wps = len(words) / spoken
    if wps < WPS_SLOW:
        issues.append(f"Pace is slow ({wps:.1f} words/s); tighter cuts would help")
    elif wps > WPS_FAST:
        issues.append(f"Pace is very fast ({wps:.1f} words/s); captions may be hard to follow")
    if duration > 90:
        issues.append(f"{duration:.0f} s is long for a reel; 20-60 s performs best")
    return HookCheck(first_line=first_line, issues=issues, words_per_second=round(wps, 2),
                     first_word_at=round(first_at, 2))


def review_reel(clips: list[Transcript], duration: float, broll: int = 0) -> ReviewResult:
    """Local checks plus, when Claude is reachable, the full review."""
    merged = Transcript(segments=[s for t in clips for s in t.segments])
    check = hook_check(merged, duration)
    result = ReviewResult(check=check)
    if not claude.available():
        result.error = "Claude isn't set up here (no ANTHROPIC_API_KEY or claude CLI)"
        return result
    lines = []
    for i, t in enumerate(clips, 1):
        lines.append(f"Clip {i}:")
        lines += [f"  [{s.start:.2f}-{s.end:.2f}] {s.text}" for s in t.segments]
    if broll > 0 and duration > 8:
        broll_task = BROLL_TASK.format(n=f"up to {broll}", start=2.5, end=max(duration - 2.5, 3.0))
    else:
        broll_task = "Return an empty B-roll list."
    prompt = PROMPT.format(duration=duration, transcript="\n".join(lines),
                           issues="\n".join(f"- {i}" for i in check.issues) or "- none",
                           broll_task=broll_task)
    try:
        review = claude.ask(prompt, ReelReview)
    except claude.ClaudeError as exc:
        result.error = str(exc)
        log.warning("Claude review skipped: %s", exc)
        return result
    review.broll = clean_broll(review.broll if broll > 0 else [], duration, broll)
    review.hook_title = " ".join(review.hook_title.split()[:8])
    review.hashtags = [h.lstrip("#").strip() for h in review.hashtags if h.strip()][:10]
    result.review = review
    log.info("Hook %d/10: %s", review.hook_score, review.hook_feedback)
    return result


def clean_broll(picks: list[BrollPick], duration: float, limit: int) -> list[BrollPick]:
    """Clamp picks to 1-3.5 s, keep them off the first and last 2 s, drop overlaps."""
    out: list[BrollPick] = []
    for p in sorted(picks, key=lambda p: p.start):
        start = max(p.start, 2.0)
        end = min(p.end, duration - 2.0, start + 3.5)
        if end - start < 1.0 or not p.query.strip():
            continue
        if out and start < out[-1].end + 0.8:
            continue
        out.append(BrollPick(start=round(start, 2), end=round(end, 2), query=p.query.strip()))
        if len(out) >= limit:
            break
    return out


def write_outputs(result: ReviewResult, video: Path) -> tuple[Path, Path | None]:
    """Save the review JSON next to *video*, and a ready-to-paste caption file."""
    review_path = video.with_name(f"{video.stem}_review.json")
    review_path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    caption_path = None
    if result.review:
        r = result.review
        caption_path = video.with_name(f"{video.stem}_caption.txt")
        caption_path.write_text(
            f"{r.post_caption}\n\n{' '.join('#' + h.lstrip('#') for h in r.hashtags)}\n", encoding="utf-8")
    return review_path, caption_path
