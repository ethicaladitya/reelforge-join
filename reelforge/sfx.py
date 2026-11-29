"""Sound-effect accents, synthesized in code: nothing to download or license.

Used sparingly, the way good editors do: a soft pop when the hook title lands, an airy whoosh
into a cutaway, and (Script mode) a whoosh on every other beat. Each sound is placed so its
loudest point lands on the moment it marks.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 48000


@dataclass
class Accent:
    at: float   # seconds into the reel where the sound should peak
    kind: str   # "pop" | "whoosh"


def _whoosh(seconds: float = 0.55, seed: int = 0) -> tuple[np.ndarray, float]:
    """Filtered noise that swells and falls with a rising then falling brightness."""
    n = int(seconds * SR)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    t = np.linspace(0, 1, n)
    peak = 0.62
    env = np.where(t < peak, (t / peak) ** 2, ((1 - t) / (1 - peak)) ** 1.5)
    # A one-pole low-pass whose cutoff follows the envelope: dull → bright → dull.
    alpha = 0.04 + 0.5 * env
    out = np.empty(n)
    acc = 0.0
    for i in range(n):
        acc += alpha[i] * (noise[i] - acc)
        out[i] = acc
    out *= env
    return out / (np.abs(out).max() + 1e-9), peak * seconds


def _pop(seconds: float = 0.12) -> tuple[np.ndarray, float]:
    """A short, soft tonal blip with a quick pitch drop."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    freq = 900 * np.exp(-t * 18) + 380
    phase = 2 * np.pi * np.cumsum(freq) / SR
    env = np.minimum(t / 0.004, 1) * np.exp(-t * 38)
    out = np.sin(phase) * env
    return out / (np.abs(out).max() + 1e-9), 0.004


def render_track(accents: list[Accent], seconds: float, out: Path, level: float = 0.5) -> Path | None:
    """A mono WAV of *seconds* with each accent placed so its peak sits on ``accent.at``."""
    if not accents:
        return None
    track = np.zeros(int(seconds * SR) + SR)
    for i, a in enumerate(accents):
        sound, peak_at = _whoosh(seed=i) if a.kind == "whoosh" else _pop()
        gain = (0.22 if a.kind == "whoosh" else 0.3) * level
        start = int((a.at - peak_at) * SR)
        if start < 0:
            sound, start = sound[-start:], 0
        end = min(start + len(sound), len(track))
        track[start:end] += sound[: end - start] * gain
    track = track[: int(seconds * SR)]
    pcm = (np.clip(track, -1, 1) * 32767).astype("<i2")
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return out


def plan_accents(*, title: bool, cutaway_starts: list[float], cut_times: list[float],
                 on_cuts: bool) -> list[Accent]:
    """Where the accents go: restraint first, roughly a third of the moments get a sound."""
    accents = [Accent(at=0.12, kind="pop")] if title else []
    taken = [a.at for a in accents]

    def free(t: float) -> bool:
        return all(abs(t - x) > 1.0 for x in taken)

    for t in cutaway_starts:
        if free(t):
            accents.append(Accent(at=t, kind="whoosh"))
            taken.append(t)
    if on_cuts:
        for i, t in enumerate(cut_times):
            if i % 2 == 1 and free(t):
                accents.append(Accent(at=t, kind="whoosh"))
                taken.append(t)
    return sorted(accents, key=lambda a: a.at)
