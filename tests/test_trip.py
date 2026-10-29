"""Tests for trip mode: beat grid, beat-aligned cuts, shot picking, and a real render."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reelforge.config import load_config
from reelforge.ffmpeg_utils import probe, run_ffmpeg
from reelforge.trip import (
    _SR,
    Shot,
    beat_grid,
    cut_frames,
    frame_scores,
    onset_envelope,
    pick_shots,
    run_trip,
)


def _click_track(bpm: float, first: float, seconds: float) -> np.ndarray:
    y = np.zeros(int(seconds * _SR), np.float32)
    burst = np.random.default_rng(0).uniform(-1, 1, 200).astype(np.float32)
    for t in np.arange(first, seconds - 0.1, 60 / bpm):
        i = int(t * _SR)
        y[i:i + 200] += burst
    return y


def _write_wav(path: Path, y: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_SR)
        w.writeframes((np.clip(y, -1, 1) * 32000).astype("<i2").tobytes())


def test_beat_grid_finds_tempo_and_first_beat() -> None:
    period, phase = beat_grid(*onset_envelope(_click_track(120, 0.23, 20)))
    assert period == pytest.approx(0.5, abs=0.002)
    assert phase % period == pytest.approx(0.23, abs=0.02)


def test_cut_frames_land_on_beats() -> None:
    frames = cut_frames(length=10, cut=1.6, period=0.5, phase=0.2, fps=30)
    bounds = np.cumsum(frames)
    # cut 1.6s at 0.5s beats snaps to 3 beats: cuts at 1.7, 3.2, 4.7 … seconds
    assert list(bounds) == [round((0.2 + 1.5 * j) * 30) for j in range(1, len(frames) + 1)]
    assert bounds[-1] <= 10 * 30


def test_cut_frames_without_music_is_even() -> None:
    assert cut_frames(length=6, cut=2, period=2, phase=0, fps=30) == [60, 60, 60]


def test_sharp_frame_beats_flat_frame() -> None:
    rng = np.random.default_rng(1)
    sharp = rng.integers(60, 190, (128, 128), dtype=np.uint8)
    flat = np.full((128, 128), 120, np.uint8)
    s = frame_scores(np.stack([sharp, flat]), motion=False)
    assert s[0] > s[1]


def _shot(name: str, taken: float, score: float, thumb_value: float) -> Shot:
    return Shot(source=Path(name), path=Path(name), kind="photo", taken=taken, score=score,
                thumb=np.full((16, 16), thumb_value, np.float32))


def test_pick_shots_drops_duplicates_and_opens_on_best() -> None:
    shots = [
        _shot("a", taken=1, score=5, thumb_value=10),
        _shot("a_dup", taken=2, score=4, thumb_value=12),  # near-identical to a
        _shot("b", taken=3, score=9, thumb_value=100),
        _shot("c", taken=4, score=3, thumb_value=200),
    ]
    picked = pick_shots(shots, n=3, hook=True)
    assert [s.source.name for s in picked] == ["b", "a", "c"]
    assert [s.source.name for s in pick_shots(shots, n=3, hook=False)] == ["a", "b", "c"]


@pytest.mark.parametrize("transition", ["none", "flash"])
def test_trip_renders_beat_length_reel(tmp_path: Path, transition: str) -> None:
    dump = tmp_path / "dump"
    (dump / "day1").mkdir(parents=True)
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=4",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dump / "day1" / "clip.mov")])
    rng = np.random.default_rng(2)
    for i in range(2):  # one dark, one bright, so they aren't near-duplicates
        Image.fromarray(rng.integers(0, 120, (600, 800, 3), dtype=np.uint8) + i * 120).save(
            dump / f"photo{i}.jpg")
    music = tmp_path / "song.wav"
    _write_wav(music, _click_track(120, 0.1, 12))

    cfg = load_config(style="travel")
    cfg.output.preset = "ultrafast"
    cfg.transitions.type = transition
    cfg.transitions.duration = 0.2
    cfg.trip.length = 4
    cfg.trip.cut = 1.0
    out = tmp_path / "reel.mp4"

    result = run_trip(cfg, dump, out, music)

    info = probe(out)
    assert (info.video.width, info.video.height) == (1080, 1920)
    assert info.audio is not None
    # 2 beats per shot from 0.1s: cuts at 1.1, 2.1, 3.1 → three shots, 3.1s
    assert result.shot_count == 3
    assert result.duration == pytest.approx(3.1, abs=0.04)
    assert info.duration == pytest.approx(result.duration, abs=0.1)
    assert probe(result.silent_path).audio is None
