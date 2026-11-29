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
    apply_brief,
    beat_grid,
    caption_text,
    cut_frames,
    frame_scores,
    onset_envelope,
    pick_shots,
    run_trip,
    track_beats,
)
from reelforge.trip_ai import MusicBrief, ShotNote, TripBrief


def _clicks_at(times: np.ndarray, seconds: float) -> np.ndarray:
    y = np.zeros(int(seconds * _SR), np.float32)
    burst = np.random.default_rng(0).uniform(-1, 1, 200).astype(np.float32)
    for t in times:
        i = int(t * _SR)
        y[i:i + 200] += burst
    return y


def _click_track(bpm: float, first: float, seconds: float) -> np.ndarray:
    return _clicks_at(np.arange(first, seconds - 0.1, 60 / bpm), seconds)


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


def test_track_beats_follows_a_tempo_change() -> None:
    # 100 BPM speeding up to 130 BPM over 20 s
    t, clicks = 0.3, []
    while t < 19.8:
        clicks.append(t)
        t += 60 / (100 + 30 * t / 20)
    clicks_arr = np.array(clicks)
    env, times = onset_envelope(_clicks_at(clicks_arr, 20))
    period, _ = beat_grid(env, times)
    beats = track_beats(env, times, period)
    inside = beats[(beats > 0.5) & (beats < 19.5)]
    assert np.abs(inside[:, None] - clicks_arr[None, :]).min(axis=1).max() < 0.03
    assert abs(len(inside) - ((clicks_arr > 0.5) & (clicks_arr < 19.5)).sum()) <= 1


def test_cut_frames_land_on_beats() -> None:
    frames = cut_frames(length=10, cut=1.6, beats=0.2 + 0.5 * np.arange(30), fps=30)
    bounds = np.cumsum(frames)
    # cut 1.6s at 0.5s beats snaps to 3 beats: cuts at 1.7, 3.2, 4.7 … seconds
    assert list(bounds) == [round((0.2 + 1.5 * j) * 30) for j in range(1, len(frames) + 1)]
    assert bounds[-1] <= 10 * 30


def test_cut_frames_without_music_is_even() -> None:
    assert cut_frames(length=6, cut=2, beats=np.arange(0, 10, 2.0), fps=30) == [60, 60, 60]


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


def test_apply_brief_lets_claude_decide() -> None:
    shots = [_shot("a", 1, score=9, thumb_value=0), _shot("b", 2, score=3, thumb_value=50),
             _shot("c", 3, score=8, thumb_value=100)]
    brief = TripBrief(
        shots=[ShotNote(id=1, score=2, label=""), ShotNote(id=2, score=9, label="Vagator Beach")],
        title="Goa", post_caption="Sea.", hashtags=["goa", "#beach"],
        music=MusicBrief(prompt="sunny surf rock", bpm=112, instagram_songs=["A - B"]))
    apply_brief(shots, brief)
    assert [s.source.name for s in pick_shots(shots, 3)] == ["b", "a", "c"]
    assert shots[1].label == "Vagator Beach" and shots[2].label == ""  # c went unrated
    assert "#goa #beach" in caption_text(brief)


@pytest.mark.ffmpeg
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
    cfg.trip.lengths = [4, 2.5]
    cfg.trip.cut = 1.0
    cfg.trip.ai = False
    cfg.trip.title = "Test {trip}"
    out = tmp_path / "reel.mp4"

    result = run_trip(cfg, dump, out, music)

    assert [r.path.name for r in result.reels] == ["reel_2.5s.mp4", "reel_4s.mp4"]
    reel = result.reels[1]
    out = reel.path
    info = probe(out)
    assert (info.video.width, info.video.height) == (1080, 1920)
    assert info.audio is not None
    # 2 beats per shot from 0.1s: cuts at 1.1, 2.1, 3.1 → three shots, 3.1s
    assert reel.shot_count == 3
    assert reel.duration == pytest.approx(3.1, abs=0.04)
    assert info.duration == pytest.approx(reel.duration, abs=0.1)
    assert probe(reel.silent_path).audio is None
    assert result.reels[0].duration == pytest.approx(2.1, abs=0.04)


def test_lyria_saves_the_audio_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    from reelforge import music_gen

    sent = {}

    class Resp:
        def raise_for_status(self) -> None: ...

        def json(self) -> dict:
            return {"candidates": [{"content": {"parts": [
                {"text": "[0:00] Intro"},
                {"inlineData": {"mimeType": "audio/mpeg", "data": base64.b64encode(b"ID3").decode()}},
            ]}}]}

    def fake_post(url: str, **kw: object) -> Resp:
        sent["url"], sent["body"] = url, kw["json"]
        return Resp()

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(music_gen.httpx, "post", fake_post)
    out = music_gen.generate_music("lyria", "surf rock", 112, 30, tmp_path)
    assert out.read_bytes() == b"ID3" and out.suffix == ".mp3"
    assert "lyria-3-clip-preview" in sent["url"]
    assert "112 BPM" in str(sent["body"]) and "no vocals" in str(sent["body"])


def test_subject_x_finds_the_subject(tmp_path: Path) -> None:
    pytest.importorskip("Vision")
    from reelforge.framing import subject_x

    img = Image.new("RGB", (1600, 900), (20, 20, 20))
    img.paste((255, 200, 40), (1150, 300, 1450, 600))  # one bright object on the right
    img.save(tmp_path / "wide.jpg")
    x = subject_x(tmp_path / "wide.jpg")
    assert x is not None and x > 0.6


@pytest.mark.ffmpeg
def test_subject_x_stays_inside_a_clip_shorter_than_its_slot(tmp_path: Path) -> None:
    from reelforge.trip import _subject_x

    clip = tmp_path / "short.mov"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=1.2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)])
    shot = Shot(source=clip, path=clip, kind="video", taken=0, start=0, end=1.25)
    assert 0 <= _subject_x(shot, start=0, seconds=2.4, tmp=tmp_path, index=0) <= 1


def test_trip_config_rejects_bad_ranges() -> None:
    from pydantic import ValidationError

    from reelforge.config import TripConfig

    for bad in ({"cut": 0}, {"lengths": [0]}, {"lengths": []}, {"music_gen": "suno"}):
        with pytest.raises(ValidationError):
            TripConfig.model_validate(bad)


def test_contact_sheets_hold_twelve_numbered_shots(tmp_path: Path) -> None:
    from reelforge.trip_ai import contact_sheets

    Image.new("RGB", (400, 300), (90, 120, 200)).save(tmp_path / "p.jpg")
    shots = [Shot(source=Path(f"{i}.jpg"), path=tmp_path / "p.jpg", kind="photo", taken=i,
                  preview=tmp_path / "p.jpg") for i in range(13)]
    sheets = contact_sheets(shots, tmp_path)
    assert len(sheets) == 2 and Image.open(sheets[0]).size == (1280, 960)


def test_free_music_query_comes_from_the_brief() -> None:
    from reelforge.trip import free_music_query

    assert free_music_query("Upbeat acoustic folk, ukulele and claps, warm") == "upbeat acoustic folk"
    assert free_music_query("") == "upbeat travel"


@pytest.mark.ffmpeg
def test_trip_free_music_is_used_and_credited(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    from reelforge import trip as trip_mod
    from reelforge.free_music import FreeTrack

    dump = tmp_path / "dump"
    dump.mkdir()
    rng = np.random.default_rng(3)
    for i in range(3):
        Image.fromarray(rng.integers(0, 80, (600, 800, 3), dtype=np.uint8) + i * 80).save(
            dump / f"photo{i}.jpg")
    song = tmp_path / "free.wav"
    _write_wav(song, _click_track(120, 0.1, 12))
    asked: dict[str, object] = {}

    def fake_find(mood: str, seconds: float, out_dir: Path) -> FreeTrack:
        asked.update(mood=mood, seconds=seconds)
        return FreeTrack(path=song, title="Sunny", creator="Ann", license="by",
                         attribution='"Sunny" by Ann is licensed under CC BY 4.0.',
                         landing_url="")

    monkeypatch.setattr(trip_mod, "find_track", fake_find)
    cfg = load_config(style="travel")
    cfg.output.preset = "ultrafast"
    cfg.trip.lengths = [3]
    cfg.trip.cut = 1.0
    cfg.trip.ai = False
    cfg.trip.free_music = True

    result = run_trip(cfg, dump, tmp_path / "reel.mp4")

    assert asked == {"mood": "upbeat travel", "seconds": 5}
    assert probe(result.reels[0].path).audio is not None
    assert result.music_credit.startswith('"Sunny" by Ann')
    assert result.caption_path is not None
    assert "licensed under CC BY" in result.caption_path.read_text()
