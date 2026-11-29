"""Talking-head pipeline: jump cuts, export settings, the captions/end-card/music switches
(config, API and a real render), and the -14 LUFS master."""

from __future__ import annotations

import base64
import json
import wave
from pathlib import Path
from typing import Any

import itsdangerous
import numpy as np
import pytest
from fastapi.testclient import TestClient

from reelforge import pipeline as pipeline_mod
from reelforge import server
from reelforge.config import OutputConfig, SilenceConfig, load_config
from reelforge.end_card import _wrap
from reelforge.ffmpeg_utils import export_video_args, measure_loudness, probe, run_ffmpeg
from reelforge.pipeline import ReelPipeline
from reelforge.silence import SilenceInterval, keep_segments

# --------------------------------------------------------------------------- jump cuts


def test_keep_segments_trims_edges_and_cuts_long_pauses() -> None:
    cfg = SilenceConfig(cut_pauses=True, pad_ms=80, max_pause_ms=450, pause_pad_ms=120)
    silences = [SilenceInterval(0.0, 0.5), SilenceInterval(3.0, 4.0),  # long pause: cut
                SilenceInterval(6.0, 6.35),                            # short: kept
                SilenceInterval(9.2, 10.0)]
    assert keep_segments(silences, cfg, 10.0) == [(0.42, 3.12), (3.88, 9.28)]


def test_keep_segments_without_pause_cutting_only_trims_edges() -> None:
    cfg = SilenceConfig(cut_pauses=False)
    silences = [SilenceInterval(0.0, 0.5), SilenceInterval(3.0, 4.0)]
    assert keep_segments(silences, cfg, 10.0) == [(0.42, 10.0)]


def test_keep_segments_keeps_an_all_silent_clip() -> None:
    cfg = SilenceConfig(cut_pauses=True)
    assert keep_segments([SilenceInterval(0.0, 5.0)], cfg, 5.0) == [(0.0, 5.0)]


def test_keep_segments_off_keeps_everything() -> None:
    cfg = SilenceConfig(trim_enabled=False)
    assert keep_segments([SilenceInterval(0.0, 1.0)], cfg, 5.0) == [(0.0, 5.0)]


# --------------------------------------------------------------------------- settings


def test_default_look_is_the_polished_one() -> None:
    cfg = load_config()
    assert cfg.transitions.type == "none"
    assert cfg.zoom.punch_in > 1.0
    assert cfg.silence.cut_pauses
    assert cfg.look.grade == "clean"
    assert cfg.audio.voice_cleanup
    assert cfg.music.enabled
    assert cfg.audio.loudness_target == -14.0


def test_export_args_suit_instagram() -> None:
    args = export_video_args(OutputConfig())
    joined = " ".join(args)
    for want in ("-profile:v high", "-pix_fmt yuv420p", "-colorspace bt709", "-maxrate 12M",
                 "-g 60", "-fps_mode cfr"):
        assert want in joined


def test_end_card_wrap_balances_lines() -> None:
    assert _wrap("Follow for practical WordPress tips.", 26) == [
        "Follow for practical", "WordPress tips."]
    assert _wrap("Follow for more.", 26) == ["Follow for more."]


# --------------------------------------------------------------------------- API


def _client(uid: str) -> TestClient:
    session = base64.b64encode(json.dumps({"user": {"sub": uid, "name": uid}}).encode())
    cookie = itsdangerous.TimestampSigner(server._get_session_secret()).sign(session).decode()
    return TestClient(server.app, cookies={"session": cookie})


def test_render_payload_shortcuts_win_over_config() -> None:
    p = server.RenderPayload(clips=["a.mp4"], captions=False, end_card=False, auto_music=False,
                             config={"captions": {"enabled": True, "model": "tiny"},
                                     "brand": {"handle": "@me"}})
    o = p.overrides()
    assert o["captions"] == {"enabled": False, "model": "tiny"}
    assert o["brand"] == {"handle": "@me", "end_card": {"enabled": False}}
    assert o["music"] == {"enabled": False}
    assert p.config["captions"]["enabled"] is True  # the payload itself is untouched
    assert server.RenderPayload(clips=["a.mp4"]).overrides() == {}


def test_render_api_passes_the_switches_to_the_pipeline(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "USERS_DIR", tmp_path)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(server, "_run_pipeline_thread",
                        lambda jid, clips, out, overrides, music, base: seen.update(overrides))
    c = _client("alice")
    c.post("/api/upload/clip", data={"session_id": "s1"}, files={"file": ("01.mp4", b"x")})
    r = c.post("/api/render", json={"session_id": "s1", "clips": ["01.mp4"],
                                    "captions": False, "end_card": False})
    assert r.status_code == 200
    assert seen["captions"]["enabled"] is False
    assert seen["brand"]["end_card"]["enabled"] is False


def test_server_progress_covers_every_pipeline_step() -> None:
    import inspect
    src = inspect.getsource(pipeline_mod.ReelPipeline.run)
    for label, _ in server._STAGES:
        assert f'"{label}"' in src


# --------------------------------------------------------------------------- real render


def _tone(seconds: float, freq: float) -> np.ndarray:
    t = np.arange(int(seconds * 48000)) / 48000
    return 0.3 * np.sin(2 * np.pi * freq * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))


def _write_wav(path: Path, y: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes((np.clip(y, -1, 1) * 32000).astype("<i2").tobytes())


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two landscape 'talking' clips, each with a 1 s pause in the middle to jump-cut."""
    d = tmp_path_factory.mktemp("clips")
    for i, freq in enumerate((220, 330)):
        speech = np.concatenate([_tone(1.2, freq), np.zeros(48000), _tone(1.2, freq)])
        wav = d / f"speech{i}.wav"
        _write_wav(wav, speech)
        run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=3.4", "-i", str(wav),
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                    str(d / f"{i + 1:02d}_clip.mp4")])
        wav.unlink()
    return d


def _render(clips: Path, out: Path, monkeypatch: pytest.MonkeyPatch,
            **overrides: Any) -> tuple[list[str], Path]:
    steps: list[str] = []
    with_music = overrides.pop("with_music", False)

    class Recorder:
        def __init__(self, label: str, _log: Any) -> None:
            steps.append(label)

        def __enter__(self) -> Recorder:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    monkeypatch.setattr(pipeline_mod, "StepLogger", Recorder)
    cfg = load_config()
    cfg.watermark.enabled = False
    cfg.review.enabled = False  # no Claude calls from tests; review has its own tests
    cfg.music.generate = "none"
    cfg.music.library = str(out.parent / "no-library")
    for key, value in overrides.items():
        obj = cfg
        *path, leaf = key.split("__")
        for part in path:
            obj = getattr(obj, part)
        setattr(obj, leaf, value)
    music = None
    if with_music:
        music = out.parent / "bed.wav"
        _write_wav(music, _tone(4.0, 110) * 0.5)
    ReelPipeline(cfg, clips_dir=clips, output_path=out, music_path=music,
                 base_dir=out.parent).run()
    return steps, out


@pytest.mark.ffmpeg
def test_render_with_captions_and_end_card_off(
        clips: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps, out = _render(clips, tmp_path / "reel.mp4", monkeypatch,
                         captions__enabled=False, brand__end_card__enabled=False)
    assert "Transcribe audio" not in steps
    assert "Write captions" not in steps
    assert "Render end card" not in steps
    assert "Composite & export" in steps

    info = probe(out)
    v, a = info.video, info.audio
    assert v and (v.width, v.height, v.codec_name) == (1080, 1920, "h264")
    assert a and (a.codec_name, a.sample_rate, a.channels) == ("aac", 48000, 2)
    # Two 3.4 s clips each lose most of a 1 s pause: well under 6.8 s, more than 4.8 s.
    assert 4.8 < info.duration < 6.3
    head = out.read_bytes()[:4096]
    assert b"moov" in head  # faststart: playable before it's fully downloaded

    stats = measure_loudness(["-i", str(out), "-af", "loudnorm=print_format=json"])
    assert stats["input_i"] == pytest.approx(-14.0, abs=1.0)
    assert stats["input_tp"] <= -0.5


@pytest.mark.ffmpeg
def test_end_card_on_adds_its_length(
        clips: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps, out = _render(clips, tmp_path / "reel.mp4", monkeypatch,
                         captions__enabled=False, brand__end_card__duration=2.0,
                         with_music=True)
    assert "Render end card" in steps
    assert 6.8 < probe(out).duration < 8.3
