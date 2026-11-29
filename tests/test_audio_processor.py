"""Tests for audio processing helpers."""

from __future__ import annotations

from reelforge.audio_processor import audio_fade_filter, build_mix_graph, master_filter
from reelforge.config import AudioConfig, MusicConfig


def test_audio_fade_filter_contains_afade() -> None:
    f = audio_fade_filter(10.0, fade_ms=80)
    assert "afade=t=in" in f
    assert "afade=t=out" in f


def test_audio_fade_filter_very_short_clip() -> None:
    # Should not produce negative st value
    f = audio_fade_filter(0.05, fade_ms=80)
    assert "afade=t=in" in f


def test_mix_ducks_music_under_the_voice_without_halving_it() -> None:
    f = build_mix_graph(20.0, MusicConfig(), with_music=True)
    assert "sidechaincompress" in f
    assert "normalize=0" in f  # amix's default would drop the voice by 6 dB
    assert f.endswith("[mix]")
    assert "between(" not in f  # no transcript-driven volume switching


def test_mix_without_music_passes_the_voice_through() -> None:
    f = build_mix_graph(20.0, MusicConfig(), with_music=False)
    assert "[1:a]" not in f
    assert f.endswith("[mix]")


def test_master_measures_then_applies_linear_gain() -> None:
    cfg = AudioConfig()
    assert "print_format=json" in master_filter(cfg)
    stats = {"input_i": -19.2, "input_tp": -4.1, "input_lra": 6.0, "input_thresh": -29.5,
             "target_offset": 0.3}
    second = master_filter(cfg, stats)
    assert "measured_I=-19.20" in second
    assert "linear=true" in second
    assert "I=-14.0" in second


def test_master_leaves_a_silent_reel_alone() -> None:
    stats = {"input_i": float("-inf"), "input_tp": float("-inf"), "input_lra": 0.0,
             "input_thresh": -70.0, "target_offset": 0.0}
    assert master_filter(AudioConfig(), stats) == "[mix]anull[aout]"
