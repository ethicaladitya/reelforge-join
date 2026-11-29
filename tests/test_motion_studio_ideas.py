"""Ideas borrowed from Motion Studio's craft rules: free credited music, sparing sound accents,
sentence-aware captions with the spoken word highlighted, and 4:5 / 1:1 exports."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import pytest

from reelforge import free_music
from reelforge.audio_processor import build_mix_graph
from reelforge.captions import build_caption_blocks, generate_ass
from reelforge.config import MusicConfig, load_config
from reelforge.music_bed import MusicBed
from reelforge.pipeline import ClipMeta, ReelPipeline
from reelforge.sfx import Accent, plan_accents, render_track
from reelforge.transcriber import Segment, Transcript, Word


def _words(text: str, wps: float = 2.5, gap_after: dict[int, float] | None = None) -> Transcript:
    words, t = [], 0.0
    for i, w in enumerate(text.split()):
        words.append(Word(w, t, t + 0.8 / wps))
        t += 1 / wps + (gap_after or {}).get(i, 0.0)
    return Transcript([Segment(text, 0, t, words)])


# --------------------------------------------------------------------------- captions


def test_caption_pages_close_at_sentence_ends_and_long_pauses() -> None:
    cfg = load_config().captions
    t = _words("Backups fail quietly. Test yours today before it matters", gap_after={4: 1.0})
    pages = [b.text for b in build_caption_blocks(t, cfg)]
    assert pages == ["Backups fail quietly.", "Test yours", "today before it matters"]


def test_fast_talkers_get_shorter_pages() -> None:
    cfg = load_config().captions
    pages = build_caption_blocks(_words("one two three four five six seven eight", wps=4.0), cfg)
    assert max(len(p.words) for p in pages) == 3


def test_spoken_word_keeps_the_highlight_until_the_next_word(tmp_path: Path) -> None:
    cfg = load_config().captions
    cfg.highlight.keywords = []
    blocks = build_caption_blocks(_words("Test your backups"), cfg)
    out = tmp_path / "c.ass"
    generate_ass(blocks, cfg, out, 1080, 1920)
    events = [line for line in out.read_text().splitlines() if line.startswith("Dialogue")]
    assert len(events) == 3                                   # one per word
    assert events[0].count("\\fscx86") == 1                    # only the first one springs in
    assert "\\fscx86" not in events[1]
    assert "{\\c&H0000D4FF}your{\\c&H00FFFFFF}" in events[1]   # second word active
    # word 1 ends exactly when word 2 starts: no gap, no flicker
    assert events[0].split(",")[2] == events[1].split(",")[1]


# --------------------------------------------------------------------------- sound accents


def test_accents_are_sparing_and_spaced() -> None:
    accents = plan_accents(title=True, cutaway_starts=[0.6, 8.0],
                           cut_times=[3.0, 6.0, 9.0, 12.0, 15.0], on_cuts=True)
    times = [(a.kind, a.at) for a in accents]
    assert ("pop", 0.12) in times
    assert ("whoosh", 0.6) not in times      # too close to the title pop
    assert ("whoosh", 8.0) in times
    assert ("whoosh", 6.0) in times and ("whoosh", 3.0) not in times  # every other cut
    assert ("whoosh", 9.0) not in times      # within a second of the cutaway at 8 s


def test_accent_track_peaks_on_the_moment(tmp_path: Path) -> None:
    import numpy as np
    path = render_track([Accent(at=1.0, kind="whoosh")], 2.0, tmp_path / "s.wav", level=1.0)
    assert path
    with wave.open(str(path)) as w:
        y = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
        rate = w.getframerate()
    assert len(y) == 2 * rate
    assert abs(np.argmax(np.abs(y)) / rate - 1.0) < 0.12
    assert render_track([], 2.0, tmp_path / "none.wav") is None


def test_mix_adds_accents_after_the_ducking() -> None:
    g = build_mix_graph(20.0, MusicConfig(), True, sfx_input="2:a")
    assert "amix=inputs=3" in g
    assert g.index("sidechaincompress") < g.index("[2:a]")   # accents never key the ducking
    assert "amix=inputs=2" in build_mix_graph(20.0, MusicConfig(), False, sfx_input="1:a")


# --------------------------------------------------------------------------- free music


def test_free_track_credit_lines() -> None:
    by = free_music.FreeTrack(Path("a.mp3"), "Lofy", "macouno", "by",
                              '"Lofy" by macouno is licensed under CC BY 3.0.', "")
    assert by.credit.startswith('"Lofy" by macouno')
    cc0 = free_music.FreeTrack(Path("b.mp3"), "Calm", "anon", "cc0", "", "")
    assert cc0.credit == 'Music: "Calm" by anon (CC0)'


def test_music_bed_falls_back_to_openverse_and_keeps_the_credit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    track = free_music.FreeTrack(tmp_path / "t.mp3", "Calm", "anon", "cc0", "", "")
    seen: dict[str, Any] = {}

    def fake_find(mood: str, seconds: float, out_dir: Path) -> free_music.FreeTrack:
        seen.update(mood=mood, seconds=seconds)
        return track

    monkeypatch.setattr("reelforge.music_bed.find_track", fake_find)
    bed = MusicBed(MusicConfig(library=str(tmp_path / "empty"), mood="upbeat"), tmp_path, None)
    bed.start(30.0, tmp_path / "music")
    assert bed.result() == track.path
    assert seen == {"mood": "upbeat", "seconds": 30.0}
    assert bed.credit == 'Music: "Calm" by anon (CC0)'


def test_openverse_search_filters_short_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    class Resp:
        def raise_for_status(self) -> None: ...
        def json(self) -> dict[str, Any]:
            return {"results": [{"url": "u1", "duration": 15000}, {"url": "u2", "duration": 90000},
                                {"url": None, "duration": 90000}]}

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(free_music.httpx, "get",
                        lambda url, **kw: calls.append(kw["params"]) or Resp())
    assert [r["url"] for r in free_music.search("chill", 30)] == ["u2"]
    assert calls[0]["license"] == "cc0,by" and calls[0]["category"] == "music"


# --------------------------------------------------------------------------- extra formats


def test_extra_formats_get_their_own_crop_and_captions(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr("reelforge.pipeline.run_ffmpeg", lambda args, **kw: calls.append(args))
    cfg = load_config()
    cfg.watermark.enabled = False
    cfg.output.extra_formats = ["4:5", "1:1"]
    p = ReelPipeline(cfg, base_dir=tmp_path)
    assert p._formats() == {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080)}
    clips = [ClipMeta(tmp_path / "c.mkv", 5.0, [(0.0, 5.0)])]
    texts = {f: [tmp_path / f"cap_{f.replace(':', 'x')}.ass"] for f in p._formats()}
    videos, _ = p._composite(clips, texts, tmp_path)
    args = calls[0]
    graph = args[args.index("-filter_complex") + 1]
    assert "split=3" in graph
    assert "crop=1080:1350:" in graph and "crop=1080:1080:" in graph
    assert "cap_4x5.ass" in graph and "cap_1x1.ass" in graph
    assert set(videos) == {"9:16", "4:5", "1:1"}
    assert all(str(v) in args for v in videos.values())


def test_extra_formats_are_validated() -> None:
    from reelforge.config import OutputConfig
    with pytest.raises(ValueError):
        OutputConfig(extra_formats=["16:9"])
    assert OutputConfig(extra_formats=["1:1", "1:1"]).extra_formats == ["1:1"]


def test_render_api_takes_sfx_and_formats() -> None:
    from reelforge import server
    o = server.RenderPayload(clips=["a"], sfx=False, formats=["4:5"]).overrides()
    assert o["sfx"] == {"enabled": False}
    assert o["output"] == {"extra_formats": ["4:5"]}
