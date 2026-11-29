"""Features brought over from ai-shorts: hook check and post copy, Pexels B-roll, Script mode."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import itsdangerous
import pytest
from fastapi.testclient import TestClient

from reelforge import broll, claude, reel_ai, script_mode, server
from reelforge.config import load_config
from reelforge.pipeline import ClipMeta, ReelPipeline
from reelforge.reel_ai import BrollPick, ReelReview, clean_broll, hook_check, review_reel
from reelforge.transcriber import Segment, Transcript, Word


def _transcript(text: str, start: float = 0.1, wps: float = 2.8) -> Transcript:
    words, t = [], start
    for w in text.split():
        words.append(Word(w, t, t + 0.9 / wps))
        t += 1 / wps
    return Transcript([Segment(text, words[0].start, words[-1].end, words)])


# --------------------------------------------------------------------------- hook check


def test_hook_check_flags_generic_openers_and_questions() -> None:
    c = hook_check(_transcript("Hey guys, welcome back to the channel. Today a tip."), 20)
    assert any("generic" in i for i in c.issues)
    c = hook_check(_transcript("Is your WordPress site safe from hackers right now?"), 20)
    assert any("question" in i for i in c.issues)


def test_hook_check_passes_a_strong_statement() -> None:
    c = hook_check(_transcript("One forgotten plugin let hackers into forty thousand sites."), 25)
    assert c.issues == []
    assert c.first_line.startswith("One forgotten plugin")


def test_hook_check_notices_slow_pace_and_late_start() -> None:
    c = hook_check(_transcript("This plugin quietly broke my checkout page last week.",
                               start=1.2, wps=1.5), 20)
    assert any("starts" in i for i in c.issues)
    assert any("slow" in i for i in c.issues)


def test_clean_broll_keeps_cutaways_off_the_edges_and_apart() -> None:
    picks = [BrollPick(start=0.5, end=2.5, query="server room"),     # too early: clamped
             BrollPick(start=5.0, end=12.0, query="typing laptop"),  # too long: capped
             BrollPick(start=6.0, end=7.5, query="overlap"),         # overlaps: dropped
             BrollPick(start=28.5, end=30.0, query="too late"),      # into the last 2 s
             BrollPick(start=15.0, end=17.0, query="")]              # no query
    out = clean_broll(picks, 30.0, 3)
    # the first pick shrinks to 0.5 s once kept off the opening 2 s, so it's dropped too
    assert [(p.start, p.end, p.query) for p in out] == [(5.0, 8.5, "typing laptop")]


def _review(**kw: Any) -> ReelReview:
    base = dict(hook_score=7, hook_feedback="Solid.", stronger_opener="", best_opening_clip=1,
                hook_title="One plugin, 40k sites", pacing_notes=[], post_caption="Update it.",
                hashtags=["#wordpress", "security"], broll=[])
    base.update(kw)
    return ReelReview(**base)


def test_review_without_claude_still_reports_the_hook_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude, "available", lambda: False)
    r = review_reel([_transcript("Hello everyone, today we talk plugins.")], 20)
    assert r.review is None and "Claude" in r.error
    assert r.check.issues


def test_review_asks_for_broll_only_when_wanted(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    def fake_ask(prompt: str, schema: type, images: Any = None, effort: str = "medium") -> Any:
        prompts.append(prompt)
        return _review(broll=[BrollPick(start=4, end=6, query="server room")])

    monkeypatch.setattr(claude, "available", lambda: True)
    monkeypatch.setattr(claude, "ask", fake_ask)
    t = [_transcript("One forgotten plugin let hackers into forty thousand sites.")]
    with_broll = review_reel(t, 20, broll=3)
    assert "B-roll" in prompts[-1] and with_broll.review
    assert with_broll.review.broll[0].query == "server room"
    assert with_broll.review.hashtags == ["wordpress", "security"]
    without = review_reel(t, 20, broll=0)
    assert "empty B-roll list" in prompts[-1]
    assert without.review and without.review.broll == []


def test_review_outputs_are_written_next_to_the_reel(tmp_path: Path) -> None:
    video = tmp_path / "reel_abc.mp4"
    video.write_bytes(b"")
    result = reel_ai.ReviewResult(check=hook_check(_transcript("A b c d e f."), 10), review=_review())
    review_path, caption_path = reel_ai.write_outputs(result, video)
    assert json.loads(review_path.read_text())["review"]["hook_score"] == 7
    assert caption_path
    assert caption_path.read_text() == "Update it.\n\n#wordpress #security\n"


# --------------------------------------------------------------------------- B-roll


def test_best_file_prefers_a_rendition_near_1920_tall() -> None:
    video = {"video_files": [
        {"file_type": "video/mp4", "height": 640, "link": "small"},
        {"file_type": "video/mp4", "height": 1920, "link": "hd"},
        {"file_type": "video/mp4", "height": 3840, "link": "4k"},
    ]}
    assert broll.best_file(video) == "hd"
    assert broll.best_file({"video_files": []}) is None


def test_composite_overlays_cutaways_under_the_text(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr("reelforge.pipeline.run_ffmpeg", lambda args, **kw: calls.append(args))
    cfg = load_config()
    cfg.watermark.enabled = False
    p = ReelPipeline(cfg, base_dir=tmp_path)
    clips = [ClipMeta(tmp_path / f"c{i}.mkv", 5.0, [(0.0, 5.0)]) for i in range(2)]
    cut = broll.Cutaway(start=3.0, end=5.0, query="servers", path=tmp_path / "b.mkv")
    p._composite(clips, {"9:16": [tmp_path / "cap.ass", tmp_path / "title.ass"]}, tmp_path, [cut])
    args = calls[0]
    graph = args[args.index("-filter_complex") + 1]
    assert str(cut.path) in args
    assert "setpts=PTS-STARTPTS+3.000/TB" in graph
    assert "enable='between(t,3.000,5.000)'" in graph
    # captions and the hook title are drawn after (on top of) the cutaway
    assert graph.index("overlay=eof_action=pass") < graph.index("cap.ass") < graph.index("title.ass")


# --------------------------------------------------------------------------- Script mode


def test_html_to_text_skips_navigation_and_scripts() -> None:
    title, text = script_mode.html_to_text(
        "<html><head><title>Backups 101</title><script>x=1</script></head>"
        "<body><nav>Home About</nav><article><p>Keep three copies.</p></article>"
        "<footer>(c)</footer></body></html>")
    assert title == "Backups 101"
    assert text == "Keep three copies."


@pytest.mark.parametrize("url", ["http://127.0.0.1/x", "http://localhost:8000/", "file:///etc/passwd",
                                 "http://10.0.0.5/admin", "http://169.254.169.254/latest/meta-data"])
def test_fetch_refuses_private_addresses(url: str) -> None:
    with pytest.raises(script_mode.ScriptError):
        script_mode._check_public(url)


def _plan() -> script_mode.ScriptPlan:
    return script_mode.ScriptPlan(
        hooks=[script_mode.Hook(type="direct", text="One plugin let hackers in.")], chosen_hook=4,
        title="One plugin", post_caption="Update your plugins.", hashtags=["#wp"],
        music_prompt="calm electronic", bpm=200,
        beats=[script_mode.Beat(text="One plugin let hackers in.", broll="hacker laptop", on_screen=""),
               script_mode.Beat(text="  ", broll="", on_screen=""),
               script_mode.Beat(text="Follow for part two.", broll="phone scroll", on_screen="")])


def test_write_plan_tidies_claudes_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_ask(prompt: str, schema: type, images: Any = None, effort: str = "medium") -> Any:
        seen["prompt"], seen["effort"] = prompt, effort
        return _plan()

    monkeypatch.setattr(claude, "available", lambda: True)
    monkeypatch.setattr(claude, "ask", fake_ask)
    plan = script_mode.write_plan("WordPress plugin security", seconds=30, handle="@me")
    assert "about 78 spoken words" in seen["prompt"] and "@me" in seen["prompt"]
    assert seen["effort"] == "high"
    assert len(plan.beats) == 2            # the blank beat is gone
    assert plan.chosen_hook == 0           # clamped to the hooks that exist
    assert plan.hashtags == ["wp"]


def test_write_plan_needs_a_topic_or_link() -> None:
    with pytest.raises(script_mode.ScriptError):
        script_mode.write_plan("  ", "")


# --------------------------------------------------------------------------- server


def _client(uid: str) -> TestClient:
    session = base64.b64encode(json.dumps({"user": {"sub": uid, "name": uid}}).encode())
    cookie = itsdangerous.TimestampSigner(server._get_session_secret()).sign(session).decode()
    return TestClient(server.app, cookies={"session": cookie})


@pytest.fixture
def users_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(server, "USERS_DIR", tmp_path)
    return tmp_path


def test_script_page_lists_free_voices(users_dir: Path) -> None:
    r = _client("alice").get("/script")
    assert r.status_code == 200
    assert 'value="kokoro:af_heart"' in r.text and "<!--NAV-->" not in r.text


def test_script_plan_endpoint(users_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script_mode, "write_plan", lambda *a, **k: _plan())
    c = _client("alice")
    r = c.post("/api/script/plan", json={"topic": "plugins", "length": 30})
    assert r.status_code == 200 and r.json()["title"] == "One plugin"
    assert c.post("/api/script/plan", json={"topic": "x", "length": 500}).status_code == 400


def test_script_render_validates_and_starts_a_job(users_dir: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    started: dict[str, Any] = {}
    monkeypatch.setattr(server, "_run_script_thread",
                        lambda jid, plan, out, overrides, engine, voice, music:
                        started.update(plan=plan, out=out, overrides=overrides, engine=engine,
                                       voice=voice))
    c = _client("alice")
    plan = _plan().model_dump()
    r = c.post("/api/script/render", json={"plan": plan, "voice": "nope:x"})
    assert r.status_code == 400
    r = c.post("/api/script/render", json={"plan": {"beats": []}, "voice": "kokoro:af_heart"})
    assert r.status_code == 400
    r = c.post("/api/script/render", json={"plan": plan, "voice": "kokoro:am_michael",
                                           "captions": False, "end_card": False})
    assert r.status_code == 200
    assert started["engine"] == "kokoro" and started["voice"] == "am_michael"
    assert started["overrides"]["captions"]["enabled"] is False
    assert started["overrides"]["brand"]["end_card"]["enabled"] is False
    assert started["out"].name.startswith("reel_script-")


def test_render_payload_review_shortcuts() -> None:
    o = server.RenderPayload(clips=["a"], review=True, hook_title=False, broll=False).overrides()
    assert o["review"] == {"enabled": True, "hook_title": False, "broll": False}


# --------------------------------------------------------------------------- review fixes


def test_allowed_emails_limits_who_can_use_the_app(users_dir: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    def client(email: str) -> TestClient:
        session = base64.b64encode(json.dumps(
            {"user": {"sub": email, "name": "x", "email": email}}).encode())
        cookie = itsdangerous.TimestampSigner(server._get_session_secret()).sign(session).decode()
        return TestClient(server.app, cookies={"session": cookie})

    monkeypatch.setenv("ALLOWED_EMAILS", "owner@example.com, Team@Example.com")
    assert client("owner@example.com").get("/api/jobs").status_code == 200
    assert client("team@example.com").get("/api/jobs").status_code == 200
    assert client("stranger@example.com").get("/api/jobs").status_code == 403
    monkeypatch.delenv("ALLOWED_EMAILS")
    assert client("stranger@example.com").get("/api/jobs").status_code == 200


def test_script_plan_is_rate_limited(users_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script_mode, "write_plan", lambda *a, **k: _plan())
    monkeypatch.setattr(server, "_PLAN_LIMIT", 2)
    monkeypatch.setattr(server, "_plan_calls", {})
    c = _client("bob")
    codes = [c.post("/api/script/plan", json={"topic": "x"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_elevenlabs_voice_id_is_validated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from reelforge import tts
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    with pytest.raises(tts.TTSError):
        tts._eleven("hi", tmp_path / "a.mp3", "../../v1/user")


def test_library_folds_extra_formats_into_their_reel(users_dir: Path) -> None:
    out = users_dir / "alice" / "reels"
    out.mkdir(parents=True)
    for name in ("reel_aaaa1111.mp4", "reel_aaaa1111_4x5.mp4", "reel_aaaa1111_1x1.mp4"):
        (out / name).write_bytes(b"x")
    items = _client("alice").get("/api/library").json()
    assert [i["filename"] for i in items] == ["reel_aaaa1111.mp4"]
    assert items[0]["extras"] == {"4:5": "reel_aaaa1111_4x5.mp4", "1:1": "reel_aaaa1111_1x1.mp4"}
