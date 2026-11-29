"""Reel credits: two free reels each, failed renders refund, only admins top people up."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import itsdangerous
import pytest
from fastapi.testclient import TestClient

from reelforge import credits, server
from tests.test_ai_shorts_features import _plan


def _client(email: str) -> TestClient:
    session = base64.b64encode(json.dumps(
        {"user": {"sub": "sub-" + email, "name": email.split("@")[0], "email": email}}).encode())
    cookie = itsdangerous.TimestampSigner(server._get_session_secret()).sign(session).decode()
    return TestClient(server.app, cookies={"session": cookie})


@pytest.fixture(autouse=True)
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(server, "USERS_DIR", tmp_path)
    monkeypatch.setenv("ADMIN_EMAILS", "boss@example.com")
    monkeypatch.delenv("FREE_REELS", raising=False)
    monkeypatch.delenv("ALLOWED_EMAILS", raising=False)
    monkeypatch.setattr(server, "_spawn", lambda fn: fn())  # run the job inline
    outcome = {"status": "done"}

    def fake_render(jid: str, *args: Any) -> None:
        server._update_job(jid, status=outcome["status"])

    monkeypatch.setattr(server, "_run_script_thread", fake_render)
    return outcome


def _render(c: TestClient) -> int:
    return c.post("/api/script/render",
                  json={"plan": _plan().model_dump(), "voice": "kokoro:af_heart"}).status_code


def test_two_free_reels_then_402(setup: dict[str, Any]) -> None:
    c = _client("ann@example.com")
    assert c.get("/api/me").json()["credits_left"] == 2
    assert [_render(c) for _ in range(3)] == [200, 200, 402]
    assert c.get("/api/me").json()["credits_left"] == 0
    # With nothing left, Claude isn't asked for a script either.
    assert c.post("/api/script/plan", json={"topic": "x"}).status_code == 402


def test_a_failed_render_gives_the_credit_back(setup: dict[str, Any]) -> None:
    setup["status"] = "error"
    c = _client("ann@example.com")
    assert _render(c) == 200
    assert c.get("/api/me").json()["credits_left"] == 2


def test_only_admins_can_top_up(setup: dict[str, Any]) -> None:
    ann, boss = _client("ann@example.com"), _client("boss@example.com")
    assert ann.get("/api/admin/users").status_code == 403
    assert ann.post("/api/admin/credits", json={"email": "ann@example.com", "add": 5}).status_code == 403
    assert ann.get("/admin").status_code == 403

    ann.get("/api/me")  # signs Ann up with her free reels
    assert boss.get("/admin").status_code == 200
    people = boss.get("/api/admin/users").json()["people"]
    assert [p["email"] for p in people] == ["ann@example.com"]  # admins aren't listed

    r = boss.post("/api/admin/credits", json={"email": " Ann@Example.com ", "add": 3})
    assert r.status_code == 200 and r.json()["left"] == 5
    # Someone who hasn't signed in yet: free reels plus the grant.
    assert boss.post("/api/admin/credits", json={"email": "new@example.com", "add": 1}).json()["left"] == 3
    assert boss.post("/api/admin/credits", json={"email": "new@example.com", "add": -50}).json()["left"] == 0
    assert boss.post("/api/admin/credits", json={"email": "nope", "add": 1}).status_code == 400
    assert boss.post("/api/admin/credits", json={"email": "a@b.co", "add": 0}).status_code == 400


def test_admins_are_never_charged_and_always_allowed(setup: dict[str, Any],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_EMAILS", "ann@example.com")
    boss = _client("boss@example.com")
    me = boss.get("/api/me").json()
    assert me["is_admin"] is True and me["credits_left"] is None
    assert [_render(boss) for _ in range(3)] == [200, 200, 200]


def test_free_reels_is_configurable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FREE_REELS", "5")
    ledger = tmp_path / "c.json"
    assert credits.left(ledger, "x@y.z") == 5
    assert credits.charge(ledger, "X@Y.Z") and credits.left(ledger, "x@y.z") == 4
    assert oct(ledger.stat().st_mode & 0o777) == "0o600"
