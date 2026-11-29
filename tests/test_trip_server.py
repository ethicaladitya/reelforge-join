"""Trip endpoints: uploads never overwrite, jobs stay private, bad settings are refused."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import itsdangerous
import pytest
from fastapi.testclient import TestClient

from reelforge import server


def _client(uid: str) -> TestClient:
    session = base64.b64encode(json.dumps({"user": {"sub": uid, "name": uid}}).encode())
    cookie = itsdangerous.TimestampSigner(server._get_session_secret()).sign(session).decode()
    return TestClient(server.app, cookies={"session": cookie})


@pytest.fixture(autouse=True)
def users_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(server, "USERS_DIR", tmp_path)
    return tmp_path


def test_same_name_uploads_are_kept_apart(users_dir: Path) -> None:
    c = _client("alice")
    names = [c.post("/api/trip/upload", data={"session_id": "s1"},
                    files={"file": ("IMG_0001.HEIC", content)}).json()["filename"]
             for content in (b"phone one", b"phone two")]
    assert names == ["IMG_0001.HEIC", "IMG_0001_1.HEIC"]
    trip = users_dir / "alice" / "uploads" / "s1" / "trip"
    assert (trip / "IMG_0001.HEIC").read_bytes() == b"phone one"
    assert c.post("/api/trip/upload", data={"session_id": "s1"},
                  files={"file": ("notes.txt", b"x")}).status_code == 400


def test_session_id_cannot_escape_the_users_folder(users_dir: Path) -> None:
    c = _client("alice")
    c.post("/api/upload/music", data={"session_id": "../../bob/uploads/x"},
           files={"file": ("song.mp3", b"x")})
    assert not (users_dir / "bob").exists()


def test_jobs_are_private_and_bad_settings_refused(users_dir: Path) -> None:
    jid = server._new_job()
    server._update_job(jid, user_id="alice")
    assert _client("alice").get(f"/api/jobs/{jid}").status_code == 200
    assert _client("bob").get(f"/api/jobs/{jid}").status_code == 404
    assert TestClient(server.app).get(f"/api/jobs/{jid}").status_code == 401

    c = _client("alice")
    c.post("/api/trip/upload", data={"session_id": "s1"}, files={"file": ("a.jpg", b"x")})
    r = c.post("/api/trip/render", json={"session_id": "s1", "cut": 0})
    assert r.status_code == 400


def test_free_music_option_reaches_the_trip_config(users_dir: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(server, "_spawn", lambda fn: fn())

    def fake_trip(jid: str, dump: Path, out: Path, overrides: dict, music: Path | None) -> None:
        seen.append(overrides["trip"])
        server._update_job(jid, status="done")

    monkeypatch.setattr(server, "_run_trip_thread", fake_trip)
    c = _client("alice")
    assert "Free music that fits the trip" in c.get("/trip").text
    c.post("/api/trip/upload", data={"session_id": "s1"}, files={"file": ("a.jpg", b"x")})
    assert c.post("/api/trip/render", json={"session_id": "s1", "free_music": True}).status_code == 200
    assert seen[-1]["free_music"] is True
    # An uploaded song wins over free music.
    c.post("/api/upload/music", data={"session_id": "s1"}, files={"file": ("s.mp3", b"x")})
    r = c.post("/api/trip/render", json={"session_id": "s1", "free_music": True, "music": "s.mp3"})
    assert r.status_code == 200 and seen[-1]["free_music"] is False
