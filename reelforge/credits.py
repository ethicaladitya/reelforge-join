"""Reel credits: each person gets a few free reels, then an admin tops them up.

One JSON ledger, keyed by lower-cased email (so an admin can top up someone who hasn't signed
in yet). A render takes a credit when it starts and gives it back if it fails. Admins
(ADMIN_EMAILS, comma-separated) are never charged.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def free_reels() -> int:
    """Credits a new person starts with (FREE_REELS, default 2)."""
    try:
        return max(0, int(os.environ.get("FREE_REELS", "2")))
    except ValueError:
        return 2


def is_admin(email: str) -> bool:
    admins = {e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()}
    return bool(email) and email.strip().lower() in admins


def _load(path: Path) -> dict[str, dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def _save(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.chmod(0o600)
    os.replace(tmp, path)


def _entry(data: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
    if key not in data:
        data[key] = {"left": free_reels(), "used": 0, "granted": 0, "name": "",
                     "created": int(time.time())}
    return data[key]


def touch(path: Path, key: str, name: str = "") -> dict[str, Any]:
    """Make sure *key* has a ledger entry (new people get the free reels); return it."""
    key = key.strip().lower()
    with _lock:
        data = _load(path)
        e = _entry(data, key)
        if name and e.get("name") != name:
            e["name"] = name
        _save(path, data)
        return dict(e)


def left(path: Path, key: str) -> int:
    key = key.strip().lower()
    with _lock:
        e = _load(path).get(key)
    return free_reels() if e is None else int(e["left"])


def charge(path: Path, key: str) -> bool:
    """Take one credit; False (and nothing taken) when there are none left."""
    key = key.strip().lower()
    with _lock:
        data = _load(path)
        e = _entry(data, key)
        if e["left"] <= 0:
            _save(path, data)
            return False
        e["left"] -= 1
        e["used"] += 1
        _save(path, data)
        return True


def refund(path: Path, key: str) -> None:
    """Give back the credit a failed render took."""
    key = key.strip().lower()
    with _lock:
        data = _load(path)
        e = _entry(data, key)
        e["left"] += 1
        e["used"] = max(0, e["used"] - 1)
        _save(path, data)


def grant(path: Path, key: str, n: int) -> dict[str, Any]:
    """Add *n* credits (negative takes some away, never below zero); return the entry."""
    key = key.strip().lower()
    with _lock:
        data = _load(path)
        e = _entry(data, key)
        before = e["left"]
        e["left"] = max(0, before + n)
        e["granted"] += e["left"] - before
        _save(path, data)
        return dict(e)


def everyone(path: Path) -> list[dict[str, Any]]:
    with _lock:
        data = _load(path)
    return sorted(({"email": k, **v} for k, v in data.items()), key=lambda r: r["email"])
