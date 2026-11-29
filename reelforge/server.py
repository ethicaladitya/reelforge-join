"""FastAPI server for the ReelForge web UI."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiofiles
import hashlib
import hmac
import os
import re
import secrets

import httpx
from authlib.integrations.httpx_client import AsyncOAuth2Client
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from . import credits as _credits
from .config import TripConfig, load_config
from .exceptions import ReelForgeError
from .ffmpeg_utils import probe, require_ffmpeg

log = logging.getLogger("reelforge")

# ---------------------------------------------------------------------------
# Job registry (in-memory; single-server use)
# ---------------------------------------------------------------------------

_jobs: dict[str, dict[str, Any]] = {}
_job_lock = threading.Lock()


def _new_job() -> str:
    jid = str(uuid.uuid4())
    with _job_lock:
        _jobs[jid] = {
            "id": jid,
            "status": "pending",   # pending | running | done | error
            "progress": 0,
            "stage": "",
            "log": [],
            "output": None,
            "error": None,
            "started_at": None,
            "finished_at": None,
        }
    return jid


def _update_job(jid: str, **kwargs: Any) -> None:
    with _job_lock:
        if jid in _jobs:
            _jobs[jid].update(kwargs)


def _get_job(jid: str) -> dict[str, Any]:
    with _job_lock:
        job = _jobs.get(jid)
        if job is None:
            raise KeyError(jid)
        return dict(job)


# ---------------------------------------------------------------------------
# Progress-capturing pipeline runner
# ---------------------------------------------------------------------------


class ProgressLogger(logging.Handler):
    """Capture log records and append to a job's log list."""

    def __init__(self, jid: str) -> None:
        super().__init__()
        self._jid = jid

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        with _job_lock:
            if self._jid in _jobs:
                _jobs[self._jid]["log"].append(msg)


_STAGES = [  # labels match the StepLogger steps in pipeline.py
    ("Discover clips", 3),
    ("Probe & trim silence", 6),
    ("Cut & grade clips", 10),
    ("Transcribe audio", 34),
    ("Review with Claude", 40),
    ("Fetch B-roll", 46),
    ("Render end card", 50),
    ("Write captions", 53),
    ("Composite & export", 56),
    ("Mix music & master", 94),
]

_STAGE_PROGRESS = {name: pct for name, pct in _STAGES}


def _run_pipeline_thread(
    jid: str,
    clips_dir: Path,
    output_path: Path,
    config_overrides: dict[str, Any],
    music_path: Path | None,
    base_dir: Path,
) -> None:
    """Run the pipeline in a background thread and update job state."""
    _update_job(jid, status="running", started_at=time.time())

    # Attach progress logger to reelforge logger
    handler = ProgressLogger(jid)
    handler.setFormatter(logging.Formatter("%(message)s"))
    rf_log = logging.getLogger("reelforge")
    rf_log.addHandler(handler)

    # Monkey-patch StepLogger to emit progress updates
    import reelforge.logger as _rl

    _original_enter = _rl.StepLogger.__enter__
    _original_exit = _rl.StepLogger.__exit__

    def _patched_enter(self: _rl.StepLogger) -> _rl.StepLogger:
        pct = _STAGE_PROGRESS.get(self._label, None)
        if pct is not None:
            _update_job(jid, stage=self._label, progress=pct)
        return _original_enter(self)

    _rl.StepLogger.__enter__ = _patched_enter  # type: ignore[method-assign]

    try:
        from .config import build_config
        import yaml

        base_cfg_path = base_dir / "config" / "default.yaml"
        base_raw: dict[str, Any] = {}
        if base_cfg_path.exists():
            with base_cfg_path.open() as f:
                base_raw = yaml.safe_load(f) or {}

        cfg = build_config(base_raw, config_overrides)

        from .pipeline import ReelPipeline

        pipeline = ReelPipeline(
            cfg,
            clips_dir=clips_dir,
            output_path=output_path,
            music_path=music_path,
            verbose=False,
            base_dir=base_dir,
        )
        result = pipeline.run()

        _update_job(
            jid,
            status="done",
            progress=100,
            stage="Complete",
            output=str(result.output_path),
            music=result.music,
            review=result.review,
            caption=result.caption_path.read_text() if result.caption_path else "",
            music_credit=result.music_credit,
            extra_outputs={f: p.name for f, p in result.extra_outputs.items()},
            finished_at=time.time(),
        )

    except ReelForgeError as exc:
        _update_job(jid, status="error", error=str(exc), finished_at=time.time())
    except Exception as exc:
        import traceback
        _update_job(
            jid,
            status="error",
            error=f"{exc}\n{traceback.format_exc()}",
            finished_at=time.time(),
        )
    finally:
        rf_log.removeHandler(handler)
        _rl.StepLogger.__enter__ = _original_enter  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


BASE_DIR = Path(__file__).parent.parent
USERS_DIR = BASE_DIR / "output" / "users"  # per-user data root

# Google OAuth config — read from env or fall back to stored config
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
# Facebook/Instagram OAuth
FACEBOOK_APP_ID = os.environ.get("FACEBOOK_APP_ID", "")
FACEBOOK_APP_SECRET = os.environ.get("FACEBOOK_APP_SECRET", "")
# PUBLIC_URL must be set when running behind a reverse proxy / tunnel
# e.g. PUBLIC_URL=https://reeleditor.ariham.com
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")
_GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"
_FB_AUTH_URL = "https://www.facebook.com/v19.0/dialog/oauth"
_FB_TOKEN_URL = "https://graph.facebook.com/v19.0/oauth/access_token"


def _app_base(request: Request) -> str:
    """Return the public base URL, falling back to request.base_url."""
    return PUBLIC_URL if PUBLIC_URL else str(request.base_url).rstrip("/")

# Session secret — persist across restarts
_SECRET_FILE = BASE_DIR / "output" / "_secret.key"


def _get_session_secret() -> str:
    if _SECRET_FILE.exists():
        return _SECRET_FILE.read_text().strip()
    secret = secrets.token_hex(32)
    _SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SECRET_FILE.write_text(secret)
    return secret


# ---------------------------------------------------------------------------
# Per-user path helpers
# ---------------------------------------------------------------------------


def user_dir(uid: str) -> Path:
    return USERS_DIR / uid


def user_outputs(uid: str) -> Path:
    return user_dir(uid) / "reels"


def user_uploads(uid: str) -> Path:
    return user_dir(uid) / "uploads"


def user_settings_file(uid: str) -> Path:
    return user_dir(uid) / "settings.json"


def user_yt_token(uid: str) -> Path:
    return user_dir(uid) / "yt_token.json"


def user_yt_creds(uid: str) -> Path:
    return user_dir(uid) / "yt_credentials.json"


def _load_settings(uid: str) -> dict[str, Any]:
    f = user_settings_file(uid)
    return json.loads(f.read_text()) if f.exists() else {}


def _save_settings(uid: str, data: dict[str, Any]) -> None:
    user_settings_file(uid).write_text(json.dumps(data, indent=2))


def _ensure_user_dirs(uid: str) -> None:
    user_outputs(uid).mkdir(parents=True, exist_ok=True)
    user_uploads(uid).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------


def _get_user(request: Request) -> dict[str, Any] | None:
    return request.session.get("user")


def _allowed(user: dict[str, Any]) -> bool:
    """ALLOWED_EMAILS (comma-separated) limits who can use the app; unset means anyone."""
    allowed = {e.strip().lower() for e in os.environ.get("ALLOWED_EMAILS", "").split(",")
               if e.strip()}
    email = str(user.get("email", "")).lower()
    return not allowed or email in allowed or _credits.is_admin(email)


def _require_user(request: Request) -> dict[str, Any]:
    user = _get_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _allowed(user):
        raise HTTPException(status_code=403, detail="This account isn't allowed here")
    return user


def _require_user_page(request: Request) -> dict[str, Any]:
    """For HTML pages — raises redirect instead of 401."""
    user = _get_user(request)
    if not user:
        path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        raise _LoginRedirect(path)
    if not _allowed(user):
        raise HTTPException(status_code=403, detail="This account isn't allowed here")
    return user


# Claude calls cost money: cap how often one account can ask for a script.
_PLAN_LIMIT, _PLAN_WINDOW = 20, 3600.0
_plan_calls: dict[str, list[float]] = {}


def _rate_limited(uid: str) -> bool:
    now = time.time()
    with _job_lock:
        calls = [t for t in _plan_calls.get(uid, []) if now - t < _PLAN_WINDOW]
        limited = len(calls) >= _PLAN_LIMIT
        if not limited:
            calls.append(now)
        _plan_calls[uid] = calls
    return limited


# Reel credits: FREE_REELS each (default 2), topped up by an admin (ADMIN_EMAILS) on /admin.
def _ledger() -> Path:
    return USERS_DIR / "_credits.json"


def _credit_key(user: dict[str, Any]) -> str:
    return str(user.get("email") or user["sub"]).lower()


def _credits_left(user: dict[str, Any]) -> int | None:
    """Reels this person can still make; None means unlimited (an admin)."""
    if _credits.is_admin(str(user.get("email", ""))):
        return None
    return _credits.left(_ledger(), _credit_key(user))


_NO_CREDITS = "You've used all your reels. Ask the admin to add more credits."


def _need_credit(user: dict[str, Any]) -> None:
    """Refuse (402) when there's nothing left, without taking anything."""
    if _credits_left(user) == 0:
        raise HTTPException(status_code=402, detail=_NO_CREDITS)


def _start_charged(user: dict[str, Any], jid: str, target: Any, args: tuple[Any, ...]) -> None:
    """Take a credit and run *target* in the background; a render that fails gives it back."""
    key = None if _credits_left(user) is None else _credit_key(user)
    if key and not _credits.charge(_ledger(), key):
        _update_job(jid, status="error", error=_NO_CREDITS, finished_at=time.time())
        raise HTTPException(status_code=402, detail=_NO_CREDITS)

    def run() -> None:
        try:
            target(*args)
        finally:
            if key and _jobs.get(jid, {}).get("status") != "done":
                _credits.refund(_ledger(), key)

    _spawn(run)


def _spawn(fn: Any) -> None:
    threading.Thread(target=fn, daemon=True).start()


def _require_admin(request: Request) -> dict[str, Any]:
    user = _require_user(request)
    if not _credits.is_admin(str(user.get("email", ""))):
        raise HTTPException(status_code=403, detail="Admins only")
    return user


class _LoginRedirect(Exception):
    def __init__(self, next_url: str = "/") -> None:
        self.next_url = next_url


def _google_configured() -> bool:
    return bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    USERS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Reel Editor", version="0.1.0", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=_get_session_secret(), max_age=30 * 24 * 3600)

UI_DIR = Path(__file__).parent / "ui"
DOCS_DIR = BASE_DIR / "docs"
# Only the static folder is public: theme CSS and the favicon, nothing that needs a login.
app.mount("/static", StaticFiles(directory=UI_DIR / "static"), name="static")

# Shared <head> extras and top bar for every signed-in page. Pages hold <!--HEAD--> and <!--NAV-->.
_HEAD = """<link rel="icon" href="/static/favicon.svg" type="image/svg+xml"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&display=swap"/>
<link rel="stylesheet" href="/static/theme.css?v=4"/>"""

_NAV_ITEMS = [
    ("render", "/render", "Talking head",
     '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v3"/>'),
    ("trip", "/trip", "Trip",
     '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/>'),
    ("script", "/script", "Script",
     '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>'),
    ("library", "/library", "Library",
     '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/>'
     '<rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>'),
    ("settings", "/settings", "Settings",
     '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65'
     ' 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33'
     'l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65'
     ' 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0'
     ' 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06'
     '.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>'),
]

BRAND_MARK = ('<span class="brand-mark"><svg viewBox="0 0 24 24" fill="#fff">'
              '<path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/>'
              '</svg></span>')


def _nav(active: str) -> str:
    tabs = "".join(
        f'<a href="{href}"{" class=active aria-current=page" if key == active else ""}>'
        f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"'
        f' stroke-linejoin="round">{icon}</svg>{label}</a>'
        for key, href, label, icon in _NAV_ITEMS
    )
    return f"""<header class="topbar">
  <a class="brand" href="/render">{BRAND_MARK}<span class="brand-name">Reel Editor</span></a>
  <nav class="tabs">{tabs}</nav>
  <div class="user-chip">
    <img id="nav-avatar" alt="" hidden referrerpolicy="no-referrer"/><span class="avatar-fallback" id="nav-initial"></span>
    <span id="nav-name"></span><a id="nav-credits" class="credits-pill" href="/admin" hidden></a>
    <a href="/auth/logout">Sign out</a>
  </div>
</header>
<script>
fetch('/api/me').then(r => r.json()).then(u => {{
  const name = (u.name || '').trim();
  document.getElementById('nav-name').textContent = name.split(' ')[0];
  document.getElementById('nav-initial').textContent = (name[0] || '?').toUpperCase();
  const credits = document.getElementById('nav-credits');
  if (u.is_admin) {{ credits.textContent = 'Admin'; credits.hidden = false; }}
  else if (u.credits_left != null) {{
    credits.textContent = u.credits_left === 1 ? '1 reel left' : `${{u.credits_left}} reels left`;
    credits.classList.toggle('empty', u.credits_left === 0);
    credits.removeAttribute('href');
    credits.hidden = false;
  }}
  if (u.picture) {{
    const img = document.getElementById('nav-avatar');
    img.onload = () => {{ img.hidden = false; document.getElementById('nav-initial').remove(); }};
    img.src = u.picture;
  }}
}}).catch(() => {{}});
</script>"""


def _app_page(html: str, active: str) -> HTMLResponse:
    return HTMLResponse(html.replace("<!--HEAD-->", _HEAD, 1).replace("<!--NAV-->", _nav(active), 1))


# The marketing pages. In production nginx serves docs/ directly; these make local runs match.
_DOC_PAGES = {"privacy", "terms", "support"}


@app.get("/", include_in_schema=False)
async def landing_page() -> FileResponse:
    return FileResponse(DOCS_DIR / "index.html")


@app.get("/{page}.html", include_in_schema=False)
async def doc_page(page: str) -> FileResponse:
    if page not in _DOC_PAGES:
        raise HTTPException(status_code=404)
    return FileResponse(DOCS_DIR / f"{page}.html")


# ---------------------------------------------------------------------------
# Exception handler for login redirects
# ---------------------------------------------------------------------------


from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402


@app.exception_handler(_LoginRedirect)
async def _login_redirect_handler(request: Request, exc: _LoginRedirect) -> RedirectResponse:
    from urllib.parse import quote

    return RedirectResponse(f"/auth/login?next={quote(exc.next_url, safe='/')}")


# ---------------------------------------------------------------------------
# Static HTML UI (single-file, no build step)
# ---------------------------------------------------------------------------

UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Talking-head reel · Reel Editor</title>
<!--HEAD-->
<style>
  .layout { max-width: 1240px; margin: 0 auto; padding: 32px 28px 64px;
            display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 24px; align-items: start; }
  .col { display: flex; flex-direction: column; gap: 20px; min-width: 0; }
  .side { position: sticky; top: 88px; display: flex; flex-direction: column; gap: 16px; }
  @media (max-width: 960px) {
    .layout { grid-template-columns: 1fr; padding: 20px 16px 48px; }
    .side { position: static; }
  }

  #drop-zone { padding: 40px 24px; }
  #drop-zone strong { display: block; font-size: 16px; margin-bottom: 4px; }
  #drop-zone p { color: var(--muted); font-size: 13.5px; }
  .formats { margin-top: 12px; font-size: 12px; color: var(--muted); }
  #file-input { display: none; }

  #clip-list-header { display: none; align-items: center; justify-content: space-between; margin: 18px 0 10px; }
  #clip-count { font-size: 13px; font-weight: 700; color: var(--text2); }
  #sort-btn { padding: 6px 12px; font-size: 12.5px; }
  #sort-btn.on { border-color: var(--accent); color: var(--accent-ink); background: var(--accent-soft); }
  #clip-list { display: flex; flex-direction: column; gap: 8px; }
  .clip-item {
    display: flex; align-items: center; gap: 12px; padding: 10px 12px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    cursor: grab; transition: border-color 0.15s, box-shadow 0.15s;
  }
  .clip-item:hover { border-color: var(--border2); box-shadow: var(--shadow-sm); }
  .clip-item.dragging { opacity: 0.45; }
  .clip-item.drag-target { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(242, 84, 45, 0.15); }
  .clip-grip { color: var(--border2); display: flex; flex-shrink: 0; }
  .clip-order {
    width: 26px; height: 26px; border-radius: 8px; flex-shrink: 0; display: grid; place-items: center;
    background: var(--accent-soft); color: var(--accent-ink); font-size: 12px; font-weight: 800;
  }
  .clip-name { flex: 1; font-weight: 600; font-size: 13.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .clip-size { color: var(--muted); font-size: 12px; flex-shrink: 0; font-variant-numeric: tabular-nums; }
  .clip-remove { border: none; background: none; color: var(--muted); cursor: pointer; padding: 6px; border-radius: 8px; display: flex; }
  .clip-remove:hover { background: var(--error-soft); color: var(--error); }

  .settings-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 18px; }
  @media (max-width: 640px) { .settings-grid { grid-template-columns: 1fr; } }
  .setting-row { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
  .setting-row.full { grid-column: 1 / -1; }
  .setting-row > label { font-size: 12.5px; font-weight: 600; color: var(--text2); }
  .setting-row input[type=text], .setting-row select { width: 100%; }
  .color-field { display: flex; gap: 8px; align-items: center; }
  .color-swatch { width: 38px; height: 38px; border-radius: 10px; border: 1px solid var(--border2); flex-shrink: 0; background: #FFD400; }
  .toggles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px;
             margin-top: 20px; padding-top: 20px; border-top: 1px solid var(--border); }
  .toggle {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; cursor: pointer;
    padding: 11px 12px; border: 1px solid var(--border); border-radius: 12px; background: var(--surface2);
    font-size: 13.5px; font-weight: 600;
  }
  .toggle small { display: block; font-size: 12px; font-weight: 500; color: var(--muted); }
  #music-drop { padding: 14px; font-size: 13.5px; color: var(--muted); display: flex; align-items: center; justify-content: center; gap: 8px; }
  #music-drop svg { width: 18px; height: 18px; flex-shrink: 0; }
  #music-drop.has-file { border-style: solid; border-color: var(--success); background: var(--success-soft); color: var(--success); font-weight: 600; }

  #progress-panel, #output-panel, #review-panel { display: none; }
  #progress-panel.visible, #output-panel.visible, #review-panel.visible { display: block; }
  #review-panel .card-title { justify-content: space-between; }
  .score { font-size: 13px; font-weight: 700; padding: 3px 10px; border-radius: 999px; background: var(--surface2); }
  .score.good { background: var(--success-soft); color: var(--success); }
  .score.ok { background: var(--accent-soft); color: var(--accent-ink); }
  .rv-text { font-size: 14px; line-height: 1.5; color: var(--text2); }
  .rv-block { margin-top: 14px; }
  .rv-label { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-bottom: 6px; }
  .rv-quote { font-size: 14px; font-weight: 600; border-left: 3px solid var(--accent); padding-left: 10px; }
  .rv-list { padding-left: 18px; font-size: 13.5px; line-height: 1.55; color: var(--text2); }
  #rv-caption { width: 100%; font: inherit; font-size: 13.5px; padding: 10px; border: 1px solid var(--border2); border-radius: 10px; background: var(--surface2); resize: vertical; }
  #rv-copy { margin-top: 8px; width: 100%; }
  .extra-dl { display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
  .extra-dl:empty { display: none; }
  .extra-dl a { font-size: 12.5px; padding: 7px 10px; }
  .progress-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
  #progress-pct { font-size: 13px; font-weight: 700; color: var(--text2); font-variant-numeric: tabular-nums; }
  #stage-label { font-size: 14px; font-weight: 600; margin-bottom: 10px; }
  #output-video { width: 100%; border-radius: 12px; background: #000; max-height: 540px; display: block; }
  .output-actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; }
  .output-actions .btn { padding: 9px 8px; font-size: 13px; }
  .steps-list { list-style: none; display: flex; flex-direction: column; gap: 12px; }
  .steps-list li { display: flex; gap: 12px; align-items: flex-start; font-size: 13.5px; color: var(--text2); }
  .steps-list .n {
    width: 24px; height: 24px; border-radius: 50%; flex-shrink: 0; display: grid; place-items: center;
    background: var(--surface2); border: 1px solid var(--border); font-size: 12px; font-weight: 700;
  }
  .tip { font-size: 12.5px; color: var(--muted); margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--border); }
  .tip code { font-family: var(--mono); font-size: 12px; background: var(--surface2); padding: 1px 5px; border-radius: 5px; }
</style>
</head>
<body>
<!--NAV-->

<div class="layout">
  <div class="col">
    <div class="page-head">
      <h1>Talking-head reel</h1>
      <p>Drop your clips in order. Reel Editor trims the silences, adds word-by-word captions,
        evens out the audio and cuts it all into a 1080×1920 reel.</p>
    </div>

    <div class="card">
      <div class="card-title">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="20" height="18" rx="3"/><path d="M7 3v18M17 3v18M2 8h5M2 16h5M17 8h5M17 16h5"/></svg>
        Clips
      </div>
      <div id="drop-zone" class="dropzone">
        <div class="drop-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M20 16v3a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-3"/></svg></div>
        <strong>Drop video clips here</strong>
        <p>or click to browse your files</p>
        <div class="formats">MP4 · MOV · WebM · MKV &nbsp;·&nbsp; drag rows to reorder</div>
      </div>
      <input type="file" id="file-input" multiple accept=".mp4,.mov,.webm,.mkv"/>
      <div id="clip-list-header">
        <span id="clip-count"></span>
        <button id="sort-btn" class="btn" onclick="toggleSort()">Sort by name</button>
      </div>
      <div id="clip-list"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/></svg>
        Look &amp; captions
      </div>
      <div class="settings-grid">
        <div class="setting-row">
          <label for="s-style">Style</label>
          <select id="s-style">
            <option value="classic" selected>Classic, bold captions</option>
            <option value="premium">Premium &amp; minimal</option>
            <option value="editorial">Magazine editorial</option>
            <option value="kinetic">Bold &amp; kinetic</option>
            <option value="clean">Phone-native clean</option>
          </select>
        </div>
        <div class="setting-row">
          <label for="s-fit">Landscape clips</label>
          <select id="s-fit">
            <option value="crop" selected>Crop to fill the screen</option>
            <option value="blur">Whole frame, blurred fill</option>
            <option value="pad">Black bars</option>
          </select>
        </div>
        <div class="setting-row">
          <label for="s-handle">Your handle</label>
          <input type="text" id="s-handle" value="@ethicaladitya" placeholder="@yourhandle"/>
        </div>
        <div class="setting-row">
          <label for="s-transition">Transition</label>
          <select id="s-transition">
            <option value="" selected>Style default</option>
            <option value="fade">Fade</option>
            <option value="dissolve">Cross dissolve</option>
            <option value="dip_to_black">Dip to black</option>
            <option value="none">None</option>
          </select>
        </div>
        <div class="setting-row">
          <label for="s-model">Caption accuracy</label>
          <select id="s-model">
            <option value="tiny">Fastest (tiny)</option>
            <option value="base" selected>Fast, good accuracy (base)</option>
            <option value="small">Better accuracy (small)</option>
            <option value="medium">High accuracy, slower (medium)</option>
            <option value="large-v3">Best accuracy, slowest (large-v3)</option>
          </select>
        </div>
        <div class="setting-row">
          <label for="s-highlight-color">Keyword colour</label>
          <div class="color-field">
            <span class="color-swatch" id="hl-swatch"></span>
            <input type="text" id="s-highlight-color" value="#FFD400" placeholder="#FFD400"/>
          </div>
        </div>
        <div class="setting-row full">
          <label for="s-keywords">Words to highlight <span class="muted" style="font-weight:500">(comma-separated)</span></label>
          <input type="text" id="s-keywords" value="WordPress,Backup,Security,Hack,Malware,Plugin,Speed,SSL,Database"/>
        </div>
        <div class="setting-row full">
          <label>Background music <span class="muted" style="font-weight:500">(optional)</span></label>
          <div id="music-drop" class="dropzone"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg><span>Drop an MP3 or WAV, or click to browse</span></div>
          <input type="file" id="music-input" accept=".mp3,.wav,.aac,.m4a" style="display:none"/>
        </div>
      </div>
      <div class="toggles">
        <label class="toggle"><span>Captions<small>Word-by-word subtitles</small></span><input type="checkbox" class="switch" id="s-captions" checked/></label>
        <label class="toggle"><span>Zoom effects<small>Slow push-ins</small></span><input type="checkbox" class="switch" id="s-zoom" checked/></label>
        <label class="toggle"><span>Watermark<small>Your handle on screen</small></span><input type="checkbox" class="switch" id="s-watermark" checked/></label>
        <label class="toggle"><span>End card<small>Closing follow card</small></span><input type="checkbox" class="switch" id="s-endcard" checked/></label>
        <label class="toggle"><span>Auto music<small>A ducked bed when you don't add a song</small></span><input type="checkbox" class="switch" id="s-music-auto" checked/></label>
        <label class="toggle"><span>Claude review<small>Hook check and post caption</small></span><input type="checkbox" class="switch" id="s-review" checked/></label>
        <label class="toggle"><span>Hook title<small>Claude's hook line on screen</small></span><input type="checkbox" class="switch" id="s-hook-title" checked/></label>
        <label class="toggle"><span>B-roll<small>Stock cutaways (needs a Pexels key)</small></span><input type="checkbox" class="switch" id="s-broll" checked/></label>
        <label class="toggle"><span>Sound effects<small>A pop on the title, whooshes into B-roll</small></span><input type="checkbox" class="switch" id="s-sfx" checked/></label>
      </div>
      <div class="setting-row" style="margin-top:16px">
        <label>Also export for feed posts <span class="muted" style="font-weight:500">(captions refitted)</span></label>
        <div class="chips">
          <label class="chip"><input type="checkbox" name="fmt" value="4:5"><span>4:5 portrait</span></label>
          <label class="chip"><input type="checkbox" name="fmt" value="1:1"><span>1:1 square</span></label>
        </div>
      </div>
      <div class="setting-row" id="endcard-text-row" style="margin-top:16px">
        <label for="s-endcard-text">End card line <span class="muted" style="font-weight:500">(optional)</span></label>
        <input type="text" id="s-endcard-text" placeholder="Follow for practical WordPress tips." maxlength="80"/>
      </div>
    </div>
  </div>

  <aside class="side">
    <button id="render-btn" class="btn btn-primary btn-lg" onclick="startRender()">Render reel</button>

    <div class="card" id="progress-panel">
      <div class="progress-top">
        <span id="status-pill" class="pill running"><span class="dot"></span><span id="status-text">Running</span></span>
        <span id="progress-pct">0%</span>
      </div>
      <div id="stage-label">Starting…</div>
      <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>
      <details class="log-details" id="log-details"><summary>Show details</summary><div class="log" id="log-box"></div></details>
    </div>

    <div class="card" id="output-panel">
      <div class="card-title">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>
        Your reel is ready
      </div>
      <video id="output-video" controls playsinline></video>
      <div class="output-actions">
        <a id="download-btn" class="btn btn-primary" download="final_reel.mp4">Download</a>
        <a href="/library" class="btn">Library</a>
        <button class="btn" onclick="resetUI()">New reel</button>
      </div>
      <div class="extra-dl" id="extra-dl"></div>
    </div>

    <div class="card" id="review-panel">
      <div class="card-title">Editor's notes <span class="score" id="rv-score"></span></div>
      <p class="rv-text" id="rv-feedback"></p>
      <div class="rv-block" id="rv-opener-wrap"><div class="rv-label">Try opening with</div><p class="rv-quote" id="rv-opener"></p></div>
      <div class="rv-block" id="rv-notes-wrap"><div class="rv-label">Notes</div><ul class="rv-list" id="rv-notes"></ul></div>
      <div class="rv-block" id="rv-caption-wrap">
        <div class="rv-label">Post caption</div>
        <textarea id="rv-caption" rows="5" readonly></textarea>
        <button class="btn" id="rv-copy" onclick="copyCaption()">Copy caption</button>
      </div>
    </div>

    <div class="card" id="help-card">
      <div class="card-title">How it works</div>
      <ol class="steps-list">
        <li><span class="n">1</span><span>Drop your clips, then drag them into order</span></li>
        <li><span class="n">2</span><span>Pick a style and the words to highlight</span></li>
        <li><span class="n">3</span><span>Render, then download or publish from your Library</span></li>
      </ol>
      <div class="tip">Tip: name clips <code>01_hook.mp4</code>, <code>02_…</code> and press “Sort by name”.</div>
    </div>
  </aside>
</div>

<script>
// ─────────────────────────────────────────────
// State
// ─────────────────────────────────────────────
let clips = [];       // {file, name, size, uploadedName}
let musicFile = null;
let currentJobId = null;
let ws = null;

// Options that only matter when their feature is on follow its toggle.
function syncDependentOptions() {
  const cap = document.getElementById('s-captions').checked;
  for (const id of ['s-model', 's-highlight-color', 's-keywords']) {
    const row = document.getElementById(id).closest('.setting-row');
    row.style.opacity = cap ? '' : '0.45';
    document.getElementById(id).disabled = !cap;
  }
  document.getElementById('endcard-text-row').style.display =
    document.getElementById('s-endcard').checked ? '' : 'none';
  const rev = document.getElementById('s-review').checked;
  for (const id of ['s-hook-title', 's-broll']) {
    document.getElementById(id).disabled = !rev;
    document.getElementById(id).closest('.toggle').style.opacity = rev ? '' : '0.45';
  }
}
document.getElementById('s-review').addEventListener('change', syncDependentOptions);
document.getElementById('s-captions').addEventListener('change', syncDependentOptions);
document.getElementById('s-endcard').addEventListener('change', syncDependentOptions);
let sessionId = crypto.randomUUID(); // fresh session per page load
let autoSort = false;

// ─────────────────────────────────────────────
// Drop zone
// ─────────────────────────────────────────────
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');

dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => addFiles([...e.target.files]));

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  addFiles([...e.dataTransfer.files]);
});

function naturalKey(name) {
  return name.replace(/(\d+)/g, n => n.padStart(10, '0')).toLowerCase();
}

function addFiles(files) {
  const videoExts = ['.mp4','.mov','.webm','.mkv'];
  const valid = files.filter(f => videoExts.some(e => f.name.toLowerCase().endsWith(e)));
  valid.forEach(f => {
    if (!clips.find(c => c.name === f.name))
      clips.push({ file: f, name: f.name, size: f.size, uploadedName: null });
  });
  if (autoSort) clips.sort((a, b) => naturalKey(a.name).localeCompare(naturalKey(b.name)));
  renderClipList();
}

function toggleSort() {
  autoSort = !autoSort;
  const btn = document.getElementById('sort-btn');
  if (autoSort) clips.sort((a, b) => naturalKey(a.name).localeCompare(naturalKey(b.name)));
  btn.classList.toggle('on', autoSort);
  btn.textContent = autoSort ? 'Sorted by name' : 'Sort by name';
  renderClipList();
}

const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function renderClipList() {
  const list = document.getElementById('clip-list');
  const hdr = document.getElementById('clip-list-header');
  if (clips.length === 0) {
    list.innerHTML = '';
    hdr.style.display = 'none';
    return;
  }
  hdr.style.display = 'flex';
  document.getElementById('clip-count').textContent = `${clips.length} clip${clips.length > 1 ? 's' : ''}`;

  list.innerHTML = clips.map((c, i) => `
    <div class="clip-item" draggable="true" data-idx="${i}"
         ondragstart="dragStart(event,${i})" ondragover="dragOver(event,${i})"
         ondrop="dragDrop(event,${i})" ondragleave="dragLeave(event)">
      <span class="clip-grip"><svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><circle cx="9" cy="6" r="1.6"/><circle cx="15" cy="6" r="1.6"/><circle cx="9" cy="12" r="1.6"/><circle cx="15" cy="12" r="1.6"/><circle cx="9" cy="18" r="1.6"/><circle cx="15" cy="18" r="1.6"/></svg></span>
      <div class="clip-order">${i+1}</div>
      <div class="clip-name" title="${esc(c.name)}">${esc(c.name)}</div>
      <div class="clip-size">${fmtSize(c.size)}</div>
      <button class="clip-remove" onclick="removeClip(${i})" aria-label="Remove clip"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
    </div>
  `).join('');
}

function removeClip(idx) {
  clips.splice(idx, 1);
  renderClipList();
}

function fmtSize(bytes) {
  if (bytes > 1024*1024) return (bytes/1024/1024).toFixed(1)+'MB';
  return (bytes/1024).toFixed(0)+'KB';
}

// ─────────────────────────────────────────────
// Drag-to-reorder
// ─────────────────────────────────────────────
let dragIdx = null;
function dragStart(e, idx) { dragIdx = idx; e.currentTarget.classList.add('dragging'); }
function dragOver(e, idx) { e.preventDefault(); e.currentTarget.classList.add('drag-target'); }
function dragLeave(e) { e.currentTarget.classList.remove('drag-target'); }
function dragDrop(e, idx) {
  e.currentTarget.classList.remove('drag-target');
  if (dragIdx === null || dragIdx === idx) return;
  const moved = clips.splice(dragIdx, 1)[0];
  clips.splice(idx, 0, moved);
  dragIdx = null;
  renderClipList();
}

// ─────────────────────────────────────────────
// Music
// ─────────────────────────────────────────────
const musicDrop = document.getElementById('music-drop');
const musicInput = document.getElementById('music-input');

musicDrop.addEventListener('click', () => musicInput.click());
musicInput.addEventListener('change', e => setMusic(e.target.files[0]));
musicDrop.addEventListener('dragover', e => { e.preventDefault(); musicDrop.classList.add('drag-over'); });
musicDrop.addEventListener('dragleave', () => musicDrop.classList.remove('drag-over'));
musicDrop.addEventListener('drop', e => {
  e.preventDefault(); musicDrop.classList.remove('drag-over');
  setMusic(e.dataTransfer.files[0]);
});

function setMusic(file) {
  if (!file) return;
  musicFile = file;
  musicDrop.querySelector('span').textContent = file.name;
  musicDrop.classList.add('has-file');
}

const hlInput = document.getElementById('s-highlight-color');
const paintSwatch = () => { document.getElementById('hl-swatch').style.background = hlInput.value; };
hlInput.addEventListener('input', paintSwatch);
paintSwatch();

// ─────────────────────────────────────────────
// Render
// ─────────────────────────────────────────────
async function startRender() {
  if (clips.length === 0) {
    alert('Add at least one video clip first.');
    return;
  }

  _jobFinished = false;
  if (_pollInterval) { clearInterval(_pollInterval); _pollInterval = null; }

  const btn = document.getElementById('render-btn');
  btn.disabled = true;
  btn.textContent = 'Uploading clips…';

  // Show progress panel
  document.getElementById('progress-panel').classList.add('visible');
  document.getElementById('output-panel').classList.remove('visible');
  document.getElementById('review-panel').classList.remove('visible');
  document.getElementById('help-card').style.display = 'none';
  clearLog();
  setProgress(0, 'Uploading…');
  setStatus('running');

  try {
    // 1. Upload clips
    const orderedNames = await uploadClips();

    // 2. Upload music (if any)
    let musicName = null;
    if (musicFile) {
      btn.textContent = 'Uploading music…';
      musicName = await uploadMusic();
    }

    // 3. Build config overrides
    const config = buildConfigOverrides();

    // 4. Submit job
    btn.textContent = 'Starting render…';
    const label = clips.map(c => c.name.replace(/\.\w+$/, '')).join(' · ').slice(0, 60);
    const resp = await fetch('/api/render', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        clips: orderedNames,
        session_id: sessionId,
        music: musicName,
        config,
        label,
      })
    });
    const job = await resp.json();
    if (!resp.ok) throw new Error(job.detail || 'Failed to start job');

    currentJobId = job.job_id;
    btn.textContent = 'Rendering…';

    // 5. Connect WebSocket for live updates
    connectWS(job.job_id);

  } catch (err) {
    setStatus('error');
    appendLog(`ERROR: ${err.message}`, 'error');
    btn.disabled = false;
    btn.textContent = 'Render reel';
  }
}

function uploadWithProgress(url, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(e.loaded / e.total);
      }
    };
    xhr.onload = () => {
      try {
        const d = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) resolve(d);
        else reject(new Error(d.detail || `Upload failed (${xhr.status})`));
      } catch { reject(new Error(`Upload failed (${xhr.status})`)); }
    };
    xhr.onerror = () => reject(new Error('Network error during upload'));
    xhr.ontimeout = () => reject(new Error('Upload timed out'));
    xhr.timeout = 600000; // 10 min
    xhr.send(formData);
  });
}

async function uploadClips() {
  // New session for each render so clips never bleed across jobs
  sessionId = crypto.randomUUID();
  const names = [];
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i];

    const fd = new FormData();
    fd.append('file', c.file, c.name);
    fd.append('session_id', sessionId);

    const d = await uploadWithProgress('/api/upload/clip', fd, (frac) => {
      // each clip gets an equal slice of the 0-10% band
      const base = (i / clips.length) * 10;
      const slice = (1 / clips.length) * 10;
      const pct = Math.round(base + slice * frac);
      setProgress(pct, `Uploading ${c.name}… ${Math.round(frac * 100)}%`);
    });
    names.push(d.filename);
  }
  return names;
}

async function uploadMusic() {
  const fd = new FormData();
  fd.append('file', musicFile, musicFile.name);
  fd.append('session_id', sessionId);
  const d = await uploadWithProgress('/api/upload/music', fd, (frac) => {
    setProgress(10, `Uploading music… ${Math.round(frac * 100)}%`);
  });
  return d.filename;
}

function buildConfigOverrides() {
  const handle = document.getElementById('s-handle').value;
  const model = document.getElementById('s-model').value;
  const style = document.getElementById('s-style').value;
  const transition = document.getElementById('s-transition').value;
  const captions = document.getElementById('s-captions').checked;
  const zoom = document.getElementById('s-zoom').checked;
  const watermark = document.getElementById('s-watermark').checked;
  const endcard = document.getElementById('s-endcard').checked;
  const endcardText = document.getElementById('s-endcard-text').value.trim();
  const musicAuto = document.getElementById('s-music-auto').checked;
  const review = document.getElementById('s-review').checked;
  const hlInput = document.getElementById('s-highlight-color');
  const keywords = document.getElementById('s-keywords').value
    .split(',').map(k => k.trim()).filter(Boolean);

  // Only send colour/transition when the user picked one, so the style's own choice wins.
  const highlight = { enabled: true, keywords };
  if (hlInput.value !== hlInput.defaultValue) highlight.color = hlInput.value;

  const overrides = {
    style,
    brand: { handle, end_card: endcardText ? { enabled: endcard, text: endcardText } : { enabled: endcard } },
    captions: { enabled: captions, model, highlight },
    music: { enabled: musicAuto },
    sfx: { enabled: document.getElementById('s-sfx').checked },
    review: { enabled: review,
              hook_title: review && document.getElementById('s-hook-title').checked,
              broll: review && document.getElementById('s-broll').checked },
    zoom: { enabled: zoom },
    watermark: { enabled: watermark },
    output: { fit: document.getElementById('s-fit').value,
              extra_formats: [...document.querySelectorAll('input[name=fmt]:checked')].map(c => c.value) }
  };
  if (transition) overrides.transitions = { type: transition };
  return overrides;
}

// ─────────────────────────────────────────────
// WebSocket
// ─────────────────────────────────────────────
function connectWS(jobId) {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/api/ws/${jobId}`);

  ws.onmessage = (e) => {
    const data = JSON.parse(e.data);
    handleUpdate(data);
  };

  ws.onerror = () => {
    appendLog('WebSocket error — polling for status…', 'error');
    startPolling(jobId);
  };

  ws.onclose = () => {
    // Always fall back to polling on close — the job may still be running
    if (!_jobFinished) startPolling(jobId);
  };
}

let _pollInterval = null;
let _jobFinished = false;

function startPolling(jobId) {
  if (_pollInterval) return; // already polling
  _pollInterval = setInterval(async () => {
    try {
      const r = await fetch(`/api/jobs/${jobId}`);
      const data = await r.json();
      handleUpdate(data);
      if (data.status === 'done' || data.status === 'error') {
        clearInterval(_pollInterval);
        _pollInterval = null;
      }
    } catch(e) { /* network error — keep polling */ }
  }, 1500);
}

function handleUpdate(data) {
  if (!data || !data.status) return;

  setProgress(data.progress || 0, data.stage || '');
  setStatus(data.status);

  // Append only new log lines (server sends full log, we track count)
  if (data.log && data.log.length) {
    const box = document.getElementById('log-box');
    const lastCount = parseInt(box.dataset.count || '0');
    data.log.slice(lastCount).forEach(line => appendLog(line));
    box.dataset.count = data.log.length;
  }

  if (data.status === 'done') {
    _jobFinished = true;
    if (data.output) {
      onRenderDone(data.output);
      showReview(data);
      showExtras(data.extra_outputs || {});
    } else {
      appendLog('Render complete but output path missing.', 'error');
    }
    const btn = document.getElementById('render-btn');
    btn.disabled = false;
    btn.textContent = 'Render another';
  }

  if (data.status === 'error') {
    _jobFinished = true;
    if (data.error) appendLog(data.error, 'error');
    const btn = document.getElementById('render-btn');
    btn.disabled = false;
    btn.textContent = 'Render reel';
  }
}

// ─────────────────────────────────────────────
// UI helpers
// ─────────────────────────────────────────────
function setProgress(pct, stage) {
  document.getElementById('progress-fill').style.width = pct + '%';
  document.getElementById('progress-pct').textContent = pct + '%';
  if (stage) document.getElementById('stage-label').textContent = stage;
}

function setStatus(s) {
  const labels = { running: 'Rendering', done: 'Done', error: 'Failed', pending: 'Queued' };
  document.getElementById('status-pill').className = 'pill ' + s;
  document.getElementById('status-text').textContent = labels[s] || s;
}

function appendLog(line, type) {
  // Lines carry rich-console markup like [step]…[/step]; use it for colour, then strip it.
  if (!type && /\[(success)\]/.test(line)) type = 'success';
  if (!type && /\[(error)\]/.test(line)) type = 'error';
  const box = document.getElementById('log-box');
  const div = document.createElement('div');
  div.className = 'log-line' + (type ? ' log-'+type : '');
  div.textContent = line.replace(/\[\/?[a-z ]+\]/g, '');
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  if (type === 'error') document.getElementById('log-details').open = true;
}

function clearLog() {
  const box = document.getElementById('log-box');
  box.innerHTML = '';
  box.dataset.count = '0';
}

function onRenderDone(outputPath) {
  const panel = document.getElementById('output-panel');
  const video = document.getElementById('output-video');
  const dlBtn = document.getElementById('download-btn');

  // Extract just filename for URL
  const fname = outputPath.split('/').pop();
  const videoUrl = `/api/output/${fname}`;

  video.src = videoUrl;
  dlBtn.href = videoUrl;
  dlBtn.download = fname;
  panel.classList.add('visible');

  const btn = document.getElementById('render-btn');
  btn.disabled = false;
  btn.textContent = 'Render another';
  setProgress(100, 'Done');
}

function showReview(data) {
  const panel = document.getElementById('review-panel');
  const rv = data.review;
  if (!rv) { panel.classList.remove('visible'); return; }
  const r = rv.review, checks = (rv.check && rv.check.issues) || [];
  const score = document.getElementById('rv-score');
  if (r) {
    score.textContent = `Hook ${r.hook_score}/10`;
    score.className = 'score ' + (r.hook_score >= 8 ? 'good' : r.hook_score >= 5 ? 'ok' : '');
  } else { score.textContent = ''; score.className = 'score'; }
  document.getElementById('rv-feedback').textContent =
    r ? r.hook_feedback : (rv.error ? `Claude's review was skipped: ${rv.error}` : '');
  document.getElementById('rv-opener').textContent = r ? r.stronger_opener : '';
  document.getElementById('rv-opener-wrap').style.display = r && r.stronger_opener ? '' : 'none';
  const notes = document.getElementById('rv-notes');
  notes.replaceChildren();
  for (const n of [...checks, ...((r && r.pacing_notes) || [])]) {
    const li = document.createElement('li'); li.textContent = n; notes.appendChild(li);
  }
  if (r && r.best_opening_clip > 1) {
    const li = document.createElement('li');
    li.textContent = `Clip ${r.best_opening_clip} might make a stronger opener.`;
    notes.appendChild(li);
  }
  document.getElementById('rv-notes-wrap').style.display = notes.children.length ? '' : 'none';
  document.getElementById('rv-caption').value = data.caption || '';
  document.getElementById('rv-caption-wrap').style.display = data.caption ? '' : 'none';
  panel.classList.add('visible');
}

function showExtras(extras) {
  const box = document.getElementById('extra-dl');
  box.replaceChildren();
  for (const [fmt, name] of Object.entries(extras)) {
    const a = document.createElement('a');
    a.className = 'btn'; a.href = `/api/output/${encodeURIComponent(name)}`; a.download = name;
    a.textContent = `Download ${fmt}`;
    box.appendChild(a);
  }
}

function copyCaption() {
  const text = document.getElementById('rv-caption').value;
  navigator.clipboard.writeText(text).then(() => {
    const b = document.getElementById('rv-copy');
    b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy caption', 1500);
  });
}

function resetUI() {
  clips = [];
  musicFile = null;
  currentJobId = null;
  if (ws) { ws.close(); ws = null; }
  renderClipList();
  document.getElementById('output-panel').classList.remove('visible');
  document.getElementById('review-panel').classList.remove('visible');
  document.getElementById('progress-panel').classList.remove('visible');
  document.getElementById('help-card').style.display = '';
  document.getElementById('render-btn').disabled = false;
  document.getElementById('render-btn').textContent = 'Render reel';
  document.querySelector('#music-drop span').textContent = 'Drop an MP3 or WAV, or click to browse';
  document.getElementById('music-drop').classList.remove('has-file');
}
</script>
</body>
</html>
"""


@app.get("/render", response_class=HTMLResponse)
async def render_page(request: Request) -> HTMLResponse:
    _require_user_page(request)
    return _app_page(UI_HTML, "render")


# ---------------------------------------------------------------------------
# Google OAuth routes
# ---------------------------------------------------------------------------

LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Sign in · Reel Editor</title>
<!--HEAD-->
<style>
  body { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); min-height: 100vh; }
  .showcase {
    position: relative; overflow: hidden; padding: 40px 48px; color: #fff;
    display: flex; flex-direction: column; justify-content: space-between;
    background: radial-gradient(120% 90% at 0% 0%, #ff8a3d 0%, transparent 55%),
                radial-gradient(100% 80% at 100% 100%, #ffb020 0%, transparent 50%),
                linear-gradient(150deg, #f2542d, #d63c1a);
  }
  .showcase .brand { color: #fff; }
  .showcase .brand-mark { background: rgba(255, 255, 255, 0.2); box-shadow: none; }
  .pitch { position: relative; z-index: 1; }
  .pitch h1 { font-family: var(--font-display); font-size: clamp(30px, 3.4vw, 44px); line-height: 1.08;
              letter-spacing: -0.03em; margin-bottom: 14px; max-width: 16ch; }
  .pitch p { font-size: 16px; opacity: 0.9; max-width: 42ch; line-height: 1.55; }
  .points { list-style: none; display: grid; gap: 10px; margin-top: 26px; }
  .points li { display: flex; gap: 10px; align-items: center; font-size: 14.5px; font-weight: 500; }
  .points li span { width: 24px; height: 24px; border-radius: 50%; background: rgba(255, 255, 255, 0.2);
                    display: grid; place-items: center; flex-shrink: 0; }
  .phones { position: absolute; right: -50px; bottom: -150px; display: flex; gap: 18px; transform: rotate(-8deg); pointer-events: none; opacity: 0.95; }
  .phone { width: 140px; aspect-ratio: 9/19; border-radius: 26px; background: #1a1714; padding: 6px;
           box-shadow: 0 30px 60px rgba(80, 20, 0, 0.35); }
  .phone:nth-child(2) { transform: translateY(-50px); }
  .screen { width: 100%; height: 100%; border-radius: 21px; overflow: hidden; position: relative; }
  .s1 { background: linear-gradient(180deg, #7dd3fc, #fde68a 60%, #fb923c); }
  .s2 { background: linear-gradient(180deg, #fbcfe8, #c4b5fd 55%, #312e81); }
  .screen .cap { position: absolute; left: 10px; right: 10px; bottom: 26px; text-align: center; font-weight: 800;
                 font-size: 13px; color: #fff; text-shadow: 0 2px 6px rgba(0, 0, 0, 0.45); }
  .screen .cap b { color: #ffd400; }
  .screen .bar { position: absolute; left: 10px; right: 10px; bottom: 12px; height: 3px; border-radius: 3px; background: rgba(255, 255, 255, 0.35); }
  .screen .bar i { display: block; height: 100%; width: 40%; border-radius: 3px; background: #fff; animation: play 6s linear infinite; }
  @keyframes play { from { width: 0; } to { width: 100%; } }
  .foot { font-size: 12.5px; opacity: 0.8; position: relative; }

  .panel { display: grid; place-items: center; padding: 40px 24px; }
  .signin { width: 100%; max-width: 380px; }
  .signin h2 { font-family: var(--font-display); font-size: 28px; letter-spacing: -0.02em; margin-bottom: 6px; }
  .signin > p { color: var(--muted); margin-bottom: 28px; font-size: 15px; }
  .signin-btn {
    display: flex; align-items: center; justify-content: center; gap: 12px; width: 100%;
    padding: 14px 20px; border-radius: 12px; border: 1px solid var(--border2); background: var(--surface);
    color: var(--text); font-size: 15px; font-weight: 600; text-decoration: none; box-shadow: var(--shadow);
    transition: box-shadow 0.15s, transform 0.15s, border-color 0.15s;
  }
  .signin-btn:hover { border-color: var(--text2); box-shadow: var(--shadow-lg); transform: translateY(-1px); }
  .fine { font-size: 12.5px; color: var(--muted); margin-top: 18px; line-height: 1.6; }
  .fine a { color: var(--text2); }
  .back { display: inline-flex; gap: 6px; align-items: center; margin-top: 32px; font-size: 13.5px; font-weight: 600;
          color: var(--muted); text-decoration: none; }
  .back:hover { color: var(--text); }
  .not-configured { font-size: 13px; color: var(--muted); padding: 14px; border: 1px dashed var(--border2); border-radius: 12px; line-height: 1.6; }
  .not-configured code { font-family: var(--mono); font-size: 12px; background: var(--surface2); padding: 1px 5px; border-radius: 5px; }

  @media (max-width: 860px) {
    body { grid-template-columns: 1fr; }
    .showcase { padding: 28px 24px 36px; min-height: auto; }
    .phones, .foot { display: none; }
    .pitch { margin-top: 28px; }
    .points { display: none; }
  }
</style>
</head>
<body>
<section class="showcase">
  <a class="brand" href="/">{brand_mark}<span class="brand-name">Reel Editor</span></a>
  <div class="pitch">
    <h1>Your clips in. A finished reel out.</h1>
    <p>Captions, cuts on the beat, the best shots of the trip, all done for you. You just press render.</p>
    <ul class="points">
      <li><span>✓</span>Word-by-word captions for talking-head clips</li>
      <li><span>✓</span>Trip reels where Claude picks the best moments</li>
      <li><span>✓</span>Publish to Instagram and YouTube in one click</li>
    </ul>
  </div>
  <div class="phones" aria-hidden="true">
    <div class="phone"><div class="screen s1"><div class="cap">Day one in <b>Goa</b></div><div class="bar"><i></i></div></div></div>
    <div class="phone"><div class="screen s2"><div class="cap">Ship <b>every</b> day</div><div class="bar"><i style="animation-delay:-2s"></i></div></div></div>
  </div>
  <div class="foot">Free while in beta</div>
</section>

<main class="panel">
  <div class="signin">
    <h2>Welcome</h2>
    <p>Sign in to make your next reel.</p>
    {body}
    <p class="fine">By continuing you agree to the <a href="/terms.html">Terms</a> and
      <a href="/privacy.html">Privacy Policy</a>. We only use your Google name, email and photo.</p>
    <a class="back" href="/">← Back to home</a>
  </div>
</main>
</body>
</html>"""

_GOOGLE_G = """<svg width="20" height="20" viewBox="0 0 48 48" aria-hidden="true">
    <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
    <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
    <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
    <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.18 1.48-4.97 2.31-8.16 2.31-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
  </svg>"""

_NOT_CONFIGURED = """<div class="not-configured">
  Google sign-in isn't set up yet. Set <code>GOOGLE_CLIENT_ID</code> and
  <code>GOOGLE_CLIENT_SECRET</code>, then restart the server.
</div>"""


def _safe_next(url: str | None) -> str:
    """A same-site path to return to after sign-in; anything else (//host, \\host, URLs) goes to the app."""
    if not url or not url.startswith("/") or url.startswith(("//", "/\\")) or url == "/":
        return "/render"
    return url


@app.get("/auth/login", response_class=HTMLResponse)
async def login_page(request: Request) -> HTMLResponse:
    next_url = _safe_next(request.query_params.get("next"))
    if _get_user(request):
        return RedirectResponse(next_url)  # type: ignore[return-value]
    if _google_configured():
        from html import escape
        from urllib.parse import urlencode

        href = escape("/auth/google?" + urlencode({"next": next_url}))
        body = f'<a class="signin-btn" href="{href}">{_GOOGLE_G}Continue with Google</a>'
    else:
        body = _NOT_CONFIGURED
    html = LOGIN_HTML.replace("<!--HEAD-->", _HEAD, 1).replace("{brand_mark}", BRAND_MARK, 1)
    return HTMLResponse(html.replace("{body}", body, 1))


@app.get("/auth/google")
async def google_login(request: Request) -> RedirectResponse:
    if not _google_configured():
        raise HTTPException(status_code=503, detail="Google OAuth not configured")
    next_url = _safe_next(request.query_params.get("next"))
    state = secrets.token_urlsafe(16) + "|" + next_url
    request.session["oauth_state"] = state
    redirect_uri = _app_base(request) + "/auth/google/callback"
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "offline",
        "prompt": "select_account",
    }
    from urllib.parse import urlencode
    return RedirectResponse(f"{_GOOGLE_AUTH_URL}?{urlencode(params)}")


@app.get("/auth/google/callback")
async def google_callback(request: Request) -> RedirectResponse:
    state = request.query_params.get("state", "")
    saved_state = request.session.pop("oauth_state", "")
    # The state must be the one this browser was given, or a third party could sign it in.
    if not state or not secrets.compare_digest(state.encode(), saved_state.encode()):
        return RedirectResponse("/auth/login")
    next_url = _safe_next(state.split("|", 1)[1] if "|" in state else None)

    code = request.query_params.get("code")
    if not code:
        raise HTTPException(status_code=400, detail="Missing auth code")

    redirect_uri = _app_base(request) + "/auth/google/callback"

    async with httpx.AsyncClient() as client:
        token_resp = await client.post(_GOOGLE_TOKEN_URL, data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        })
        if token_resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Token exchange failed")
        tokens = token_resp.json()
        access_token = tokens.get("access_token")

        user_resp = await client.get(_GOOGLE_USERINFO_URL,
                                     headers={"Authorization": f"Bearer {access_token}"})
        if user_resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Userinfo fetch failed")
        user_info = user_resp.json()

    request.session["user"] = {
        "sub": user_info["sub"],
        "email": user_info.get("email", ""),
        "name": user_info.get("name", ""),
        "picture": user_info.get("picture", ""),
    }
    _ensure_user_dirs(user_info["sub"])
    _credits.touch(_ledger(), _credit_key(request.session["user"]), user_info.get("name", ""))
    return RedirectResponse(next_url)


@app.get("/auth/logout")
async def logout(request: Request) -> RedirectResponse:
    request.session.clear()
    return RedirectResponse("/auth/login")


@app.get("/api/me")
async def me(request: Request) -> dict[str, Any]:
    user = _require_user(request)
    if not _credits.is_admin(str(user.get("email", ""))):
        _credits.touch(_ledger(), _credit_key(user), str(user.get("name", "")))
    return {"email": user.get("email", ""), "name": user.get("name", ""),
            "picture": user.get("picture", ""), "credits_left": _credits_left(user),
            "is_admin": _credits.is_admin(str(user.get("email", "")))}


# ---------------------------------------------------------------------------
# Upload endpoints
# ---------------------------------------------------------------------------


@app.post("/api/upload/clip")
async def upload_clip(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form(""),
) -> dict[str, str]:
    """Upload a clip into a session-scoped directory to preserve order."""
    user = _require_user(request)
    uid = user["sub"]
    sid = session_id or "default"
    session_dir = user_uploads(uid) / sid / "clips"
    session_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename or "clip.mp4").name
    dest = session_dir / safe_name

    async with aiofiles.open(dest, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            await f.write(chunk)

    return {"filename": safe_name, "session_id": sid}


@app.post("/api/upload/music")
async def upload_music(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form(""),
) -> dict[str, str]:
    user = _require_user(request)
    uid = user["sub"]
    sid = Path(session_id or "default").name
    music_dir = user_uploads(uid) / sid / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename or "music.mp3").name
    dest = music_dir / safe_name

    async with aiofiles.open(dest, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            await f.write(chunk)

    return {"filename": safe_name}


# ---------------------------------------------------------------------------
# Render job endpoint
# ---------------------------------------------------------------------------


from pydantic import BaseModel


class RenderPayload(BaseModel):
    clips: list[str]        # ordered list of filenames as uploaded
    session_id: str = "default"
    music: str | None = None
    config: dict[str, Any] = {}
    label: str = ""         # optional human label shown in library
    # Shortcuts that win over the same keys in `config` (None = leave config as is).
    captions: bool | None = None    # captions.enabled
    end_card: bool | None = None    # brand.end_card.enabled
    auto_music: bool | None = None  # music.enabled: library/generated bed when no song uploaded
    review: bool | None = None      # review.enabled: Claude's hook check and post caption
    hook_title: bool | None = None  # review.hook_title: Claude's hook line on screen
    broll: bool | None = None       # review.broll: Pexels cutaways
    sfx: bool | None = None         # sfx.enabled: synthesized sound accents
    formats: list[str] | None = None  # output.extra_formats: "4:5", "1:1"

    def overrides(self) -> dict[str, Any]:
        """`config` with the top-level shortcuts folded in."""
        cfg = json.loads(json.dumps(self.config))  # deep copy
        if self.captions is not None:
            cfg.setdefault("captions", {})["enabled"] = self.captions
        if self.end_card is not None:
            cfg.setdefault("brand", {}).setdefault("end_card", {})["enabled"] = self.end_card
        if self.auto_music is not None:
            cfg.setdefault("music", {})["enabled"] = self.auto_music
        if self.sfx is not None:
            cfg.setdefault("sfx", {})["enabled"] = self.sfx
        if self.formats is not None:
            cfg.setdefault("output", {})["extra_formats"] = self.formats
        for key in ("review", "hook_title", "broll"):
            value = getattr(self, key)
            if value is not None:
                cfg.setdefault("review", {})["enabled" if key == "review" else key] = value
        return cfg


@app.post("/api/render")
async def start_render(request: Request, payload: RenderPayload) -> dict[str, str]:
    user = _require_user(request)
    uid = user["sub"]
    _ensure_user_dirs(uid)

    sid = payload.session_id or "default"
    clips_dir = user_uploads(uid) / sid / "clips"

    if not clips_dir.exists():
        raise HTTPException(status_code=400, detail="No clips uploaded for this session")

    # Build ordered clip paths exactly as the client specified
    ordered_clips = []
    for name in payload.clips:
        p = clips_dir / name
        if p.exists():
            ordered_clips.append(p)

    if not ordered_clips:
        raise HTTPException(status_code=400, detail="None of the specified clips were found")
    _need_credit(user)

    jid = _new_job()
    _update_job(
        jid,
        label=payload.label or f"Reel {jid[:6]}",
        clip_names=[p.name for p in ordered_clips],
        user_id=uid,
    )

    output_path = user_outputs(uid) / f"reel_{jid[:8]}.mp4"

    music_path: Path | None = None
    if payload.music:
        music_path = user_uploads(uid) / sid / "music" / payload.music

    staging_dir = user_uploads(uid) / sid / f"stage_{jid[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(ordered_clips):
        dst = staging_dir / f"{i+1:03d}_{src.name}"
        if not dst.exists():
            import shutil as _sh
            _sh.copy2(src, dst)

    _start_charged(user, jid, _run_pipeline_thread,
                   (jid, staging_dir, output_path, payload.overrides(), music_path, BASE_DIR))

    return {"job_id": jid}


# ---------------------------------------------------------------------------
# Job status + WebSocket
# ---------------------------------------------------------------------------


@app.get("/api/jobs")
async def list_jobs(request: Request) -> list[dict[str, Any]]:
    uid = _require_user(request)["sub"]
    with _job_lock:
        return [j for j in _jobs.values() if j.get("user_id") == uid]


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str, request: Request) -> dict[str, Any]:
    uid = _require_user(request)["sub"]
    try:
        job = _get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("user_id") != uid:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.websocket("/api/ws/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    user = websocket.session.get("user") or {}
    with _job_lock:
        owner = _jobs.get(job_id, {}).get("user_id")
    if not user or owner != user.get("sub"):
        await websocket.send_text(json.dumps({"error": "Job not found"}))
        await websocket.close()
        return
    try:
        last_log_count = 0
        while True:
            try:
                job = _get_job(job_id)
            except KeyError:
                await websocket.send_text(json.dumps({"error": "Job not found"}))
                break

            # Only send new log lines to avoid resending everything
            new_logs = job["log"][last_log_count:]
            last_log_count = len(job["log"])
            update = {**job, "log": new_logs}
            await websocket.send_text(json.dumps(update))

            if job["status"] in ("done", "error"):
                # Send full log one last time then close
                await asyncio.sleep(0.2)
                final = _get_job(job_id)
                await websocket.send_text(json.dumps(final))
                break

            await asyncio.sleep(0.8)

    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------------------
# Serve output video
# ---------------------------------------------------------------------------


@app.get("/api/output/{filename}")
async def serve_output(filename: str, request: Request) -> Response:
    user = _require_user(request)
    path = user_outputs(user["sub"]) / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Output not found")

    # Use nginx X-Accel-Redirect for efficient static file serving.
    # FastAPI handles auth; nginx serves the actual bytes (zero-copy, sendfile).
    # Falls back to Python streaming if X-Accel is not available (local dev).
    uid = user["sub"]
    internal_path = f"/_internal_output/{uid}/reels/{filename}"

    # Check if we're behind nginx (X-Accel-capable)
    if request.headers.get("x-forwarded-for") or request.headers.get("x-forwarded-proto"):
        return Response(
            status_code=200,
            headers={
                "X-Accel-Redirect": internal_path,
                "Content-Type": "video/mp4",
                "Accept-Ranges": "bytes",
            },
        )

    # Fallback for local dev (no nginx): serve directly via Python
    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header:
        try:
            range_val = range_header.strip().replace("bytes=", "")
            start_str, _, end_str = range_val.partition("-")
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else file_size - 1
        except ValueError:
            raise HTTPException(status_code=416, detail="Invalid range")

        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            raise HTTPException(status_code=416, detail="Range not satisfiable")

        chunk_size = end - start + 1

        def iterfile():
            with open(path, "rb") as f:
                f.seek(start)
                remaining = chunk_size
                while remaining:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            iterfile(),
            status_code=206,
            media_type="video/mp4",
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_size),
            },
        )

    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
    )


# ---------------------------------------------------------------------------
# Temporary signed public URLs (for Instagram/external access)
# ---------------------------------------------------------------------------

_SHARE_TOKEN_EXPIRY = 600  # 10 minutes


def _sign_share_token(uid: str, filename: str, expires: int) -> str:
    """Create an HMAC-signed token for temporary public video access."""
    msg = f"{uid}:{filename}:{expires}"
    sig = hmac.new(_get_session_secret().encode(), msg.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{expires}.{sig}"


def _verify_share_token(uid: str, filename: str, token: str) -> bool:
    """Verify an HMAC-signed share token and check expiry."""
    try:
        parts = token.split(".", 1)
        if len(parts) != 2:
            return False
        expires = int(parts[0])
        if time.time() > expires:
            return False
        expected = _sign_share_token(uid, filename, expires)
        return hmac.compare_digest(token, expected)
    except (ValueError, TypeError):
        return False


@app.get("/api/output/public/{uid}/{filename}")
async def serve_output_public(uid: str, filename: str, token: str = "") -> Response:
    """Serve a video file without auth, validated by a signed token.
    Used by Instagram/external services that need to download the video."""
    if not token or not _verify_share_token(uid, filename, token):
        raise HTTPException(status_code=403, detail="Invalid or expired share link")

    if not filename.startswith("reel_") or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    path = user_outputs(uid) / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Output not found")

    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Content-Length": str(path.stat().st_size)},
    )


@app.delete("/api/output/{filename}")
async def delete_output(filename: str, request: Request) -> dict[str, str]:
    user = _require_user(request)
    if not filename.startswith("reel_") or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = user_outputs(user["sub"]) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    path.unlink()
    for side in (f"{path.stem}_review.json", f"{path.stem}_caption.txt",
                 f"{path.stem}_script.json", f"{path.stem}_credits.txt",
                 f"{path.stem}_4x5.mp4", f"{path.stem}_1x1.mp4"):
        (path.parent / side).unlink(missing_ok=True)
    return {"deleted": filename}


# ---------------------------------------------------------------------------
# Settings API (OAuth-only — no manual token entry)
# ---------------------------------------------------------------------------


@app.get("/api/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    user = _require_user(request)
    uid = user["sub"]
    s = _load_settings(uid)
    return {
        "ig_connected": bool(s.get("ig_access_token") and s.get("ig_user_id")),
        "ig_username": s.get("ig_username", ""),
        "yt_connected": user_yt_token(uid).exists(),
        "yt_channel": _load_settings(uid).get("yt_channel", ""),
        "ig_available": bool(FACEBOOK_APP_ID and FACEBOOK_APP_SECRET),
        "yt_available": bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET),
    }


# ---------------------------------------------------------------------------
# YouTube OAuth (reuses server's GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET)
# ---------------------------------------------------------------------------

_YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
               "https://www.googleapis.com/auth/youtube.readonly"]


@app.get("/api/auth/youtube")
async def youtube_auth_start(request: Request) -> RedirectResponse:
    user = _require_user(request)
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="YouTube OAuth not configured on server")
    from urllib.parse import urlencode
    redirect_uri = _app_base(request) + "/api/auth/youtube/callback"
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(_YT_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": user["sub"],
    }
    return RedirectResponse(f"{_GOOGLE_AUTH_URL}?{urlencode(params)}")


@app.get("/api/auth/youtube/callback")
async def youtube_auth_callback(request: Request) -> HTMLResponse:
    uid = request.query_params.get("state", "")
    code = request.query_params.get("code", "")
    if not uid or not code:
        raise HTTPException(status_code=400, detail="Missing state or code")
    redirect_uri = _app_base(request) + "/api/auth/youtube/callback"
    async with httpx.AsyncClient() as client:
        r = await client.post(_GOOGLE_TOKEN_URL, data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        })
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Token exchange failed: {r.text}")
        tokens = r.json()
        # Fetch channel name
        ch_r = await client.get(
            "https://www.googleapis.com/youtube/v3/channels",
            params={"part": "snippet", "mine": "true"},
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        channel_name = ""
        if ch_r.status_code == 200:
            items = ch_r.json().get("items", [])
            if items:
                channel_name = items[0]["snippet"]["title"]

    _ensure_user_dirs(uid)
    user_yt_token(uid).write_text(json.dumps({
        "token": tokens["access_token"],
        "refresh_token": tokens.get("refresh_token", ""),
        "token_uri": _GOOGLE_TOKEN_URL,
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "scopes": _YT_SCOPES,
    }))
    s = _load_settings(uid)
    s["yt_channel"] = channel_name
    _save_settings(uid, s)
    return HTMLResponse("<script>window.close();opener&&opener.location.reload();</script>"
                        f"<p>YouTube connected ({channel_name}). You can close this tab.</p>")


@app.delete("/api/auth/youtube")
async def youtube_revoke(request: Request) -> dict[str, str]:
    user = _require_user(request)
    uid = user["sub"]
    t = user_yt_token(uid)
    if t.exists():
        t.unlink()
    s = _load_settings(uid)
    s.pop("yt_channel", None)
    _save_settings(uid, s)
    return {"status": "revoked"}


# ---------------------------------------------------------------------------
# Instagram OAuth (via Facebook Login)
# ---------------------------------------------------------------------------

_IG_SCOPES = "instagram_business_basic,instagram_business_content_publish,instagram_business_manage_comments,pages_show_list"


@app.get("/api/auth/instagram")
async def instagram_auth_start(request: Request) -> RedirectResponse:
    user = _require_user(request)
    if not FACEBOOK_APP_ID or not FACEBOOK_APP_SECRET:
        raise HTTPException(status_code=503, detail="Instagram OAuth not configured on server")
    from urllib.parse import urlencode
    redirect_uri = _app_base(request) + "/api/auth/instagram/callback"
    params = {
        "client_id": FACEBOOK_APP_ID,
        "redirect_uri": redirect_uri,
        "scope": _IG_SCOPES,
        "response_type": "code",
        "state": user["sub"],
    }
    return RedirectResponse(f"{_FB_AUTH_URL}?{urlencode(params)}")


@app.get("/api/auth/instagram/callback")
async def instagram_auth_callback(request: Request) -> HTMLResponse:
    uid = request.query_params.get("state", "")
    code = request.query_params.get("code", "")
    if not uid or not code:
        raise HTTPException(status_code=400, detail="Missing state or code")
    redirect_uri = _app_base(request) + "/api/auth/instagram/callback"
    base = "https://graph.facebook.com/v21.0"

    async with httpx.AsyncClient(timeout=30) as client:
        # Exchange code for short-lived token
        r = await client.get(f"{base}/oauth/access_token", params={
            "client_id": FACEBOOK_APP_ID,
            "client_secret": FACEBOOK_APP_SECRET,
            "redirect_uri": redirect_uri,
            "code": code,
        })
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"FB token exchange failed: {r.text}")
        short_token = r.json().get("access_token", "")

        # Exchange for long-lived token (60 days)
        ll = await client.get(f"{base}/oauth/access_token", params={
            "grant_type": "fb_exchange_token",
            "client_id": FACEBOOK_APP_ID,
            "client_secret": FACEBOOK_APP_SECRET,
            "fb_exchange_token": short_token,
        })
        long_token = ll.json().get("access_token", short_token) if ll.status_code == 200 else short_token

        # Get connected Instagram Professional account
        pages_r = await client.get(f"{base}/me/accounts", params={
            "fields": "instagram_business_account,name",
            "access_token": long_token,
        })
        ig_user_id = ""
        ig_username = ""
        if pages_r.status_code == 200:
            for page in pages_r.json().get("data", []):
                iba = page.get("instagram_business_account", {})
                if iba.get("id"):
                    ig_user_id = iba["id"]
                    # Get username
                    ig_r = await client.get(f"{base}/{ig_user_id}", params={
                        "fields": "username",
                        "access_token": long_token,
                    })
                    if ig_r.status_code == 200:
                        ig_username = ig_r.json().get("username", ig_user_id)
                    break

        if not ig_user_id:
            return HTMLResponse(
                "<script>window.close();</script>"
                "<p style='color:red'>No Instagram Professional account found linked to your Facebook pages. "
                "Make sure your Instagram account is set to Creator or Business and linked to a Facebook Page.</p>"
            )

    _ensure_user_dirs(uid)
    s = _load_settings(uid)
    s["ig_access_token"] = long_token
    s["ig_user_id"] = ig_user_id
    s["ig_username"] = ig_username
    _save_settings(uid, s)
    return HTMLResponse("<script>window.close();opener&&opener.location.reload();</script>"
                        f"<p>Instagram connected (@{ig_username}). You can close this tab.</p>")


@app.post("/api/auth/instagram/manual")
async def instagram_manual_token(request: Request) -> dict[str, Any]:
    """Accept a manually-generated Instagram API token from developers.facebook.com."""
    user = _require_user(request)
    uid = user["sub"]
    body = await request.json()
    access_token = body.get("access_token", "").strip()
    ig_user_id = body.get("ig_user_id", "").strip()

    if not access_token:
        raise HTTPException(status_code=400, detail="access_token is required")

    base = "https://graph.facebook.com/v21.0"
    ig_username = ""

    async with httpx.AsyncClient(timeout=30) as client:
        if not ig_user_id:
            # Try to discover the IG user ID from the token
            # First try: direct /me call (works for IG Business tokens)
            me_r = await client.get(f"{base}/me", params={
                "fields": "id,username,name,account_type",
                "access_token": access_token,
            })
            if me_r.status_code == 200:
                me_data = me_r.json()
                # If this is an Instagram-scoped token, it returns the IG user directly
                if me_data.get("username"):
                    ig_user_id = me_data["id"]
                    ig_username = me_data.get("username", ig_user_id)

            if not ig_user_id:
                # Fallback: look through Facebook pages for linked IG account
                pages_r = await client.get(f"{base}/me/accounts", params={
                    "fields": "instagram_business_account,name",
                    "access_token": access_token,
                })
                if pages_r.status_code == 200:
                    for page in pages_r.json().get("data", []):
                        iba = page.get("instagram_business_account", {})
                        if iba.get("id"):
                            ig_user_id = iba["id"]
                            ig_r = await client.get(f"{base}/{ig_user_id}", params={
                                "fields": "username",
                                "access_token": access_token,
                            })
                            if ig_r.status_code == 200:
                                ig_username = ig_r.json().get("username", ig_user_id)
                            break

        if not ig_user_id:
            raise HTTPException(
                status_code=400,
                detail="Could not find an Instagram Business account with this token. "
                       "Please also provide ig_user_id, or ensure the token has the right permissions.",
            )

        # If we have ig_user_id but not username yet, fetch it
        if not ig_username:
            ig_r = await client.get(f"{base}/{ig_user_id}", params={
                "fields": "username",
                "access_token": access_token,
            })
            if ig_r.status_code == 200:
                ig_username = ig_r.json().get("username", ig_user_id)
            else:
                ig_username = ig_user_id

    _ensure_user_dirs(uid)
    s = _load_settings(uid)
    s["ig_access_token"] = access_token
    s["ig_user_id"] = ig_user_id
    s["ig_username"] = ig_username
    _save_settings(uid, s)
    return {"status": "connected", "ig_username": ig_username, "ig_user_id": ig_user_id}


@app.delete("/api/auth/instagram")
async def instagram_revoke(request: Request) -> dict[str, str]:
    user = _require_user(request)
    uid = user["sub"]
    s = _load_settings(uid)
    s.pop("ig_access_token", None)
    s.pop("ig_user_id", None)
    s.pop("ig_username", None)
    _save_settings(uid, s)
    return {"status": "revoked"}


# ---------------------------------------------------------------------------
# Publish API
# ---------------------------------------------------------------------------


@app.post("/api/publish/instagram")
async def publish_instagram(request: Request) -> dict[str, Any]:
    user = _require_user(request)
    uid = user["sub"]
    body = await request.json()
    filename: str = body.get("filename", "")
    caption: str = body.get("caption", "")
    s = _load_settings(uid)

    ig_user_id = s.get("ig_user_id", "").strip()
    access_token = s.get("ig_access_token", "").strip()
    public_base = PUBLIC_URL or _app_base(request)

    if not ig_user_id or not access_token:
        raise HTTPException(status_code=400, detail="Connect Instagram in Settings first")

    if not filename.startswith("reel_") or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not (user_outputs(uid) / filename).exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Generate a signed temporary public URL so Instagram can download the video
    expires = int(time.time()) + _SHARE_TOKEN_EXPIRY
    token = _sign_share_token(uid, filename, expires)
    video_url = f"{public_base}/api/output/public/{uid}/{filename}?token={token}"
    base = "https://graph.facebook.com/v21.0"

    async with httpx.AsyncClient(timeout=60) as client:
        # Step 1: create container
        r = await client.post(f"{base}/{ig_user_id}/media", data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
            "share_to_feed": "true",
            "access_token": access_token,
        })
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"IG container create failed: {r.text}")
        container_id = r.json().get("id")

        # Step 2: poll until ready
        for _ in range(30):
            await asyncio.sleep(5)
            s2 = await client.get(f"{base}/{container_id}", params={
                "fields": "status_code,status",
                "access_token": access_token,
            })
            status = s2.json().get("status_code", "")
            if status == "FINISHED":
                break
            if status in ("ERROR", "EXPIRED"):
                raise HTTPException(status_code=502, detail=f"IG video processing failed: {s2.text}")

        # Step 3: publish
        r2 = await client.post(f"{base}/{ig_user_id}/media_publish", data={
            "creation_id": container_id,
            "access_token": access_token,
        })
        if r2.status_code != 200:
            raise HTTPException(status_code=502, detail=f"IG publish failed: {r2.text}")

        media_id = r2.json().get("id")
        return {"status": "published", "media_id": media_id, "platform": "instagram"}


@app.post("/api/publish/youtube")
async def publish_youtube(request: Request) -> dict[str, Any]:
    user = _require_user(request)
    uid = user["sub"]
    body = await request.json()
    filename: str = body.get("filename", "")
    title: str = body.get("title", "My Reel")
    description: str = body.get("description", "")
    privacy: str = body.get("privacy", "public")

    yt_tok = user_yt_token(uid)
    if not yt_tok.exists():
        raise HTTPException(status_code=400, detail="YouTube not authorized — connect in Settings first")
    if not filename.startswith("reel_") or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = user_outputs(uid) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request as GRequest
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    token_data = json.loads(yt_tok.read_text())
    creds = Credentials(
        token=token_data["token"],
        refresh_token=token_data["refresh_token"],
        token_uri=token_data["token_uri"],
        client_id=token_data["client_id"],
        client_secret=token_data["client_secret"],
        scopes=token_data["scopes"],
    )
    if creds.expired and creds.refresh_token:
        creds.refresh(GRequest())
        token_data["token"] = creds.token
        yt_tok.write_text(json.dumps(token_data))

    def _upload() -> dict[str, Any]:
        youtube = build("youtube", "v3", credentials=creds)
        body_yt = {
            "snippet": {
                "title": title,
                "description": description,
                "categoryId": "22",  # People & Blogs
            },
            "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
        }
        media = MediaFileUpload(str(path), mimetype="video/mp4", resumable=True, chunksize=10 * 1024 * 1024)
        req = youtube.videos().insert(part="snippet,status", body=body_yt, media_body=media)
        response = None
        while response is None:
            _, response = req.next_chunk()
        return response

    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, _upload)
    video_id = response.get("id", "")
    return {
        "status": "published",
        "video_id": video_id,
        "url": f"https://www.youtube.com/shorts/{video_id}",
        "platform": "youtube",
    }


# ---------------------------------------------------------------------------
# Settings page
# ---------------------------------------------------------------------------


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request) -> HTMLResponse:
    _require_user_page(request)
    return _app_page(SETTINGS_HTML, "settings")


SETTINGS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Settings · Reel Editor</title>
<!--HEAD-->
<style>
  .page { max-width: 720px; margin: 0 auto; padding: 32px 24px 64px; }
  .section { margin-bottom: 16px; }
  .section-head { display: flex; align-items: center; gap: 14px; margin-bottom: 16px; }
  .plat-logo { width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center; flex-shrink: 0; color: #fff; }
  .plat-logo svg { width: 22px; height: 22px; }
  .plat-logo.ig { background: linear-gradient(135deg, #f58529, #dd2a7b 55%, #8134af); }
  .plat-logo.yt { background: #ff0000; }
  .section-title { font-size: 16px; font-weight: 700; }
  .section-sub { font-size: 13.5px; color: var(--muted); line-height: 1.5; }
  .connect-btn { width: 100%; }
  .tag { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 700; padding: 6px 12px;
         border-radius: 999px; background: var(--success-soft); color: var(--success); }
  .connected-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
                   padding: 12px 14px; border: 1px solid var(--border); border-radius: 12px; background: var(--surface2); }
  .divider { text-align: center; color: var(--muted); font-size: 12.5px; margin: 14px 0 10px; }
  .manual { display: flex; flex-direction: column; gap: 10px; }
  .manual input { width: 100%; font-family: var(--mono); font-size: 12.5px; }
  .unavail { font-size: 13px; color: var(--muted); padding: 14px; border: 1px dashed var(--border2); border-radius: 12px; line-height: 1.6; }
  .unavail code { font-family: var(--mono); font-size: 12px; background: var(--surface2); padding: 1px 5px; border-radius: 5px; }
  #ig-manual-status { font-size: 13px; min-height: 20px; }
</style>
</head>
<body>
<!--NAV-->

<div class="page">
  <div class="page-head">
    <h1>Settings</h1>
    <p>Connect your accounts once, then publish straight from your Library.</p>
  </div>

  <div class="card section">
    <div class="section-head">
      <span class="plat-logo ig"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="5"/><circle cx="12" cy="12" r="4"/><circle cx="17.5" cy="6.5" r="1" fill="currentColor"/></svg></span>
      <div><div class="section-title">Instagram</div>
        <div class="section-sub">Needs a Creator or Business account linked to a Facebook Page.</div></div>
    </div>
    <div id="ig-section" class="muted">Loading…</div>
  </div>

  <div class="card section">
    <div class="section-head">
      <span class="plat-logo yt"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M10 8.5v7l6-3.5z"/></svg></span>
      <div><div class="section-title">YouTube</div>
        <div class="section-sub">Uses the same Google account you signed in with.</div></div>
    </div>
    <div id="yt-section" class="muted">Loading…</div>
  </div>
</div>

<script>
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function connect(platform) {
  const w = window.open(`/api/auth/${platform}`, '_blank', 'width=600,height=700');
  const t = setInterval(() => { if (w.closed) { clearInterval(t); loadSettings(); } }, 500);
}
async function disconnect(platform) {
  if (!confirm(`Disconnect ${platform === 'youtube' ? 'YouTube' : 'Instagram'}?`)) return;
  await fetch(`/api/auth/${platform}`, { method: 'DELETE' });
  loadSettings();
}
async function loadSettings() {
  const r = await fetch('/api/settings');
  const s = await r.json();
  renderIG(s); renderYT(s);
}
function renderIG(s) {
  const el = document.getElementById('ig-section');
  if (s.ig_connected) {
    el.innerHTML = `<div class="connected-row"><span class="tag">✓ @${esc(s.ig_username)}</span><button class="btn btn-danger" onclick="disconnect('instagram')">Disconnect</button></div>`;
    return;
  }
  let html = '';
  if (s.ig_available) {
    html += '<button class="btn btn-primary connect-btn" onclick="connect(\'instagram\')"><svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2.163c3.204 0 3.584.012 4.85.07 3.252.148 4.771 1.691 4.919 4.919.058 1.265.069 1.645.069 4.849 0 3.205-.012 3.584-.069 4.849-.149 3.225-1.664 4.771-4.919 4.919-1.266.058-1.644.07-4.85.07-3.204 0-3.584-.012-4.849-.07-3.26-.149-4.771-1.699-4.919-4.92-.058-1.265-.07-1.644-.07-4.849 0-3.204.013-3.583.07-4.849.149-3.227 1.664-4.771 4.919-4.919 1.266-.057 1.645-.069 4.849-.069zm0-2.163c-3.259 0-3.667.014-4.947.072-4.358.2-6.78 2.618-6.98 6.98-.059 1.281-.073 1.689-.073 4.948 0 3.259.014 3.668.072 4.948.2 4.358 2.618 6.78 6.98 6.98 1.281.058 1.689.072 4.948.072 3.259 0 3.668-.014 4.948-.072 4.354-.2 6.782-2.618 6.979-6.98.059-1.28.073-1.689.073-4.948 0-3.259-.014-3.667-.072-4.947-.196-4.354-2.617-6.78-6.979-6.98-1.281-.059-1.69-.073-4.949-.073zm0 5.838c-3.403 0-6.162 2.759-6.162 6.162s2.759 6.163 6.162 6.163 6.162-2.759 6.162-6.163c0-3.403-2.759-6.162-6.162-6.162zm0 10.162c-2.209 0-4-1.79-4-4 0-2.209 1.791-4 4-4s4 1.791 4 4c0 2.21-1.791 4-4 4zm6.406-11.845c-.796 0-1.441.645-1.441 1.44s.645 1.44 1.441 1.44c.795 0 1.439-.645 1.439-1.44s-.644-1.44-1.439-1.44z"/></svg> Connect Instagram</button>';
    html += '<div class="divider">or paste a token from developers.facebook.com</div>';
  }
  html += `<div class="manual">
    <input id="ig-token" type="text" placeholder="Access token from developers.facebook.com" autocomplete="off" spellcheck="false"/>
    <input id="ig-userid" type="text" placeholder="Instagram user ID (optional, read from the token)" autocomplete="off" spellcheck="false"/>
    <button class="btn connect-btn" onclick="saveManualIG()" id="ig-save-btn">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M5 13l4 4L19 7"/></svg>
      Save token
    </button>
    <div id="ig-manual-status"></div>
  </div>`;
  el.innerHTML = html;
}
async function saveManualIG() {
  const token = document.getElementById('ig-token').value.trim();
  const userId = document.getElementById('ig-userid').value.trim();
  const status = document.getElementById('ig-manual-status');
  const btn = document.getElementById('ig-save-btn');
  if (!token) { status.innerHTML = '<span style="color:var(--error)">Please paste an access token.</span>'; return; }
  btn.disabled = true; btn.style.opacity = '0.5';
  status.innerHTML = '<span style="color:var(--muted)">Verifying token…</span>';
  try {
    const r = await fetch('/api/auth/instagram/manual', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ access_token: token, ig_user_id: userId }),
    });
    const d = await r.json();
    if (r.ok) {
      status.innerHTML = `<span style="color:var(--success)">✓ Connected @${esc(d.ig_username)}</span>`;
      setTimeout(loadSettings, 1000);
    } else {
      status.innerHTML = `<span style="color:var(--error)">${esc(d.detail || 'Failed to connect')}</span>`;
    }
  } catch (e) {
    status.innerHTML = `<span style="color:var(--error)">Error: ${esc(e.message)}</span>`;
  }
  btn.disabled = false; btn.style.opacity = '1';
}
function renderYT(s) {
  const el = document.getElementById('yt-section');
  if (!s.yt_available) {
    el.innerHTML = '<div class="unavail">YouTube OAuth not configured.<br/><code>GOOGLE_CLIENT_ID</code> and <code>GOOGLE_CLIENT_SECRET</code> env vars needed on the server.</div>';
    return;
  }
  el.innerHTML = s.yt_connected
    ? `<div class="connected-row"><span class="tag">✓ ${esc(s.yt_channel || 'YouTube connected')}</span><button class="btn btn-danger" onclick="disconnect('youtube')">Disconnect</button></div>`
    : '<button class="btn btn-primary connect-btn" onclick="connect(\'youtube\')"><svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M23.495 6.205a3.007 3.007 0 0 0-2.088-2.088c-1.87-.501-9.396-.501-9.396-.501s-7.507-.01-9.396.501A3.007 3.007 0 0 0 .527 6.205a31.247 31.247 0 0 0-.522 5.805 31.247 31.247 0 0 0 .522 5.783 3.007 3.007 0 0 0 2.088 2.088c1.868.502 9.396.502 9.396.502s7.506 0 9.396-.502a3.007 3.007 0 0 0 2.088-2.088 31.247 31.247 0 0 0 .5-5.783 31.247 31.247 0 0 0-.5-5.805zM9.609 15.601V8.408l6.264 3.602z"/></svg> Connect YouTube</button>';
}
loadSettings();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Library — list all completed reels on disk
# ---------------------------------------------------------------------------


@app.get("/api/library")
async def list_library(request: Request) -> list[dict[str, Any]]:
    user = _require_user(request)
    uid = user["sub"]
    out_dir = user_outputs(uid)
    if not out_dir.exists():
        return []

    reels = []
    reel_files = [p for p in out_dir.glob("reel_*.mp4")
                  if not p.stem.endswith(("_4x5", "_1x1"))]  # extra formats ride with their reel
    for p in sorted(reel_files, key=lambda f: f.stat().st_mtime, reverse=True):
        stat = p.stat()
        job_meta: dict[str, Any] = {}
        short = p.stem.replace("reel_", "").removeprefix("trip-").removeprefix("script-")[:8]
        with _job_lock:
            for jid, job in _jobs.items():
                if jid[:8] == short:
                    job_meta = job
                    break
        reels.append({
            "filename": p.name,
            "extras": {f: f"{p.stem}_{f.replace(':', 'x')}.mp4" for f in ("4:5", "1:1")
                       if (p.parent / f"{p.stem}_{f.replace(':', 'x')}.mp4").exists()},
            "size_mb": round(stat.st_size / 1024 / 1024, 1),
            "created_at": stat.st_mtime,
            "label": job_meta.get("label", p.stem),
            "clip_names": job_meta.get("clip_names", []),
            "duration_s": job_meta.get("total_duration"),
        })
    return reels


@app.get("/editor")
async def editor_entry(request: Request) -> RedirectResponse:
    if request.session.get("user"):
        return RedirectResponse("/render")
    return RedirectResponse("/auth/login?next=/render")


@app.get("/library", response_class=HTMLResponse)
async def library_page(request: Request) -> HTMLResponse:
    _require_user_page(request)
    return _app_page(LIBRARY_HTML, "library")


# ---------------------------------------------------------------------------
# Trip mode: a folder of trip photos and clips → beat-synced reels
# ---------------------------------------------------------------------------

_TRIP_STAGES = {"Discover media": 5, "Score shots": 12, "Claude picks shots": 35,
                "Find free music": 45, "Make music": 50, "Find the beat": 65}  # then "Render <n>s reel": 80


def _run_trip_thread(jid: str, dump: Path, output: Path, overrides: dict[str, Any],
                     music: Path | None) -> None:
    _update_job(jid, status="running", started_at=time.time())
    handler = ProgressLogger(jid)
    handler.setFormatter(logging.Formatter("%(message)s"))
    rf_log = logging.getLogger("reelforge")
    rf_log.addHandler(handler)

    import reelforge.logger as _rl

    original_enter = _rl.StepLogger.__enter__

    def _enter(self: _rl.StepLogger) -> _rl.StepLogger:
        pct = _TRIP_STAGES.get(self._label, 80 if self._label.startswith("Render") else None)
        if pct is not None:
            _update_job(jid, stage=self._label, progress=pct)
        return original_enter(self)

    # ponytail: patches the class like _run_pipeline_thread does; two jobs at once share it
    _rl.StepLogger.__enter__ = _enter  # type: ignore[method-assign]
    try:
        import yaml

        from .config import build_config
        from .trip import run_trip

        with (BASE_DIR / "config" / "default.yaml").open() as f:
            base_raw = yaml.safe_load(f) or {}
        result = run_trip(build_config(base_raw, overrides), dump, output, music)
        _update_job(
            jid, status="done", progress=100, stage="Complete", finished_at=time.time(),
            output=str(result.reels[0].path) if result.reels else None,
            total_duration=result.reels[-1].duration if result.reels else None,
            outputs=[{"length": r.length, "file": r.path.name, "nomusic": r.silent_path.name,
                      "duration": round(r.duration, 1), "shots": r.shot_count}
                     for r in result.reels],
            caption=result.caption_path.read_text() if result.caption_path else "",
            music_credit=result.music_credit,
        )
    except ReelForgeError as exc:
        _update_job(jid, status="error", error=str(exc), finished_at=time.time())
    except Exception as exc:
        import traceback
        _update_job(jid, status="error", error=f"{exc}\n{traceback.format_exc()}",
                    finished_at=time.time())
    finally:
        rf_log.removeHandler(handler)
        _rl.StepLogger.__enter__ = original_enter  # type: ignore[method-assign]


@app.get("/trip", response_class=HTMLResponse)
async def trip_page(request: Request) -> HTMLResponse:
    _require_user_page(request)
    from .music_gen import available_engines

    labels = {"acestep": "Generate a track for the trip (ACE-Step, free)",
              "lyria": "Generate a track for the trip (Google Lyria)"}
    options = [("free", "Free music that fits the trip (credited in the caption)")]
    options += [(e, labels[e]) for e in available_engines()]
    options += [("none", "No music: add a song in Instagram"), ("song", "Use my own song")]
    html = (UI_DIR / "trip.html").read_text().replace(
        "<!--MUSIC_OPTIONS-->", "".join(f'<option value="{v}">{t}</option>' for v, t in options), 1)
    return _app_page(html, "trip")


@app.post("/api/trip/upload")
async def upload_trip_media(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form(""),
) -> dict[str, str]:
    from .trip import PHOTO_EXTS, VIDEO_EXTS

    user = _require_user(request)
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in PHOTO_EXTS | VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Not a photo or video: {name}")
    dest_dir = user_uploads(user["sub"]) / Path(session_id or "default").name / "trip"
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem, suffix = Path(name).stem, Path(name).suffix
    for n in range(10_000):
        dest = dest_dir / (name if n == 0 else f"{stem}_{n}{suffix}")
        try:
            f = await aiofiles.open(dest, "xb")  # exclusive create: parallel uploads can't collide
            break
        except FileExistsError:
            continue
    else:
        raise HTTPException(status_code=409, detail=f"Too many files named {name}")
    try:
        while chunk := await file.read(1024 * 1024):
            await f.write(chunk)
    finally:
        await f.close()
    return {"filename": dest.name}


class TripPayload(BaseModel):
    session_id: str = "default"
    lengths: list[float] = [30.0]
    music: str | None = None  # a song uploaded through /api/upload/music
    music_gen: str = "none"   # none | acestep | lyria
    free_music: bool = False  # a free, credited Openverse track when no song is uploaded
    style: str = "travel"
    fit: str = "crop"
    cut: float = 1.6
    title: str = ""
    ai: bool = True
    label: str = ""


@app.post("/api/trip/render")
async def start_trip(request: Request, payload: TripPayload) -> dict[str, str]:
    user = _require_user(request)
    uid = user["sub"]
    _ensure_user_dirs(uid)
    sid = Path(payload.session_id or "default").name
    dump = user_uploads(uid) / sid / "trip"
    if not dump.is_dir():
        raise HTTPException(status_code=400, detail="Upload some photos or clips first")
    if not 1 <= len(payload.lengths) <= 3 or not all(5 <= n <= 90 for n in payload.lengths):
        raise HTTPException(status_code=400, detail="Pick one to three lengths of 5-90 seconds")
    trip_cfg = {"lengths": payload.lengths, "cut": payload.cut, "title": payload.title,
                "ai": payload.ai, "music_gen": payload.music_gen,
                "free_music": payload.free_music and not payload.music}
    try:
        TripConfig.model_validate(trip_cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with _job_lock:
        busy = any(j.get("user_id") == uid and j.get("kind") == "trip"
                   and j["status"] in ("pending", "running") for j in _jobs.values())
    if busy:
        raise HTTPException(status_code=409, detail="A trip reel is already being made")
    _need_credit(user)

    jid = _new_job()
    _update_job(jid, label=payload.label or "Trip reel", user_id=uid, kind="trip")
    music = user_uploads(uid) / sid / "music" / Path(payload.music).name if payload.music else None
    overrides = {
        "style": payload.style,
        "output": {"fit": payload.fit},
        "trip": trip_cfg,
    }
    _start_charged(user, jid, _run_trip_thread,
                   (jid, dump, user_outputs(uid) / f"reel_trip-{jid[:8]}.mp4", overrides, music))
    return {"job_id": jid}


# ---------------------------------------------------------------------------
# Script mode (from ai-shorts): topic or article → hooks + script → voice → reel
# ---------------------------------------------------------------------------

_SCRIPT_STAGES = {"Record voice": 8, "Find visuals": 22}  # then the reel pipeline: 30-100


def _run_script_thread(jid: str, plan_data: dict[str, Any], output: Path,
                       overrides: dict[str, Any], voice_engine: str, voice: str,
                       music: Path | None) -> None:
    _update_job(jid, status="running", started_at=time.time())
    handler = ProgressLogger(jid)
    handler.setFormatter(logging.Formatter("%(message)s"))
    rf_log = logging.getLogger("reelforge")
    rf_log.addHandler(handler)

    import reelforge.logger as _rl

    original_enter = _rl.StepLogger.__enter__

    def _enter(self: _rl.StepLogger) -> _rl.StepLogger:
        pct = _SCRIPT_STAGES.get(self._label)
        if pct is None and self._label in _STAGE_PROGRESS:
            pct = 30 + int(_STAGE_PROGRESS[self._label] * 0.7)
        if pct is not None:
            _update_job(jid, stage=self._label, progress=pct)
        return original_enter(self)

    # ponytail: patches the class like the other job threads; two jobs at once share it
    _rl.StepLogger.__enter__ = _enter  # type: ignore[method-assign]
    try:
        import yaml

        from .config import build_config
        from .script_mode import ScriptPlan, render_plan

        with (BASE_DIR / "config" / "default.yaml").open() as f:
            base_raw = yaml.safe_load(f) or {}
        plan = ScriptPlan.model_validate(plan_data)
        result = render_plan(plan, build_config(base_raw, overrides), output,
                             voice_engine=voice_engine, voice=voice, music=music,
                             base_dir=BASE_DIR)
        _update_job(jid, status="done", progress=100, stage="Complete", finished_at=time.time(),
                    output=str(result.reel.output_path),
                    total_duration=result.reel.total_duration, music=result.reel.music,
                    caption=result.caption_path.read_text(),
                    extra_outputs={f: p.name for f, p in result.reel.extra_outputs.items()})
    except ReelForgeError as exc:
        _update_job(jid, status="error", error=str(exc), finished_at=time.time())
    except Exception as exc:
        import traceback
        _update_job(jid, status="error", error=f"{exc}\n{traceback.format_exc()}",
                    finished_at=time.time())
    finally:
        rf_log.removeHandler(handler)
        _rl.StepLogger.__enter__ = original_enter  # type: ignore[method-assign]


@app.get("/script", response_class=HTMLResponse)
async def script_page(request: Request) -> HTMLResponse:
    _require_user_page(request)
    from .tts import KOKORO_VOICES, engines

    options = [(f"kokoro:{v}", f"{label} · free") for v, label in KOKORO_VOICES.items()]
    if "elevenlabs" in engines():
        options.insert(0, ("elevenlabs:", "ElevenLabs (your voice in .env)"))
    html = (UI_DIR / "script.html").read_text().replace(
        "<!--VOICE_OPTIONS-->",
        "".join(f'<option value="{v}">{t}</option>' for v, t in options), 1)
    return _app_page(html, "script")


class ScriptPlanRequest(BaseModel):
    topic: str = ""
    url: str = ""
    length: float = 30.0
    handle: str = ""


@app.post("/api/script/plan")
async def script_plan(request: Request, payload: ScriptPlanRequest) -> dict[str, Any]:
    user = _require_user(request)
    if not 10 <= payload.length <= 90:
        raise HTTPException(status_code=400, detail="Pick a length of 10-90 seconds")
    if len(payload.topic) > 2000 or len(payload.url) > 2000:
        raise HTTPException(status_code=400, detail="That's too long")
    _need_credit(user)
    if _rate_limited(user["sub"]):
        raise HTTPException(status_code=429, detail="That's a lot of scripts this hour; try later")
    from .script_mode import write_plan

    try:
        plan = await asyncio.to_thread(write_plan, payload.topic, payload.url, payload.length,
                                       payload.handle[:60])
    except ReelForgeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return plan.model_dump()


class ScriptRenderPayload(BaseModel):
    plan: dict[str, Any]
    voice: str = "kokoro:af_heart"   # "<engine>:<voice id>"
    style: str = "classic"
    session_id: str = "default"
    music: str | None = None         # a song uploaded through /api/upload/music
    captions: bool = True
    end_card: bool = True
    auto_music: bool = True
    sfx: bool = True
    formats: list[str] = []          # extra exports: "4:5", "1:1"
    handle: str = ""
    label: str = ""


@app.post("/api/script/render")
async def start_script(request: Request, payload: ScriptRenderPayload) -> dict[str, str]:
    from .script_mode import ScriptPlan
    from .tts import engines

    user = _require_user(request)
    uid = user["sub"]
    _ensure_user_dirs(uid)
    try:
        plan = ScriptPlan.model_validate(payload.plan)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Bad script: {exc}") from exc
    if not plan.beats or len(plan.beats) > 40 or len(plan.script) > 3000:
        raise HTTPException(status_code=400, detail="The script needs 1-40 beats, under 3000 characters")
    engine, _, voice = payload.voice.partition(":")
    if engine not in engines():
        raise HTTPException(status_code=400, detail=f"Voice engine {engine!r} isn't set up")
    with _job_lock:
        busy = any(j.get("user_id") == uid and j.get("kind") == "script"
                   and j["status"] in ("pending", "running") for j in _jobs.values())
    if busy:
        raise HTTPException(status_code=409, detail="A script reel is already being made")
    _need_credit(user)
    sid = Path(payload.session_id or "default").name
    music = user_uploads(uid) / sid / "music" / Path(payload.music).name if payload.music else None
    overrides: dict[str, Any] = {
        "style": payload.style,
        "captions": {"enabled": payload.captions},
        "brand": {"end_card": {"enabled": payload.end_card}},
        "music": {"enabled": payload.auto_music},
        "sfx": {"enabled": payload.sfx},
        "output": {"extra_formats": payload.formats},
    }
    if payload.handle.strip():
        overrides["brand"]["handle"] = payload.handle.strip()
    try:
        from .config import build_config
        build_config({}, overrides)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    jid = _new_job()
    _update_job(jid, label=payload.label or plan.title or "Script reel", user_id=uid, kind="script")
    _start_charged(user, jid, _run_script_thread,
                   (jid, plan.model_dump(), user_outputs(uid) / f"reel_script-{jid[:8]}.mp4",
                    overrides, engine, voice, music))
    return {"job_id": jid}


# ---------------------------------------------------------------------------
# Admin: who has how many reel credits, and topping them up
# ---------------------------------------------------------------------------

ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Credits · Reel Editor</title>
<!--HEAD-->
<style>
  .page { max-width: 920px; margin: 0 auto; padding: 32px 28px 64px; }
  @media (max-width: 700px) { .page { padding: 20px 16px 48px; } }
  .give { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .give input[type=email] { flex: 1 1 240px; min-width: 0; }
  .give input[type=number], .row-add input { width: 84px; }
  .people { width: 100%; border-collapse: collapse; font-size: 14px; }
  .people th { text-align: left; font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase;
               letter-spacing: .04em; padding: 0 10px 10px; }
  .people td { padding: 12px 10px; border-top: 1px solid var(--border); vertical-align: middle; }
  .people td.num { font-variant-numeric: tabular-nums; font-weight: 700; }
  .people .who { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
  .people .who span { color: var(--muted); font-size: 12.5px; overflow-wrap: anywhere; }
  .people .zero { color: var(--error); }
  .row-add { display: flex; gap: 6px; justify-content: flex-end; }
  .row-add .btn { padding: 8px 12px; }
  #msg { min-height: 20px; font-size: 13.5px; margin-top: 10px; }
  @media (max-width: 640px) {
    .people thead { display: none; }
    .people tr { display: grid; grid-template-columns: 1fr auto auto; gap: 4px 14px; padding: 12px 0;
                 border-top: 1px solid var(--border); }
    .people td { border: 0; padding: 0; }
    .people td.who-cell { grid-column: 1 / -1; }
    .people td.num::before { content: attr(data-label) " "; color: var(--muted); font-weight: 600; }
    .row-add { grid-column: 1 / -1; justify-content: flex-start; margin-top: 6px; }
  }
</style>
</head>
<body>
<!--NAV-->
<div class="page">
  <div class="page-head">
    <h1>Reel credits</h1>
    <p>Everyone starts with <b id="free">2</b> free reels. A reel takes one credit when it starts and
      gets it back if the render fails. Admins aren't charged.</p>
  </div>

  <div class="card" style="margin-bottom:20px">
    <h2>Give credits</h2>
    <form class="give" id="give">
      <input type="email" id="give-email" placeholder="name@example.com" required aria-label="Email"/>
      <input type="number" id="give-n" value="5" min="-1000" max="1000" step="1" required aria-label="Credits"/>
      <button class="btn btn-primary" type="submit">Add credits</button>
    </form>
    <p class="muted" style="font-size:13px;margin:8px 0 0">Works before they sign in, too. A negative number takes credits away.</p>
    <div id="msg"></div>
  </div>

  <div class="card">
    <h2>People <span class="muted" id="people-count" style="font-weight:600"></span></h2>
    <table class="people">
      <thead><tr><th>Person</th><th>Left</th><th>Used</th><th></th></tr></thead>
      <tbody id="rows"><tr><td colspan="4" class="muted">Loading…</td></tr></tbody>
    </table>
  </div>
</div>
<script>
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const msg = (text, ok = true) => {
  const el = document.getElementById('msg');
  el.textContent = text; el.style.color = ok ? 'var(--success)' : 'var(--error)';
};

async function give(email, n) {
  const r = await fetch('/api/admin/credits', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                               body: JSON.stringify({email, add: n})});
  const d = await r.json().catch(() => ({}));
  if (!r.ok) { msg(d.detail || 'Could not update credits', false); return; }
  msg(`${d.email} now has ${d.left} ${d.left === 1 ? 'reel' : 'reels'} left.`);
  load();
}

async function load() {
  const r = await fetch('/api/admin/users');
  const d = await r.json();
  if (!r.ok) { document.getElementById('rows').innerHTML = `<tr><td colspan="4" class="err">${esc(d.detail)}</td></tr>`; return; }
  document.getElementById('free').textContent = d.free_reels;
  document.getElementById('people-count').textContent = `· ${d.people.length}`;
  const rows = d.people.map(p => `<tr>
    <td class="who-cell"><div class="who"><b>${esc(p.name || p.email)}</b>${p.name ? `<span>${esc(p.email)}</span>` : ''}</div></td>
    <td class="num ${p.left === 0 ? 'zero' : ''}" data-label="Left">${p.left}</td>
    <td class="num" data-label="Used">${p.used}</td>
    <td><div class="row-add"><input type="number" value="5" min="-1000" max="1000" step="1" aria-label="Credits for ${esc(p.email)}"/>
      <button class="btn" data-email="${esc(p.email)}">Add</button></div></td>
  </tr>`).join('');
  document.getElementById('rows').innerHTML = rows || '<tr><td colspan="4" class="muted">Nobody has signed in yet.</td></tr>';
}

document.getElementById('rows').addEventListener('click', e => {
  const b = e.target.closest('button[data-email]');
  if (b) give(b.dataset.email, parseInt(b.previousElementSibling.value, 10));
});
document.getElementById('give').addEventListener('submit', e => {
  e.preventDefault();
  give(document.getElementById('give-email').value.trim(), parseInt(document.getElementById('give-n').value, 10));
});
load();
</script>
</body>
</html>"""


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request) -> HTMLResponse:
    user = _require_user_page(request)
    if not _credits.is_admin(str(user.get("email", ""))):
        raise HTTPException(status_code=403, detail="Admins only")
    return _app_page(ADMIN_HTML, "admin")


@app.get("/api/admin/users")
async def admin_users(request: Request) -> dict[str, Any]:
    _require_admin(request)
    people = [p for p in _credits.everyone(_ledger()) if not _credits.is_admin(p["email"])]
    return {"free_reels": _credits.free_reels(), "people": people}


class CreditGrant(BaseModel):
    email: str
    add: int


@app.post("/api/admin/credits")
async def admin_grant(request: Request, payload: CreditGrant) -> dict[str, Any]:
    _require_admin(request)
    email = payload.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or len(email) > 254:
        raise HTTPException(status_code=400, detail="That doesn't look like an email address")
    if payload.add == 0 or abs(payload.add) > 1000:
        raise HTTPException(status_code=400, detail="Add between 1 and 1000 credits (or take some away)")
    entry = _credits.grant(_ledger(), email, payload.add)
    return {"email": email, "left": entry["left"], "used": entry["used"]}


# ---------------------------------------------------------------------------
# Library HTML
# ---------------------------------------------------------------------------

LIBRARY_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Library · Reel Editor</title>
<!--HEAD-->
<style>
  .page { max-width: 1240px; margin: 0 auto; padding: 32px 28px 64px; }
  @media (max-width: 700px) { .page { padding: 20px 16px 48px; } }
  .head-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }
  .count { display: inline-grid; place-items: center; min-width: 28px; height: 24px; padding: 0 8px; margin-left: 8px;
           border-radius: 999px; background: var(--surface3); color: var(--text2); font-family: var(--font);
           font-size: 13px; font-weight: 700; vertical-align: middle; }
  .new-actions { display: flex; gap: 8px; }

  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 20px; }
  .reel-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
               overflow: hidden; box-shadow: var(--shadow-sm); transition: box-shadow 0.2s, transform 0.2s; }
  .reel-card:hover { box-shadow: var(--shadow-lg); transform: translateY(-3px); }
  .reel-thumb { position: relative; aspect-ratio: 9/16; background: #111; cursor: pointer; overflow: hidden; }
  .reel-thumb video { width: 100%; height: 100%; object-fit: cover; display: block; }
  .play-btn { position: absolute; inset: 0; display: grid; place-items: center;
              background: linear-gradient(180deg, transparent 55%, rgba(0, 0, 0, 0.35)); transition: opacity 0.2s; }
  .reel-thumb:hover .play-btn { opacity: 0; }
  .play-icon { width: 52px; height: 52px; border-radius: 50%; display: grid; place-items: center;
               background: rgba(255, 255, 255, 0.92); color: var(--text); box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25); }
  .play-icon svg { width: 20px; height: 20px; margin-left: 3px; }
  .reel-info { padding: 14px; }
  .reel-label { font-size: 14px; font-weight: 700; margin-bottom: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .reel-meta { font-size: 12.5px; color: var(--muted); margin-bottom: 10px; }
  .reel-clips { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 12px; }
  .clip-pill { font-size: 11px; background: var(--surface2); border-radius: 6px; padding: 2px 7px; color: var(--muted);
               white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 120px; }
  .reel-actions { display: flex; gap: 6px; }
  .reel-actions .btn { padding: 8px 10px; font-size: 12.5px; }
  .reel-actions .btn-primary { flex: 1; }
  .reel-actions .icon-btn { width: 36px; padding: 8px 0; }
  .reel-actions svg { width: 16px; height: 16px; }

  .empty { grid-column: 1 / -1; text-align: center; padding: 72px 16px; background: var(--surface);
           border: 1px dashed var(--border2); border-radius: var(--radius); }
  .empty h3 { font-family: var(--font-display); font-size: 20px; margin-bottom: 6px; }
  .empty p { color: var(--muted); margin-bottom: 18px; }
  .skeleton { aspect-ratio: 9/16; border-radius: var(--radius); background: linear-gradient(90deg, var(--surface2), var(--surface3), var(--surface2));
              background-size: 200% 100%; animation: shimmer 1.2s infinite; }
  @keyframes shimmer { to { background-position: -200% 0; } }

  .modal-bg, .pub-modal-bg { display: none; position: fixed; inset: 0; z-index: 100; align-items: center; justify-content: center; padding: 16px; }
  .modal-bg.open, .pub-modal-bg.open { display: flex; }
  .modal, .pub-modal { background: var(--surface); border: 1px solid var(--border); padding: 20px; width: 100%; }
  .modal { max-width: 420px; }
  .pub-modal { max-width: 460px; padding: 24px; }
  .modal video { width: 100%; border-radius: 12px; max-height: 70vh; background: #000; display: block; }
  .modal-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
  .modal-title, .pub-title { font-size: 16px; font-weight: 700; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .modal-close { background: var(--surface2); border: none; color: var(--text2); width: 32px; height: 32px; border-radius: 50%;
                 cursor: pointer; display: grid; place-items: center; flex-shrink: 0; }
  .modal-close:hover { background: var(--surface3); }
  .modal-actions { display: flex; gap: 8px; margin-top: 14px; }
  .modal-actions .btn { flex: 1; }
  .pub-sub { font-size: 13px; color: var(--muted); margin-bottom: 18px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .platform-toggle { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 18px; }
  .plat-btn { display: flex; align-items: center; justify-content: center; gap: 8px; padding: 12px; border-radius: 12px;
              border: 1.5px solid var(--border2); background: var(--surface); color: var(--text2);
              font: inherit; font-size: 13.5px; font-weight: 700; cursor: pointer; transition: all 0.15s; }
  .plat-btn svg { width: 18px; height: 18px; }
  .plat-btn.on { border-color: var(--accent); color: var(--accent-ink); background: var(--accent-soft); }
  .pub-field { margin-bottom: 14px; }
  .pub-field label { display: block; font-size: 12.5px; font-weight: 600; color: var(--text2); margin-bottom: 6px; }
  .pub-field input, .pub-field textarea, .pub-field select { width: 100%; resize: vertical; }
  .pub-actions { display: flex; gap: 10px; margin-top: 20px; }
  .pub-actions .btn { flex: 1; }
  .pub-status { font-size: 13px; color: var(--muted); margin-top: 10px; min-height: 20px; }
  .pub-status.ok { color: var(--success); }
  .pub-status.err { color: var(--error); }
  .pub-status a { color: inherit; font-weight: 700; }
</style>
</head>
<body>
<!--NAV-->

<div class="page">
  <div class="head-row">
    <div class="page-head" style="margin:0">
      <h1>Library <span class="count" id="count">0</span></h1>
      <p>Every reel you've made. Hover to preview, then download or publish.</p>
    </div>
    <div class="new-actions">
      <a class="btn" href="/render">New talking-head reel</a>
      <a class="btn btn-primary" href="/trip">New trip reel</a>
    </div>
  </div>

  <div class="grid" id="grid">
    <div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>
  </div>
</div>

<!-- Player -->
<div class="modal-bg" id="modal">
  <div class="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">
    <div class="modal-head">
      <div class="modal-title" id="modal-title">Preview</div>
      <button class="modal-close" onclick="closeModal()" aria-label="Close">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M18 6L6 18M6 6l12 12"/></svg>
      </button>
    </div>
    <video id="modal-video" controls playsinline></video>
    <div class="modal-actions">
      <a id="modal-dl" class="btn btn-primary" download>Download</a>
      <button class="btn" onclick="closeModal()">Close</button>
    </div>
  </div>
</div>

<!-- Publish -->
<div class="pub-modal-bg" id="pub-modal">
  <div class="pub-modal" role="dialog" aria-modal="true" aria-labelledby="pub-title">
    <div class="pub-title" id="pub-title">Publish reel</div>
    <div class="pub-sub" id="pub-filename"></div>

    <div class="platform-toggle">
      <button class="plat-btn" id="plat-ig" onclick="togglePlat('ig')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="5"/><circle cx="12" cy="12" r="4"/><circle cx="17.5" cy="6.5" r="1" fill="currentColor"/></svg>
        Instagram
      </button>
      <button class="plat-btn" id="plat-yt" onclick="togglePlat('yt')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="5" width="20" height="14" rx="4"/><path d="M10 9.5v5l4.5-2.5z" fill="currentColor"/></svg>
        YouTube
      </button>
    </div>

    <div class="pub-field">
      <label for="pub-caption">Caption / description</label>
      <textarea id="pub-caption" rows="3" placeholder="Write your caption…"></textarea>
    </div>
    <div class="pub-field" id="pub-title-field">
      <label for="pub-yt-title">YouTube title</label>
      <input type="text" id="pub-yt-title" placeholder="My reel"/>
    </div>
    <div class="pub-field" id="pub-privacy-field">
      <label for="pub-privacy">YouTube privacy</label>
      <select id="pub-privacy">
        <option value="public">Public</option>
        <option value="unlisted">Unlisted</option>
        <option value="private">Private</option>
      </select>
    </div>

    <div class="pub-status" id="pub-status"></div>

    <div class="pub-actions">
      <button class="btn" onclick="closePubModal()">Cancel</button>
      <button class="btn btn-primary" id="pub-go-btn" onclick="doPublish()">Publish</button>
    </div>
  </div>
</div>

<script>
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const outUrl = f => `/api/output/${encodeURIComponent(f)}`;
const EMPTY = `<div class="empty"><div class="empty-art"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="2" width="14" height="20" rx="3"/><path d="M10 9.5v5l4-2.5z" fill="currentColor"/></svg></div>
  <h3>No reels yet</h3><p>Make your first one and it will show up here.</p>
  <a class="btn btn-primary" href="/trip">Make a trip reel</a></div>`;
let reels = [];

async function loadLibrary() {
  const grid = document.getElementById('grid');
  try {
    reels = await (await fetch('/api/library')).json();
  } catch (e) {
    grid.innerHTML = '<div class="empty"><h3>Could not load your library</h3><p>Refresh to try again.</p></div>';
    return;
  }
  document.getElementById('count').textContent = reels.length;
  if (reels.length === 0) { grid.innerHTML = EMPTY; return; }

  grid.innerHTML = reels.map((reel, i) => {
    const date = new Date(reel.created_at * 1000).toLocaleDateString(undefined,
      { month: 'short', day: 'numeric', year: 'numeric' });
    const pills = (reel.clip_names || []).map(n =>
      `<span class="clip-pill" title="${esc(n)}">${esc(n.replace(/^\d+_/, '').replace(/\.\w+$/, ''))}</span>`).join('');
    return `<div class="reel-card" data-i="${i}">
      <div class="reel-thumb" data-act="play">
        <video src="${outUrl(reel.filename)}#t=0.5" muted playsinline preload="metadata"></video>
        <div class="play-btn"><div class="play-icon"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/></svg></div></div>
      </div>
      <div class="reel-info">
        <div class="reel-label" title="${esc(reel.label)}">${esc(reel.label || reel.filename)}</div>
        <div class="reel-meta">${esc(reel.size_mb)} MB · ${esc(date)}</div>
        ${pills ? `<div class="reel-clips">${pills}</div>` : ''}
        <div class="reel-actions">
          <a class="btn btn-primary" href="${outUrl(reel.filename)}" download="${esc(reel.filename)}">Download</a>
          <button class="btn icon-btn" data-act="publish" title="Publish" aria-label="Publish"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V3M7 8l5-5 5 5"/><path d="M20 15v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-4"/></svg></button>
          <button class="btn btn-danger icon-btn" data-act="delete" title="Delete" aria-label="Delete"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg></button>
        </div>
      </div>
    </div>`;
  }).join('');
}

// One delegated listener instead of inline handlers with labels baked into JS strings.
const grid = document.getElementById('grid');
grid.addEventListener('click', e => {
  const btn = e.target.closest('[data-act]');
  if (!btn) return;
  const reel = reels[+btn.closest('.reel-card').dataset.i];
  if (btn.dataset.act === 'play') openModal(reel.filename, reel.label);
  if (btn.dataset.act === 'publish') openPubModal(reel.filename, reel.label);
  if (btn.dataset.act === 'delete') deleteReel(reel.filename, btn);
});
grid.addEventListener('mouseover', e => {
  const v = e.target.closest('.reel-thumb')?.querySelector('video');
  if (v && v.paused) v.play().catch(() => {});
});
grid.addEventListener('mouseout', e => {
  const thumb = e.target.closest('.reel-thumb');
  if (thumb && !thumb.contains(e.relatedTarget)) { const v = thumb.querySelector('video'); v.pause(); v.currentTime = 0.5; }
});

function openModal(filename, label) {
  const v = document.getElementById('modal-video');
  const dl = document.getElementById('modal-dl');
  document.getElementById('modal-title').textContent = label || filename;
  v.src = outUrl(filename);
  dl.href = outUrl(filename);
  dl.download = filename;
  document.getElementById('modal').classList.add('open');
  v.play().catch(() => {});
}

function closeModal() {
  const v = document.getElementById('modal-video');
  v.pause();
  v.removeAttribute('src');
  v.load();
  document.getElementById('modal').classList.remove('open');
}
document.getElementById('modal').addEventListener('click', e => { if (e.target.id === 'modal') closeModal(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') { closeModal(); closePubModal(); } });

async function deleteReel(filename, btn) {
  if (!confirm(`Delete ${filename}?\nThis cannot be undone.`)) return;
  btn.disabled = true;
  const r = await fetch(outUrl(filename), { method: 'DELETE' });
  if (!r.ok) { btn.disabled = false; alert('Delete failed'); return; }
  const card = btn.closest('.reel-card');
  card.style.transition = 'opacity 0.3s';
  card.style.opacity = '0';
  setTimeout(() => { card.remove(); updateCount(); }, 300);
}

function updateCount() {
  const n = document.querySelectorAll('.reel-card').length;
  document.getElementById('count').textContent = n;
  if (n === 0) grid.innerHTML = EMPTY;
}

// ---- Publish modal ----
let _pubFile = '';
let _pubPlatforms = new Set();

function openPubModal(filename, label) {
  _pubFile = filename;
  _pubPlatforms = new Set();
  document.getElementById('pub-filename').textContent = label || filename;
  document.getElementById('pub-caption').value = '';
  document.getElementById('pub-yt-title').value = label || '';
  document.getElementById('pub-status').textContent = '';
  document.getElementById('pub-status').className = 'pub-status';
  document.getElementById('pub-go-btn').disabled = false;
  document.getElementById('pub-go-btn').textContent = 'Publish';
  ['plat-ig','plat-yt'].forEach(id => document.getElementById(id).classList.remove('on'));
  updatePubFields();
  document.getElementById('pub-modal').classList.add('open');
}

function closePubModal() { document.getElementById('pub-modal').classList.remove('open'); }

function togglePlat(p) {
  if (_pubPlatforms.has(p)) _pubPlatforms.delete(p); else _pubPlatforms.add(p);
  document.getElementById('plat-ig').className = 'plat-btn' + (_pubPlatforms.has('ig') ? ' on' : '');
  document.getElementById('plat-yt').className = 'plat-btn' + (_pubPlatforms.has('yt') ? ' on' : '');
  updatePubFields();
}

function updatePubFields() {
  const hasYT = _pubPlatforms.has('yt');
  document.getElementById('pub-title-field').style.display = hasYT ? '' : 'none';
  document.getElementById('pub-privacy-field').style.display = hasYT ? '' : 'none';
}

async function doPublish() {
  if (_pubPlatforms.size === 0) {
    const el = document.getElementById('pub-status');
    el.textContent = 'Pick at least one platform';
    el.className = 'pub-status err';
    return;
  }
  const btn = document.getElementById('pub-go-btn');
  btn.disabled = true;
  btn.textContent = 'Publishing…';
  const caption = document.getElementById('pub-caption').value;
  const title = document.getElementById('pub-yt-title').value || _pubFile;
  const privacy = document.getElementById('pub-privacy').value;
  const results = [];

  for (const plat of _pubPlatforms) {
    const el = document.getElementById('pub-status');
    el.textContent = `Posting to ${plat === 'ig' ? 'Instagram' : 'YouTube'}…`;
    el.className = 'pub-status';
    try {
      const body = plat === 'ig'
        ? { filename: _pubFile, caption }
        : { filename: _pubFile, title, description: caption, privacy };
      const r = await fetch(`/api/publish/${plat === 'ig' ? 'instagram' : 'youtube'}`, {
        method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Unknown error');
      if (plat === 'yt' && data.url) results.push(`YouTube: ✓ <a href="${esc(data.url)}" target="_blank" rel="noopener">View on YouTube</a>`);
      else results.push(`${plat === 'ig' ? 'Instagram' : 'YouTube'}: ✓ Published`);
    } catch(e) {
      results.push(`${plat === 'ig' ? 'Instagram' : 'YouTube'}: ✗ ${esc(e.message)}`);
    }
  }

  const allOk = results.every(r => r.includes('✓'));
  const el = document.getElementById('pub-status');
  el.innerHTML = results.join('<br>');
  el.className = 'pub-status ' + (allOk ? 'ok' : 'err');
  btn.textContent = 'Done';
}

document.getElementById('pub-modal').addEventListener('click', e => {
  if (e.target === document.getElementById('pub-modal')) closePubModal();
});
updatePubFields();

loadLibrary();
</script>
</body>
</html>
"""
