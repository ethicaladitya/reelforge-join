"""One structured call to Claude, returning a pydantic model.

Uses the Anthropic API when credentials are set (ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN),
otherwise the logged-in Claude Code CLI (`claude -p`). Images are passed as file paths.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .exceptions import ReelForgeError

log = logging.getLogger("reelforge")

MODEL = "claude-opus-5-5"


class ClaudeError(ReelForgeError):
    """Claude could not be reached or returned nothing usable."""


def available() -> bool:
    """Whether a Claude call can be attempted here (API credentials or the CLI)."""
    return has_api() or shutil.which("claude") is not None


def has_api() -> bool:
    return any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))


def ask[T: BaseModel](prompt: str, schema: type[T], images: list[Path] | None = None,
        effort: str = "medium") -> T:
    """Ask Claude *prompt* (with optional JPEG *images*) and parse the answer as *schema*."""
    images = images or []
    if has_api():
        return _ask_api(prompt, schema, images, effort)
    return _ask_cli(prompt, schema, images)


def _ask_api[T: BaseModel](prompt: str, schema: type[T], images: list[Path], effort: str) -> T:
    import anthropic

    content: list[Any] = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": base64.standard_b64encode(p.read_bytes()).decode()}}
        for p in images
    ]
    content.append({"type": "text", "text": prompt})
    try:
        resp = anthropic.Anthropic().beta.messages.parse(
            model=MODEL, max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": effort},
            messages=[{"role": "user", "content": content}],
            output_format=schema,
        )
    except anthropic.APIConnectionError as exc:
        raise ClaudeError(f"Couldn't reach the Anthropic API: {exc}") from exc
    except anthropic.APIStatusError as exc:
        raise ClaudeError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise ClaudeError(f"Claude returned nothing usable (stop reason {resp.stop_reason})")
    return resp.parsed_output


def _ask_cli[T: BaseModel](prompt: str, schema: type[T], images: list[Path]) -> T:
    claude = shutil.which("claude")
    if not claude:
        raise ClaudeError("No ANTHROPIC_API_KEY and no `claude` CLI; skipping Claude")
    with tempfile.TemporaryDirectory(prefix="reelforge_claude_") as work:
        args = [claude, "-p"]
        text = prompt
        if images:
            files = "\n".join(str(p) for p in images)
            text = f"Read these images first:\n{files}\n\n{prompt}"
            args += ["--tools", "Read", "--allowedTools", "Read"]
            for d in {str(p.parent) for p in images}:
                args += ["--add-dir", d]
        else:
            args += ["--tools", ""]
        args[2:2] = [text]
        args += ["--output-format", "json", "--json-schema", json.dumps(schema.model_json_schema()),
                 "--model", MODEL]
        r = subprocess.run(args, capture_output=True, text=True, cwd=work, timeout=900)
    try:
        out = json.loads(r.stdout)
        return schema.model_validate(out["structured_output"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ClaudeError(f"claude -p gave nothing usable: {(r.stderr or r.stdout)[-300:]}") from exc
