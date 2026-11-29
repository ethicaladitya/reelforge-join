"""Tests marked `ffmpeg` run real renders; they skip on machines without FFmpeg."""

from __future__ import annotations

import pytest

from reelforge.exceptions import FFmpegNotFoundError
from reelforge.ffmpeg_utils import require_ffmpeg


def _have_ffmpeg() -> bool:
    try:
        require_ffmpeg()
    except FFmpegNotFoundError:
        return False
    return True


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "ffmpeg: needs FFmpeg (skipped when it isn't installed)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _have_ffmpeg():
        return
    skip = pytest.mark.skip(reason="FFmpeg isn't installed here")
    for item in items:
        if "ffmpeg" in item.keywords:
            item.add_marker(skip)
