"""Generate a branded end-card video clip using FFmpeg."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from .config import BrandConfig, OutputConfig
from .ffmpeg_utils import INTERMEDIATE_ARGS, run_ffmpeg

log = logging.getLogger("reelforge")

# System fonts that are reliably present on macOS / common Linux distros
_FONT_CANDIDATES = [
    # Bold faces first: the card reads at a glance
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    # macOS
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _find_system_font() -> str | None:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    # Try fc-list as last resort
    try:
        import subprocess
        r = subprocess.run(["fc-list", ":style=Bold", "--format=%{file}\n"],
                           capture_output=True, text=True, timeout=3)
        for line in r.stdout.splitlines():
            if line.strip() and Path(line.strip()).exists():
                return line.strip()
    except Exception:
        pass
    return None


def _wrap(text: str, width: int) -> list[str]:
    """Greedy wrap at *width* characters, then even out the line lengths (no orphan words)."""
    words = text.split()
    lines: list[str] = []
    for word in words:
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    if len(lines) < 2:
        return lines
    # Same number of lines, shortest possible longest line.
    for w in range(max(len(word) for word in words), width + 1):
        trial: list[str] = []
        for word in words:
            if trial and len(trial[-1]) + 1 + len(word) <= w:
                trial[-1] += " " + word
            else:
                trial.append(word)
        if len(trial) <= len(lines):
            return trial
    return lines


def _drawtext(font: str, textfile: Path, size: int, color: str, y: int, appear: float) -> str:
    # Each line is drawn on its own so it centres; text comes from a file so no escaping
    # games with quotes, colons or percent signs.
    fade = f"if(lt(t,{appear:.2f}),0,min((t-{appear:.2f})/0.35,1))"
    return (
        f"drawtext=fontfile='{font}':textfile='{textfile}':expansion=none:"
        f"fontsize={size}:fontcolor={color}:x=(w-text_w)/2:y={y}:"
        f"shadowcolor=black@0.6:shadowx=0:shadowy=3:alpha='{fade}'"
    )


def render_end_card(
    cfg: BrandConfig,
    out_cfg: OutputConfig,
    output_path: Path,
    background: Path | None = None,
    accent: str = "#FFD400",
) -> None:
    """Render the closing card: the reel's last frame softly blurs and darkens, then the line
    and your handle fade in. Without *background* it sits on black. Skips if no font is found.

    Writes an intermediate (near-lossless video, PCM silence) for the composite step.
    """
    if not cfg.end_card.enabled:
        return

    font_path = _find_system_font()
    if not font_path:
        log.warning("No system font found — skipping end card")
        return

    duration = cfg.end_card.duration
    w, h, fps = out_cfg.width, out_cfg.height, out_cfg.fps
    size = cfg.end_card.font_size
    safe_font = font_path.replace("\\", "/").replace(":", "\\:")

    lines = _wrap(cfg.end_card.text, max(10, int(w * 0.82 / (size * 0.56))))
    handle_size = int(size * 1.25)
    line_h = int(size * 1.28)
    block_h = line_h * len(lines) + 28 + handle_size
    y = (h - block_h) // 2
    texts: list[str] = []
    for i, line in enumerate(lines):
        f = output_path.with_name(f"{output_path.stem}_line{i}.txt")
        f.write_text(line, encoding="utf-8")
        texts.append(_drawtext(safe_font, f, size, "white", y + i * line_h, 0.35))
    hf = output_path.with_name(f"{output_path.stem}_handle.txt")
    hf.write_text(cfg.handle, encoding="utf-8")
    texts.append(_drawtext(safe_font, hf, handle_size, accent, y + line_h * len(lines) + 28, 0.55))

    if background and background.exists():
        bg_input = ["-loop", "1", "-framerate", str(fps), "-t", str(duration), "-i", str(background)]
        # The frozen last frame dissolves into a blurred, darker copy of itself.
        bg = (
            f"[0:v]scale={w}:{h},setsar=1,format=yuv420p,split[sharp][soft];"
            f"[soft]scale={w // 10}:{h // 10},boxblur=6:3,scale={w}:{h}:flags=bicubic,"
            f"eq=brightness=-0.30:saturation=0.75:contrast=0.85,vignette=PI/4[blur];"
            f"[sharp][blur]blend=all_expr='A*(1-min(T/0.45,1))+B*min(T/0.45,1)'"
        )
    else:
        bg_input = ["-f", "lavfi", "-i", f"color=black:s={w}x{h}:r={fps}:d={duration}"]
        bg = "[0:v]format=yuv420p"
    graph = f"{bg},{','.join(texts)},fps={fps}[v]"

    run_ffmpeg(
        bg_input + [
            "-f", "lavfi", "-t", str(duration),
            "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-filter_complex", graph,
            "-map", "[v]", "-map", "1:a",
            "-t", str(duration),
            *INTERMEDIATE_ARGS,
            str(output_path),
        ],
        description="Render end card",
    )
    log.info("End card rendered: %s", output_path.name)
