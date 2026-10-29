"""Trip mode: a dump of travel clips and photos → one beat-synced vertical reel.

Stages: discover media → order by capture time → score every photo and every
few seconds of video → find the music's beat grid → pick the best shots for
the beat slots → render each shot → join on the beats → lay the music under it.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .config import ReelForgeConfig
from .exceptions import NoClipsFoundError, RenderError
from .ffmpeg_utils import loudnorm_filter, probe, require_ffmpeg, run_ffmpeg, scale_pad_filter
from .logger import StepLogger, console
from .look import build_look_filter
from .transitions import build_xfade_filter
from .zoom import punch_in_filter

log = logging.getLogger("reelforge")

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}

SAMPLE_FPS = 4      # video frames scored per second
CHUNK = 6.0         # long videos are split into candidate shots of this many seconds
THUMB = 128         # scoring resolution (square, aspect ignored)
PHOTO_LIVELY = 0.3  # photos have no motion; this is their stand-in for the motion bonus
DUP_DIFF = 8.0      # mean 16x16 grey difference below which two shots count as duplicates

HDR_TO_SDR = (
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)


@dataclass
class Shot:
    source: Path         # original file (shown in the plan)
    path: Path           # what ffmpeg reads: the video, or the prepared JPEG
    kind: str            # "video" | "photo"
    taken: float         # capture time, epoch seconds
    start: float = 0.0   # candidate window inside the video
    end: float = 0.0
    score: float = 0.0
    hdr: bool = False
    thumb: np.ndarray = field(default_factory=lambda: np.zeros((16, 16), np.float32))
    frame_scores: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))


@dataclass
class TripResult:
    output_path: Path
    silent_path: Path
    duration: float
    shot_count: int


# ---------------------------------------------------------------------------
# Discover and order
# ---------------------------------------------------------------------------


def discover_media(directory: Path) -> list[Path]:
    """All photos and videos under *directory*, recursively, skipping hidden files."""
    if not directory.is_dir():
        raise NoClipsFoundError(f"Trip folder does not exist: {directory}")
    files = [
        p for p in directory.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(directory).parts)
        and p.suffix.lower() in VIDEO_EXTS | PHOTO_EXTS
    ]
    if not files:
        raise NoClipsFoundError(
            f"No photos or videos found in {directory}.\n"
            f"Supported: {', '.join(sorted(VIDEO_EXTS | PHOTO_EXTS))}"
        )
    return files


def capture_times(paths: list[Path]) -> dict[Path, float]:
    """Capture time per file from EXIF/QuickTime tags via exiftool, else file mtime."""
    times = {p: p.stat().st_mtime for p in paths}
    exiftool = shutil.which("exiftool")
    if not exiftool:
        log.warning("exiftool not found — ordering by file time (brew install exiftool)")
        return times
    by_name = {str(p): p for p in paths}
    # ponytail: one exiftool call for the whole dump; batch it if dumps reach ~10k files (ARG_MAX)
    r = subprocess.run(
        [exiftool, "-j", "-q", "-d", "%s", "-api", "QuickTimeUTC",
         "-DateTimeOriginal", "-CreationDate", "-CreateDate", *by_name],
        capture_output=True, text=True,
    )
    for row in json.loads(r.stdout or "[]"):
        for tag in ("DateTimeOriginal", "CreationDate", "CreateDate"):
            value = str(row.get(tag, ""))
            if value.isdigit() and int(value) > 0:
                times[by_name[row["SourceFile"]]] = float(value)
                break
    return times


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def frame_scores(frames: np.ndarray, motion: bool = True) -> np.ndarray:
    """Score grey frames (n, THUMB, THUMB): sharp, well exposed, moving but not shaky.

    ponytail: hand-tuned heuristic; swap in a CLIP aesthetic model if the picks look wrong.
    """
    f = frames.astype(np.float32)
    lap = (f[:, :-2, 1:-1] + f[:, 2:, 1:-1] + f[:, 1:-1, :-2] + f[:, 1:-1, 2:]
           - 4 * f[:, 1:-1, 1:-1])
    sharp = np.log1p(lap.var(axis=(1, 2)))
    exposure = np.clip(1 - np.abs(f.mean(axis=(1, 2)) - 120) / 110, 0, 1)
    if motion and len(f) > 1:
        m = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
        m = np.concatenate([m[:1], m])
        lively = np.clip(m / 12, 0, 1) - np.clip((m - 35) / 35, 0, 1)
    else:
        lively = np.full(len(f), PHOTO_LIVELY, np.float32)
    return sharp * exposure + lively


def _thumb16(frame: np.ndarray) -> np.ndarray:
    k = THUMB // 16
    return frame.astype(np.float32).reshape(16, k, 16, k).mean(axis=(1, 3))


def _decode(args: list[str]) -> bytes:
    ffmpeg, _ = require_ffmpeg()
    r = subprocess.run([ffmpeg, "-v", "error", *args, "-"], capture_output=True)
    if r.returncode != 0:
        raise RenderError(f"ffmpeg decode failed: {r.stderr.decode(errors='replace')[-500:]}")
    return r.stdout


def _window_mean(scores: np.ndarray, width: int) -> np.ndarray:
    width = max(1, min(width, len(scores)))
    return np.convolve(scores, np.ones(width) / width, mode="valid")


def score_video(path: Path, taken: float) -> list[Shot]:
    """Split a video into CHUNK-second candidates and score each one."""
    info = probe(path)
    raw = _decode(["-hwaccel", "auto", "-i", str(path),
                   "-vf", f"fps={SAMPLE_FPS},scale={THUMB}:{THUMB},format=gray",
                   "-f", "rawvideo"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, THUMB, THUMB)
    if len(frames) < 2:
        return []
    scores = frame_scores(frames)
    hdr = bool(info.video and info.video.color_transfer in HDR_TRANSFERS)
    per_chunk = int(CHUNK * SAMPLE_FPS)
    shots = []
    for i in range(0, len(frames), per_chunk):
        chunk = scores[i:i + per_chunk]
        if len(chunk) < SAMPLE_FPS:  # under a second: Live Photo tail or a mis-tap
            continue
        best = int(np.argmax(chunk))
        shots.append(Shot(
            source=path, path=path, kind="video", taken=taken + i / SAMPLE_FPS,
            start=i / SAMPLE_FPS, end=(i + len(chunk)) / SAMPLE_FPS,
            score=float(_window_mean(chunk, 6).max()), hdr=hdr,
            thumb=_thumb16(frames[i + best]), frame_scores=chunk,
        ))
    return shots


def prepare_photo(path: Path, taken: float, tmp: Path) -> Shot | None:
    """Upright, RGB JPEG copy of a photo (HEIC via macOS sips), plus its score."""
    src = path
    if path.suffix.lower() in {".heic", ".heif"}:
        if not shutil.which("sips"):
            log.warning("Skipping %s: HEIC needs macOS sips", path.name)
            return None
        src = tmp / f"heic_{abs(hash(path))}.jpg"
        subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", str(src)],
                       capture_output=True, check=True)
    out = tmp / f"photo_{abs(hash(path))}.jpg"
    with Image.open(src) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    img.thumbnail((2880, 2880))
    img.save(out, quality=92)
    grey = np.asarray(img.convert("L").resize((THUMB, THUMB)))
    return Shot(source=path, path=out, kind="photo", taken=taken,
                score=float(frame_scores(grey[None], motion=False)[0]), thumb=_thumb16(grey))


def pick_shots(shots: list[Shot], n: int, hook: bool = True) -> list[Shot]:
    """Best *n* shots with near-duplicates dropped, in capture order (best first if *hook*)."""
    kept: list[Shot] = []
    for s in sorted(shots, key=lambda s: s.score, reverse=True):
        if len(kept) == n:
            break
        # ponytail: O(n²) duplicate check; fine for a few thousand shots
        if all(np.abs(s.thumb - k.thumb).mean() >= DUP_DIFF for k in kept):
            kept.append(s)
    ordered = sorted(kept, key=lambda s: s.taken)
    if hook and ordered:
        best = max(ordered, key=lambda s: s.score)
        ordered.remove(best)
        ordered.insert(0, best)
    return ordered


def best_window(shot: Shot, seconds: float) -> float:
    """Start time of the best *seconds*-long stretch inside a video shot."""
    if shot.end - shot.start <= seconds:
        return shot.start
    means = _window_mean(shot.frame_scores, int(np.ceil(seconds * SAMPLE_FPS)))
    return shot.start + int(np.argmax(means)) / SAMPLE_FPS


# ---------------------------------------------------------------------------
# Music
# ---------------------------------------------------------------------------

_SR, _HOP, _WIN = 11025, 128, 1024


def onset_envelope(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spectral-flux onset strength and the time (s) of each value."""
    n = 1 + (len(y) - _WIN) // _HOP
    if n < 50:
        raise RenderError("Music is too short to find a beat")
    idx = np.arange(_WIN)[None, :] + _HOP * np.arange(n)[:, None]
    spec = np.log1p(np.abs(np.fft.rfft(y[idx] * np.hanning(_WIN).astype(np.float32), axis=1)))
    env = np.maximum(np.diff(spec, axis=0), 0).sum(axis=1)
    # Flux peaks as an onset enters the window's rising edge, ~3/4 into the window.
    times = (np.arange(1, n) * _HOP + 3 * _WIN / 4) / _SR
    return env, times


def beat_grid(env: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    """(beat period, first beat) of a constant-tempo grid that best fits the onsets.

    ponytail: assumes one steady tempo (most pop/EDM/travel tracks); use librosa.beat
    if live recordings with drifting tempo need cutting.
    """
    env = env - env.mean()

    def search(periods: np.ndarray) -> tuple[float, float, float]:
        best = (-np.inf, 0.5, 0.0)
        for p in periods:
            phases = np.arange(0, p, 0.004)
            beats = phases[:, None] + p * np.arange(int((times[-1] - p) / p))[None, :]
            fit = np.interp(beats, times, env).mean(axis=1)
            i = int(np.argmax(fit))
            # Mild preference for ~120 BPM; an octave error still lands cuts on beats.
            score = fit[i] * np.exp(-0.5 * np.log2(p / 0.5) ** 2)
            if score > best[0]:
                best = (score, float(p), float(phases[i]))
        return best

    _, p, _ = search(np.arange(60 / 180, 60 / 70, 0.002))
    _, p, phase = search(np.arange(p - 0.002, p + 0.002, 0.0001))
    return p, phase


def music_beat_grid(music: Path, seconds: float) -> tuple[float, float]:
    raw = _decode(["-t", f"{min(seconds + 10, 90):.0f}", "-i", str(music),
                   "-ac", "1", "-ar", str(_SR), "-f", "f32le"])
    return beat_grid(*onset_envelope(np.frombuffer(raw, np.float32)))


def cut_frames(length: float, cut: float, period: float, phase: float, fps: int) -> list[int]:
    """Frames per shot so every cut lands on a beat: shots last a whole number of beats."""
    step = max(1, round(cut / period)) * period
    bounds = [0]
    t = phase + step
    while t <= length + 1e-6:
        bounds.append(round(t * fps))
        t += step
    if len(bounds) == 1:
        bounds.append(round(length * fps))
    return [b - a for a, b in zip(bounds, bounds[1:], strict=False)]


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def _segment_cmd(shot: Shot, index: int, frames: int, start: float,
                 cfg: ReelForgeConfig, out: Path) -> list[str]:
    o = cfg.output
    look = build_look_filter(cfg.look)
    if shot.kind == "photo":
        # Ken Burns on a 2x canvas so the slow zoom doesn't jitter; alternate in and out.
        z = f"1+0.1*on/{frames}" if index % 2 == 0 else f"1.1-0.1*on/{frames}"
        vf = [scale_pad_filter(o.width * 2, o.height * 2, o.fit),
              f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
              f":d={frames}:s={o.width}x{o.height}:fps={o.fps}"]
        inputs = ["-i", str(shot.path)]
    else:
        vf = [HDR_TO_SDR if shot.hdr else "", f"fps={o.fps}",
              scale_pad_filter(o.width, o.height, o.fit),
              punch_in_filter(index, cfg.zoom, o.width, o.height),
              # A clip shorter than its slot holds its last frame.
              "tpad=stop_mode=clone:stop_duration=30"]
        inputs = ["-ss", f"{start:.3f}", "-i", str(shot.path)]
    vf += [look, "format=yuv420p"]
    return inputs + [
        "-vf", ",".join(f for f in vf if f), "-frames:v", str(frames), "-an",
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", str(out),
    ]


def render_trip(shots: list[Shot], frames: list[int], cfg: ReelForgeConfig,
                tmp: Path, verbose: bool = False) -> Path:
    """Render each shot, then join them so every cut lands on its beat. Returns a silent video."""
    o, tr = cfg.output, cfg.transitions
    td = round(tr.duration * o.fps) if tr.type != "none" else 0
    segs: list[Path] = []
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  BarColumn(), TimeElapsedColumn(), console=console, transient=True) as progress:
        task = progress.add_task("Rendering shots…", total=len(shots))
        for i, (shot, n) in enumerate(zip(shots, frames, strict=True)):
            # With transitions every shot but the last runs td frames long, so the
            # overlap eats the extra and each cut still lands on its beat.
            n_render = n + (td if i < len(shots) - 1 else 0)
            start = best_window(shot, n_render / o.fps) if shot.kind == "video" else 0.0
            seg = tmp / f"seg_{i:03d}.mp4"
            run_ffmpeg(_segment_cmd(shot, i, n_render, start, cfg, seg),
                       description=f"Render {shot.source.name}", verbose=verbose)
            segs.append(seg)
            progress.advance(task)

    out = tmp / "joined.mp4"
    encode = ["-c:v", o.codec, "-crf", str(o.crf), "-preset", o.preset,
              "-pix_fmt", o.pixel_format, "-r", str(o.fps), "-an",
              "-movflags", "+faststart", str(out)]
    if td and len(segs) > 1:
        durations = [(n + td) / o.fps for n in frames[:-1]] + [frames[-1] / o.fps]
        # Overlap exactly the td frames we added, not the unrounded config value.
        fc, label = build_xfade_filter(len(segs), durations,
                                       tr.model_copy(update={"duration": td / o.fps}))
        inputs = [a for s in segs for a in ("-i", str(s))]
        run_ffmpeg(inputs + ["-filter_complex", fc, "-map", f"[{label}]"] + encode,
                   description="Join shots with transitions", verbose=verbose)
    else:
        lst = tmp / "segments.txt"
        lst.write_text("".join(f"file '{s}'\n" for s in segs))
        run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst)] + encode,
                   description="Join shots", verbose=verbose)
    return out


def add_music(video: Path, music: Path, duration: float, cfg: ReelForgeConfig,
              out: Path, verbose: bool = False) -> None:
    a = cfg.audio
    fade = min(1.0, duration / 4)
    af = (f"{loudnorm_filter(a.loudness_target, a.true_peak, a.lra)},"
          f"afade=t=out:st={duration - fade:.3f}:d={fade:.3f}")
    run_ffmpeg(["-i", str(video), "-i", str(music), "-map", "0:v", "-map", "1:a",
                "-af", af, "-t", f"{duration:.3f}", "-c:v", "copy",
                "-c:a", cfg.output.audio_codec, "-b:a", cfg.output.audio_bitrate,
                "-movflags", "+faststart", str(out)],
               description="Add music", verbose=verbose)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_trip(cfg: ReelForgeConfig, dump: Path, output: Path, music: Path | None = None,
             verbose: bool = False) -> TripResult:
    t, fps = cfg.trip, cfg.output.fps
    with tempfile.TemporaryDirectory(prefix="reelforge_trip_") as tmpdir:
        tmp = Path(tmpdir)

        with StepLogger("Discover media", log):
            paths = discover_media(dump)
            taken = capture_times(paths)
            console.print(f"   {len(paths)} files")

        shots: list[Shot] = []
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TimeElapsedColumn(), console=console,
                      transient=True) as progress:
            task = progress.add_task("Scoring shots…", total=len(paths))
            for p in sorted(paths, key=taken.__getitem__):
                try:
                    if p.suffix.lower() in VIDEO_EXTS:
                        shots += score_video(p, taken[p])
                    elif shot := prepare_photo(p, taken[p], tmp):
                        shots.append(shot)
                except (RenderError, OSError, subprocess.CalledProcessError) as exc:
                    log.warning("Skipping %s: %s", p.name, str(exc).splitlines()[0])
                progress.advance(task)
        if not shots:
            raise NoClipsFoundError("None of the files could be read")

        with StepLogger("Find the beat", log):
            if music:
                period, phase = music_beat_grid(music, t.length)
                console.print(f"   {60 / period:.0f} BPM, first beat at {phase:.2f}s")
            else:
                period, phase = t.cut, 0.0
            frames = cut_frames(t.length, t.cut, period, phase, fps)

        picked = pick_shots(shots, len(frames), t.hook)
        if len(picked) < len(frames):
            log.warning("Only %d usable shots for %d beat slots — reel will be shorter",
                        len(picked), len(frames))
            frames = frames[:len(picked)]
        _print_plan(picked, frames, fps)

        with StepLogger("Render", log):
            silent = render_trip(picked, frames, cfg, tmp, verbose)

        duration = sum(frames) / fps
        output.parent.mkdir(parents=True, exist_ok=True)
        silent_path = output.with_name(f"{output.stem}_nomusic{output.suffix}")
        shutil.copy2(silent, silent_path)
        if music:
            add_music(silent, music, duration, cfg, output, verbose)
        else:
            shutil.copy2(silent, output)

    console.print(f"\n[bold green]✔ Trip reel:[/bold green] {output}")
    console.print(f"   No-music copy (add an Instagram song in the app): {silent_path}")
    console.print(f"   Shots: {len(picked)}  |  Duration: {duration:.1f}s")
    return TripResult(output, silent_path, duration, len(picked))


def _print_plan(shots: list[Shot], frames: list[int], fps: int) -> None:
    table = Table(title="Shot plan", show_lines=False)
    for col in ("#", "at", "len", "file", "kind", "score"):
        table.add_column(col)
    at = 0
    for i, (s, n) in enumerate(zip(shots, frames, strict=True), 1):
        name = s.source.name + (f" @{s.start:.0f}s" if s.kind == "video" else "")
        table.add_row(str(i), f"{at / fps:.2f}", f"{n / fps:.2f}", name, s.kind, f"{s.score:.2f}")
        at += n
    console.print(table)
