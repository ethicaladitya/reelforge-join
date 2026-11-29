"""Trip mode: a dump of travel clips and photos → beat-synced vertical reels.

Stages: discover media → order by capture time → score every photo and every few seconds of
video → Claude re-rates the best candidates and writes the words (optional) → get music (your
song, or a generated one) and track its beats → for each target length: pick shots for the
beat slots, frame them around the subject, render, join on the beats, add title, labels and
music.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .captions import CaptionBlock, generate_ass
from .config import ReelForgeConfig
from .exceptions import NoClipsFoundError, RenderError
from .ffmpeg_utils import HDR_TO_SDR, HDR_TRANSFERS, loudnorm_filter, probe, require_ffmpeg, run_ffmpeg, scale_pad_filter
from .framing import subject_x
from .logger import StepLogger, console
from .look import build_look_filter
from .free_music import find_track
from .music_gen import DEFAULT_BPM, DEFAULT_PROMPT, MusicGenError, generate_music
from .transcriber import Word
from .transitions import build_xfade_filter
from .trip_ai import DirectorError, TripBrief, direct
from .zoom import punch_in_filter

log = logging.getLogger("reelforge")

BASE_DIR = Path(__file__).parent.parent
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

SAMPLE_FPS = 4      # video frames scored per second
CHUNK = 6.0         # long videos are split into candidate shots of this many seconds
THUMB = 128         # scoring resolution (square, aspect ignored)
PHOTO_LIVELY = 0.3  # photos have no motion; this is their stand-in for the motion bonus
DUP_DIFF = 8.0      # mean 16x16 grey difference below which two shots count as duplicates
AI_CANDIDATES = 48  # most shots Claude sees (four contact sheets)
AI_FLOOR = 4        # shots Claude rates below this never fill a slot; the reel gets shorter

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
    best_t: float = 0.0  # time of the best frame (video)
    gps: str = ""        # "lat,lon" when the file has it
    label: str = ""      # on-screen label from Claude
    preview: Path | None = None  # colour JPEG Claude looks at
    thumb: np.ndarray = field(default_factory=lambda: np.zeros((16, 16), np.float32))
    frame_scores: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))


@dataclass
class Reel:
    length: float        # target length
    path: Path           # with music
    silent_path: Path    # without, for adding an Instagram song in the app
    duration: float
    shot_count: int


@dataclass
class TripResult:
    reels: list[Reel]
    caption_path: Path | None = None
    music_path: Path | None = None
    music_credit: str = ""   # attribution for a free (Openverse) track; also in the caption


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


def capture_info(paths: list[Path]) -> dict[Path, tuple[float, str]]:
    """(capture time, "lat,lon" or "") per file from EXIF/QuickTime tags via exiftool.

    Falls back to the file's mtime and no GPS.
    """
    info = {p: (p.stat().st_mtime, "") for p in paths}
    exiftool = shutil.which("exiftool")
    if not exiftool:
        log.warning("exiftool not found — ordering by file time (brew install exiftool)")
        return info
    by_name = {str(p): p for p in paths}
    # ponytail: one exiftool call for the whole dump; batch it if dumps reach ~10k files (ARG_MAX)
    r = subprocess.run(
        [exiftool, "-j", "-q", "-d", "%s", "-api", "QuickTimeUTC",
         "-DateTimeOriginal", "-CreationDate", "-CreateDate", "-GPSLatitude#", "-GPSLongitude#",
         *by_name],
        capture_output=True, text=True,
    )
    for row in json.loads(r.stdout or "[]"):
        p = by_name[row["SourceFile"]]
        taken = info[p][0]
        for tag in ("DateTimeOriginal", "CreationDate", "CreateDate"):
            value = str(row.get(tag, ""))
            if value.isdigit() and int(value) > 0:
                taken = float(value)
                break
        lat, lon = row.get("GPSLatitude"), row.get("GPSLongitude")
        gps = f"{lat:.4f},{lon:.4f}" if isinstance(lat, float | int) and isinstance(
            lon, float | int) else ""
        info[p] = (taken, gps)
    return info


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def frame_scores(frames: np.ndarray, motion: bool = True) -> np.ndarray:
    """Score grey frames (n, THUMB, THUMB): sharp, well exposed, moving but not shaky.

    ponytail: hand-tuned first pass; Claude re-rates the best of these when it's available.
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
            score=float(_window_mean(chunk, 6).max()), hdr=hdr, best_t=(i + best) / SAMPLE_FPS,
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
    return Shot(source=path, path=out, kind="photo", taken=taken, preview=out,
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


def _frame_jpeg(shot: Shot, t: float, out: Path, width: int) -> Path:
    vf = (HDR_TO_SDR + "," if shot.hdr else "") + f"scale={width}:-2"
    run_ffmpeg(["-ss", f"{t:.3f}", "-i", str(shot.path), "-frames:v", "1", "-vf", vf, str(out)],
               description=f"Grab a frame of {shot.source.name}")
    return out


def apply_brief(candidates: list[Shot], brief: TripBrief) -> None:
    """Claude's 1-10 score decides; the built-in score only breaks ties."""
    notes = {n.id: n for n in brief.shots}
    for i, s in enumerate(candidates, 1):
        note = notes.get(i)
        s.score = (note.score if note else 0) + s.score / 100
        s.label = note.label.strip()[:40] if note else ""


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
    """(beat period, first beat) of the constant-tempo grid that best fits the onsets.

    The period is the global tempo that track_beats then follows as it drifts.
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


def track_beats(env: np.ndarray, times: np.ndarray, period: float,
                tightness: float = 100.0) -> np.ndarray:
    """Beat times that follow the tempo as it speeds up or slows down.

    Dynamic programming (Ellis 2007, as in librosa.beat): each beat sits half to two
    periods after the previous one, with a log-Gaussian penalty for straying from *period*.
    """
    p = period / (times[1] - times[0])  # period in envelope frames
    win = np.exp(-0.5 * (np.arange(-p, p + 1) * 32 / p) ** 2)
    local = np.convolve(env / (env.std() + 1e-9), win, "same")
    lags = np.arange(max(1, round(p / 2)), round(2 * p) + 1)
    penalty = -tightness * np.log(lags / p) ** 2
    score = local.copy()
    back = np.full(len(local), -1)
    for i in range(int(lags[0]), len(local)):
        prev = i - lags
        ok = prev >= 0
        cand = score[prev[ok]] + penalty[ok]
        j = int(np.argmax(cand))
        score[i] += cand[j]
        back[i] = prev[ok][j]
    tail = max(1, round(p))
    i = len(score) - tail + int(np.argmax(score[-tail:]))
    beats: list[int] = []
    while i >= 0:
        beats.append(i)
        i = int(back[i])
    return np.asarray(times[np.array(beats[::-1])])


def music_beats(music: Path, seconds: float) -> np.ndarray:
    raw = _decode(["-t", f"{min(seconds + 10, 190):.0f}", "-i", str(music),
                   "-ac", "1", "-ar", str(_SR), "-f", "f32le"])
    env, times = onset_envelope(np.frombuffer(raw, np.float32))
    period, _ = beat_grid(env, times)
    return track_beats(env, times, period)


def cut_frames(length: float, cut: float, beats: np.ndarray, fps: int) -> list[int]:
    """Frames per shot so every cut lands on a beat: shots last a whole number of beats."""
    period = float(np.median(np.diff(beats))) if len(beats) > 1 else cut
    k = max(1, round(cut / period))
    bounds = [0] + [round(t * fps) for t in beats[k::k] if t <= length + 1e-6]
    if len(bounds) == 1:
        bounds.append(round(length * fps))
    return [b - a for a, b in zip(bounds, bounds[1:], strict=False)]


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def _segment_cmd(shot: Shot, index: int, frames: int, start: float, x_centre: float,
                 cfg: ReelForgeConfig, out: Path) -> list[str]:
    o = cfg.output
    look = build_look_filter(cfg.look)
    if shot.kind == "photo":
        # Ken Burns on a 2x canvas so the slow zoom doesn't jitter; alternate in and out.
        z = f"1+0.1*on/{frames}" if index % 2 == 0 else f"1.1-0.1*on/{frames}"
        vf = [scale_pad_filter(o.width * 2, o.height * 2, o.fit, x_centre),
              f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
              f":d={frames}:s={o.width}x{o.height}:fps={o.fps}"]
        inputs = ["-i", str(shot.path)]
    else:
        vf = [HDR_TO_SDR if shot.hdr else "", f"fps={o.fps}",
              scale_pad_filter(o.width, o.height, o.fit, x_centre),
              punch_in_filter(index, cfg.zoom, o.width, o.height),
              # A clip shorter than its slot holds its last frame.
              "tpad=stop_mode=clone:stop_duration=30"]
        inputs = ["-ss", f"{start:.3f}", "-i", str(shot.path)]
    vf += [look, "format=yuv420p"]
    return inputs + [
        "-vf", ",".join(f for f in vf if f), "-frames:v", str(frames), "-an",
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", str(out),
    ]


def _subject_x(shot: Shot, start: float, seconds: float, tmp: Path, index: int) -> float:
    """Where to centre a vertical crop of this shot (0.5 when nothing stands out)."""
    # ponytail: one frame mid-shot; track the subject per frame if people walk across the crop
    image = shot.path
    if shot.kind == "video":
        # A clip shorter than its slot ends early (tpad holds its last frame): stay inside it.
        t = min(start + seconds / 2, max(shot.start, shot.end - 1 / SAMPLE_FPS))
        try:
            image = _frame_jpeg(shot, t, tmp / f"frame_{index:03d}.jpg", 640)
        except RenderError:
            return 0.5
    x = subject_x(image)
    return 0.5 if x is None else min(max(x, 0.0), 1.0)


def _text_block(text: str, start: float, end: float) -> CaptionBlock:
    clean = text.replace("{", "(").replace("}", ")")  # braces are ASS override tags
    return CaptionBlock(words=[Word(w, start, end) for w in clean.split()], start=start, end=end)


def overlay_filter(shots: list[Shot], frames: list[int], cfg: ReelForgeConfig, title: str,
                   tmp: Path) -> str:
    """ASS filters for the title over the first shot and Claude's labels on theirs."""
    o, cap = cfg.output, cfg.captions
    at = np.concatenate([[0], np.cumsum(frames)]) / o.fps
    filters = []

    def ass(name: str, blocks: list[CaptionBlock], position: float, scale: float) -> None:
        c = cap.model_copy(deep=True)
        c.position, c.animation, c.highlight.enabled = position, "fade", False
        c.font.size = int(cap.font.size * scale)
        path = tmp / f"{name}.ass"
        generate_ass(blocks, c, path, o.width, o.height)
        f = f"ass=filename='{path}'"
        if (fonts := BASE_DIR / cap.fonts_dir).is_dir():
            f += f":fontsdir='{fonts}'"
        filters.append(f)

    if title.strip():
        ass("title", [_text_block(title, 0.15, at[1])], position=0.55, scale=1.3)
    if cfg.trip.labels:
        labels = [_text_block(s.label, at[i] + 0.1, at[i + 1]) for i, s in enumerate(shots)
                  if s.label and not (i == 0 and title.strip())]
        if labels:
            ass("labels", labels, position=0.74, scale=0.75)
    return ",".join(filters)


def render_trip(shots: list[Shot], frames: list[int], cfg: ReelForgeConfig,
                tmp: Path, title: str = "", verbose: bool = False) -> Path:
    """Render each shot, then join them so every cut lands on its beat. Returns a silent video."""
    o, tr = cfg.output, cfg.transitions
    tmp.mkdir(parents=True, exist_ok=True)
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
            x = _subject_x(shot, start, n_render / o.fps, tmp, i) if o.fit == "crop" else 0.5
            seg = tmp / f"seg_{i:03d}.mp4"
            run_ffmpeg(_segment_cmd(shot, i, n_render, start, x, cfg, seg),
                       description=f"Render {shot.source.name}", verbose=verbose)
            segs.append(seg)
            progress.advance(task)

    out = tmp / "joined.mp4"
    overlays = overlay_filter(shots, frames, cfg, title, tmp)
    encode = ["-c:v", o.codec, "-crf", str(o.crf), "-preset", o.preset,
              "-pix_fmt", o.pixel_format, "-r", str(o.fps), "-an",
              "-movflags", "+faststart", str(out)]
    if td and len(segs) > 1:
        durations = [(n + td) / o.fps for n in frames[:-1]] + [frames[-1] / o.fps]
        # Overlap exactly the td frames we added, not the unrounded config value.
        fc, label = build_xfade_filter(len(segs), durations,
                                       tr.model_copy(update={"duration": td / o.fps}))
        if overlays:
            fc, label = f"{fc};[{label}]{overlays}[vtext]", "vtext"
        inputs = [a for s in segs for a in ("-i", str(s))]
        run_ffmpeg(inputs + ["-filter_complex", fc, "-map", f"[{label}]"] + encode,
                   description="Join shots with transitions", verbose=verbose)
    else:
        lst = tmp / "segments.txt"
        lst.write_text("".join(f"file '{s}'\n" for s in segs))
        run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst)]
                   + (["-vf", overlays] if overlays else []) + encode,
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
    """Make one reel per length in ``cfg.trip.lengths`` from the photos and videos in *dump*.

    With several lengths the outputs are named ``<output stem>_<n>s``.
    """
    t, fps = cfg.trip, cfg.output.fps
    lengths = sorted(set(t.lengths))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = TripResult(reels=[])
    with tempfile.TemporaryDirectory(prefix="reelforge_trip_") as tmpdir:
        tmp = Path(tmpdir)

        with StepLogger("Discover media", log):
            paths = discover_media(dump)
            info = capture_info(paths)
            console.print(f"   {len(paths)} files")

        shots: list[Shot] = []
        with StepLogger("Score shots", log), Progress(
                SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                BarColumn(), TimeElapsedColumn(), console=console, transient=True) as progress:
            task = progress.add_task("Scoring shots…", total=len(paths))
            for p in sorted(paths, key=lambda p: info[p][0]):
                taken, gps = info[p]
                try:
                    if p.suffix.lower() in VIDEO_EXTS:
                        new = score_video(p, taken)
                    else:
                        new = [s] if (s := prepare_photo(p, taken, tmp)) else []
                except (RenderError, OSError, subprocess.CalledProcessError) as exc:
                    log.warning("Skipping %s: %s", p.name, str(exc).splitlines()[0])
                    new = []
                for s in new:
                    s.gps = gps
                shots += new
                progress.advance(task)
        if not shots:
            raise NoClipsFoundError("None of the files could be read")

        pool, brief = shots, None
        if t.ai:
            with StepLogger("Claude picks shots", log):
                candidates = pick_shots(shots, AI_CANDIDATES, hook=False)
                for i, s in enumerate(candidates):
                    if s.preview is None:
                        s.preview = _frame_jpeg(s, s.best_t, tmp / f"preview_{i:03d}.jpg", 480)
                try:
                    brief = direct(candidates, tmp)
                    apply_brief(candidates, brief)
                    rated = [s for s in candidates if s.score >= AI_FLOOR] or candidates
                    # Shots Claude didn't see only fill slots a long reel has left over.
                    seen = {id(s) for s in candidates}
                    rest = [s for s in shots if id(s) not in seen]
                    for s in rest:
                        s.score /= 100
                    pool = rated + rest
                    console.print(f"   “{brief.title}” — {len(brief.shots)} shots rated")
                except (DirectorError, subprocess.TimeoutExpired) as exc:
                    log.warning("Claude unavailable, using built-in scoring: %s", exc)

        if not music and t.free_music:
            with StepLogger("Find free music", log):
                mood = free_music_query(brief.music.prompt if brief else "")
                track = find_track(mood, lengths[-1] + 2, tmp / "music")
                if track:
                    music = output.with_name(f"{output.stem}_music{track.path.suffix}")
                    shutil.copy2(track.path, music)
                    result.music_path, result.music_credit = music, track.credit
                    console.print(f"   {track.credit}")
                else:
                    log.warning("No free track found%s",
                                "; generating one instead" if t.music_gen != "none"
                                else ", reels will be silent")

        if not music and t.music_gen != "none":
            with StepLogger("Make music", log):
                prompt, bpm = ((brief.music.prompt, brief.music.bpm) if brief
                               else (DEFAULT_PROMPT, DEFAULT_BPM))
                try:
                    generated = generate_music(t.music_gen, prompt, min(max(bpm, 70), 160),
                                               lengths[-1] + 4, tmp / "music")
                    music = output.with_name(f"{output.stem}_music{generated.suffix}")
                    shutil.copy2(generated, music)
                    result.music_path = music
                    console.print(f"   {t.music_gen}: {prompt} ({bpm} BPM)")
                except MusicGenError as exc:
                    log.warning("No music generated, reels will be silent: %s", exc)

        with StepLogger("Find the beat", log):
            if music:
                beats = music_beats(music, lengths[-1])
                tempo = 60 / float(np.median(np.diff(beats)))
                console.print(f"   {tempo:.0f} BPM, first beat at {beats[0]:.2f}s")
                if beats[-1] < lengths[-1] - 1:
                    log.warning("The song runs out after %.0fs; longer reels will stop there",
                                beats[-1])
            else:
                beats = np.arange(0, lengths[-1] + 2 * t.cut, t.cut)

        title = t.title or (brief.title if brief else "")
        for length in lengths:
            frames = cut_frames(length, t.cut, beats, fps)
            picked = pick_shots(pool, len(frames), t.hook)
            if len(picked) < len(frames):
                log.warning("Only %d usable shots for %d beat slots — reel will be shorter",
                            len(picked), len(frames))
                frames = frames[:len(picked)]
            _print_plan(picked, frames, fps, length)

            with StepLogger(f"Render {length:g}s reel", log):
                silent = render_trip(picked, frames, cfg, tmp / f"len{length:g}", title, verbose)

            duration = sum(frames) / fps
            path = output if len(lengths) == 1 else output.with_name(
                f"{output.stem}_{length:g}s{output.suffix}")
            silent_path = path.with_name(f"{path.stem}_nomusic{path.suffix}")
            shutil.copy2(silent, silent_path)
            if music:
                add_music(silent, music, duration, cfg, path, verbose)
            else:
                shutil.copy2(silent, path)
            result.reels.append(Reel(length, path, silent_path, duration, len(picked)))

    if brief or result.music_credit:
        # CC BY needs credit where the reel is posted, so it goes in the caption.
        text = caption_text(brief) if brief else ""
        if result.music_credit:
            text = f"{text.rstrip()}\n\n{result.music_credit}\n".lstrip()
        result.caption_path = output.with_name(f"{output.stem}_caption.txt")
        result.caption_path.write_text(text, encoding="utf-8")

    console.print("\n[bold green]✔ Trip reels:[/bold green]")
    for r in result.reels:
        console.print(f"   {r.duration:5.1f}s  {r.shot_count:2d} shots  {r.path}")
    console.print("   Each has a _nomusic copy for adding an Instagram song in the app.")
    if result.caption_path:
        console.print(f"   Caption, hashtags and song ideas: {result.caption_path}")
    return result


def free_music_query(prompt: str) -> str:
    """A short search for Openverse from Claude's music brief: "upbeat acoustic folk, warm…"
    → "upbeat acoustic folk". Without a brief, something that suits most trips."""
    words = re.findall(r"[A-Za-z][A-Za-z-]+", prompt.split(",")[0])
    return " ".join(words[:3]).lower() or "upbeat travel"


def caption_text(brief: TripBrief) -> str:
    tags = " ".join("#" + h.lstrip("#").replace(" ", "") for h in brief.hashtags)
    songs = "\n".join(f"  - {s}" for s in brief.music.instagram_songs)
    return (f"{brief.post_caption}\n\n{tags}\n\n"
            f"Songs to try in Instagram's library:\n{songs}\n\n"
            f"Music brief ({brief.music.bpm} BPM): {brief.music.prompt}\n")


def _print_plan(shots: list[Shot], frames: list[int], fps: int, length: float) -> None:
    table = Table(title=f"Shot plan — {length:g}s", show_lines=False)
    for col in ("#", "at", "len", "file", "kind", "score", "label"):
        table.add_column(col)
    at = 0
    for i, (s, n) in enumerate(zip(shots, frames, strict=True), 1):
        name = s.source.name + (f" @{s.start:.0f}s" if s.kind == "video" else "")
        table.add_row(str(i), f"{at / fps:.2f}", f"{n / fps:.2f}", name, s.kind,
                      f"{s.score:.2f}", s.label)
        at += n
    console.print(table)
