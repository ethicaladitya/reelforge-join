"""Main rendering pipeline — orchestrates all processing stages.

Discover → probe & find pauses → cut & grade each clip (jump cuts, punch-ins, grade, voice
cleanup) → transcribe the cut clips → end card → captions → one composite/export pass (cuts or
transitions, drift, captions, overlays) → mix the ducked music bed and master to -14 LUFS.

Intermediates are near-lossless with PCM audio, so the export is the only lossy video encode.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from .audio_processor import VOICE_CLEANUP_FILTER, audio_fade_filter, build_mix_graph, master_filter
from .broll import Cutaway, fetch_cutaways
from .broll import available as broll_available
from .captions import CaptionBlock, build_caption_blocks, generate_ass
from .clip_discovery import discover_clips
from .config import EXTRA_FORMATS, ReelForgeConfig
from .end_card import render_end_card
from .exceptions import RenderError
from .ffmpeg_utils import (
    HDR_TO_SDR,
    HDR_TRANSFERS,
    INTERMEDIATE_ARGS,
    export_audio_args,
    export_video_args,
    loudnorm_filter,
    measure_loudness,
    probe,
    run_ffmpeg,
    scale_pad_filter,
)
from .logger import StepLogger, console
from .look import build_look_filter
from .music_bed import MusicBed
from .reel_ai import ReviewResult, review_reel, write_outputs
from .sfx import Accent, plan_accents, render_track
from .silence import compute_keep_segments
from .transcriber import Transcript, Word, transcribe
from .transitions import build_audio_crossfade, build_xfade_filter
from .watermark import logo_filter_inputs, watermark_filter_inputs
from .zoom import build_zoom_filter, punch_in_filter

log = logging.getLogger("reelforge")

MAIN = "9:16"
JOIN_FADE = 0.012  # seconds of audio fade at each jump cut, so cuts don't click


@dataclass
class ClipMeta:
    path: Path
    duration: float
    segments: list[tuple[float, float]]  # stretches of the source to keep, in seconds
    transcript: Transcript | None = None
    hdr: bool = False
    has_audio: bool = True

    @property
    def trimmed_duration(self) -> float:
        return sum(b - a for a, b in self.segments)


@dataclass
class PipelineResult:
    output_path: Path
    total_duration: float
    clip_count: int
    word_count: int
    music: str = "none"
    review: dict | None = None        # hook check, Claude's notes, post copy (reel_ai.ReviewResult)
    caption_path: Path | None = None  # ready-to-paste post caption + hashtags
    music_credit: str = ""            # attribution for a free (Openverse) track
    extra_outputs: dict[str, Path] = field(default_factory=dict)  # "4:5" / "1:1" → file


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------




class ReelPipeline:
    """Orchestrates the full clip-to-reel rendering pipeline."""

    def __init__(
        self,
        cfg: ReelForgeConfig,
        *,
        clips_dir: Path | None = None,
        output_path: Path | None = None,
        music_path: Path | None = None,
        verbose: bool = False,
        base_dir: Path | None = None,
        hook_title: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.hook_title = hook_title  # fixed on-screen hook line (Script mode); else Claude's
        self.verbose = verbose
        self.base_dir = base_dir or Path.cwd()
        self.clips_dir = clips_dir or (self.base_dir / cfg.clips.directory)
        self.output_path = output_path or (self.base_dir / "output" / "final_reel.mp4")
        song = music_path or (Path(cfg.music.path).expanduser() if cfg.music.path else None)
        if song and not song.is_absolute():
            song = self.base_dir / song
        self.music = MusicBed(cfg.music, self.base_dir, song)

    # ------------------------------------------------------------------

    def run(self) -> PipelineResult:
        captions_on = self.cfg.captions.enabled
        end_card_on = self.cfg.brand.end_card.enabled
        with tempfile.TemporaryDirectory(prefix="reelforge_") as tmpdir:
            tmp = Path(tmpdir)

            with StepLogger("Discover clips", log):
                clips_paths = discover_clips(self.clips_dir, self.cfg.clips)

            with StepLogger("Probe & trim silence", log):
                metas = self._probe_and_trim(clips_paths)

            card = self.cfg.brand.end_card.duration if end_card_on else 0.0
            self.music.start(sum(m.trimmed_duration for m in metas) + card, tmp / "music")

            with StepLogger("Cut & grade clips", log):
                clips = self._cut_and_grade(metas, tmp)

            review_on = self.cfg.review.enabled
            if captions_on or review_on:
                with StepLogger("Transcribe audio", log):
                    self._transcribe_clips(clips)

            review = None
            cutaways: list[Cutaway] = []
            if review_on:
                with StepLogger("Review with Claude", log):
                    review = self._review(clips)
                picks = review.review.broll if review.review else []
                if picks:
                    with StepLogger("Fetch B-roll", log):
                        cutaways = fetch_cutaways(picks, self.cfg, tmp / "broll", self.verbose)

            has_card = False
            if end_card_on:
                with StepLogger("Render end card", log):
                    ec = self._end_card(clips[-1].path, tmp)
                    if ec:
                        clips.append(ec)
                        has_card = True

            title = self.hook_title or (
                review.review.hook_title
                if review and review.review and self.cfg.review.hook_title else "")
            # Text is drawn per format, so captions and the title sit right in 4:5 and 1:1 too.
            texts: dict[str, list[Path]] = {}
            for fmt, (w, h) in self._formats().items():
                tag = fmt.replace(":", "x")
                paths: list[Path] = []
                if captions_on:
                    with StepLogger("Write captions", log) if fmt == MAIN else _quiet():
                        cap = self._write_captions(clips, tmp, w, h, tag)
                    paths += [cap] if cap else []
                if title.strip():
                    hook = self._hook_title(title, tmp, w, h, tag)
                    paths += [hook] if hook else []
                texts[fmt] = paths

            starts = self._timeline_starts(clips)
            cut_times = starts[1:-1] if has_card else starts[1:]
            accents = plan_accents(title=bool(title.strip()) and self.cfg.sfx.enabled,
                                   cutaway_starts=[c.start for c in cutaways],
                                   cut_times=cut_times, on_cuts=self.cfg.sfx.on_cuts)
            if not self.cfg.sfx.enabled:
                accents = []

            with StepLogger("Composite & export", log):
                videos, voice = self._composite(clips, texts, tmp, cutaways)

            with StepLogger("Mix music & master", log):
                final = self._mix_and_master(videos[MAIN], voice, tmp, accents)

            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final, self.output_path)
            extra_outputs = {}
            for fmt, video in videos.items():
                if fmt != MAIN:
                    dest = self.output_path.with_name(
                        f"{self.output_path.stem}_{fmt.replace(':', 'x')}.mp4")
                    run_ffmpeg(["-i", str(video), "-i", str(final), "-map", "0:v", "-map", "1:a",
                                "-c", "copy", "-movflags", "+faststart", str(dest)],
                               description=f"Export {fmt}", verbose=self.verbose)
                    extra_outputs[fmt] = dest
            total_dur = probe(self.output_path).duration
            caption_path = None
            if review:
                _, caption_path = write_outputs(review, self.output_path)
            credit = self.music.credit
            if credit:
                self.output_path.with_name(f"{self.output_path.stem}_credits.txt").write_text(
                    credit + "\n", encoding="utf-8")
                # CC BY needs the credit where the reel is posted, review or not.
                if caption_path:
                    caption_path.write_text(caption_path.read_text() + f"\n{credit}\n",
                                            encoding="utf-8")
                else:
                    caption_path = self.output_path.with_name(
                        f"{self.output_path.stem}_caption.txt")
                    caption_path.write_text(credit + "\n", encoding="utf-8")

        word_count = sum(len(c.transcript.all_words) for c in clips if c.transcript is not None)
        console.print(f"\n[bold green]✔ Reel rendered:[/bold green] {self.output_path}")
        console.print(
            f"   Clips: {len(metas)}  |  Duration: {total_dur:.1f}s  |  Words: {word_count}"
            f"  |  Music: {self.music.source}"
        )
        return PipelineResult(
            output_path=self.output_path,
            total_duration=total_dur,
            clip_count=len(metas),
            word_count=word_count,
            music=self.music.source,
            review=review.to_dict() if review else None,
            caption_path=caption_path,
            music_credit=credit,
            extra_outputs=extra_outputs,
        )

    # ------------------------------------------------------------------
    # Stage implementations
    # ------------------------------------------------------------------

    def _probe_and_trim(self, paths: list[Path]) -> list[ClipMeta]:
        metas: list[ClipMeta] = []
        for path in paths:
            info = probe(path)
            dur = info.duration
            segments = compute_keep_segments(path, self.cfg.silence, dur)
            hdr = bool(info.video and info.video.color_transfer in HDR_TRANSFERS)
            meta = ClipMeta(path=path, duration=dur, segments=segments, hdr=hdr,
                            has_audio=info.audio is not None)
            metas.append(meta)
            log.info("%s: %.1fs → %.1fs, %d jump cut(s)%s", path.name, dur,
                     meta.trimmed_duration, len(segments) - 1, ", HDR → SDR" if hdr else "")
        return metas

    def _cut_and_grade(self, metas: list[ClipMeta], tmp: Path) -> list[ClipMeta]:
        """Per clip, one pass: tone-map, fill the frame, grade, cut the pauses (punching in on
        every other cut), clean and level the voice. Writes near-lossless intermediates."""
        out: list[ClipMeta] = []
        shot = 0  # counts cuts across the whole reel, so punch-ins alternate over clip joins
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Cutting & grading…", total=len(metas))
            for i, meta in enumerate(metas):
                out_path = tmp / f"clip_{i:03d}.mkv"
                graph, shot = self._clip_graph(meta, shot)
                inputs = ["-i", str(meta.path)]
                if not meta.has_audio:
                    inputs += ["-f", "lavfi", "-t", f"{meta.duration:.3f}",
                               "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
                run_ffmpeg(
                    inputs + ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
                              *INTERMEDIATE_ARGS, str(out_path)],
                    description=f"Cut & grade {meta.path.name}",
                    verbose=self.verbose,
                )
                dur = probe(out_path).duration
                out.append(ClipMeta(path=out_path, duration=dur, segments=[(0.0, dur)]))
                progress.advance(task)
        return out

    def _clip_graph(self, meta: ClipMeta, shot: int) -> tuple[str, int]:
        o = self.cfg.output
        a = self.cfg.audio
        n = len(meta.segments)
        pre = HDR_TO_SDR + "," if meta.hdr else ""
        post = ",".join(f for f in (build_look_filter(self.cfg.look), f"fps={o.fps}") if f)
        fit = scale_pad_filter(o.width, o.height, o.fit)
        audio_in = "[0:a]" if meta.has_audio else "[1:a]"
        aformat = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"

        parts = [f"[0:v]{pre}{fit},{post}" + (f",split={n}" if n > 1 else "")
                 + "".join(f"[s{k}]" for k in range(n))]
        parts.append(f"{audio_in}{aformat}" + (f",asplit={n}" if n > 1 else "")
                     + "".join(f"[t{k}]" for k in range(n)))
        joins: list[str] = []
        for k, (start, end) in enumerate(meta.segments):
            punch = punch_in_filter(shot, self.cfg.zoom, o.width, o.height)
            shot += 1
            parts.append(f"[s{k}]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS"
                         + (f",{punch}" if punch else "") + f",setsar=1[v{k}]")
            seg = end - start
            fade = min(JOIN_FADE, seg / 4)
            parts.append(f"[t{k}]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS,"
                         f"afade=t=in:d={fade:.3f},"
                         f"afade=t=out:st={max(0.0, seg - fade):.3f}:d={fade:.3f}[a{k}]")
            joins.append(f"[v{k}][a{k}]")
        voice = loudnorm_filter(a.loudness_target, a.true_peak, a.lra) + ",aresample=48000"
        if a.voice_cleanup:
            voice = f"{VOICE_CLEANUP_FILTER},{voice}"
        parts.append(f"{''.join(joins)}concat=n={n}:v=1:a=1[vout][acat]")
        parts.append(f"[acat]{voice},{audio_fade_filter(meta.trimmed_duration)}[aout]")
        return ";".join(parts), shot

    def _transcribe_clips(self, clips: list[ClipMeta]) -> None:
        """Transcribe the cut, cleaned clips, so word times already match the edit."""
        for clip, start in zip(clips, self._timeline_starts(clips), strict=True):
            clip.transcript = transcribe(clip.path, self.cfg.captions).offset(start)

    def _timeline_starts(self, clips: list[ClipMeta]) -> list[float]:
        """Where each clip starts in the finished reel (transitions overlap neighbours)."""
        overlap = 0.0 if self.cfg.transitions.type == "none" else self.cfg.transitions.duration
        starts, t = [], 0.0
        for c in clips:
            starts.append(t)
            t += c.trimmed_duration - overlap
        return starts

    def _formats(self) -> dict[str, tuple[int, int]]:
        """Output sizes: the main 9:16 frame, plus any extra formats (same width)."""
        o = self.cfg.output
        sizes = {MAIN: (o.width, o.height)}
        for fmt in o.extra_formats:
            a, b = EXTRA_FORMATS[fmt]
            sizes[fmt] = (o.width, int(o.width * b / a) // 2 * 2)
        return sizes

    def _review(self, clips: list[ClipMeta]) -> ReviewResult:
        """Hook/pacing check and post copy; asks for B-roll picks when Pexels is set up."""
        spoken = [c.transcript for c in clips if c.transcript is not None]
        duration = self._timeline_starts(clips)[-1] + clips[-1].trimmed_duration
        n = self.cfg.review.broll_max if self.cfg.review.broll and broll_available() else 0
        if self.cfg.review.broll and not n:
            log.info("No B-roll: set PEXELS_API_KEY (free at pexels.com/api) to enable it")
        return review_reel(spoken, duration, broll=n)

    def _hook_title(self, text: str, tmp: Path, width: int = 0, height: int = 0,
                    tag: str = "9x16") -> Path | None:
        """ASS file with the hook line over the first ~2.6 s, high in the frame on a soft card,
        springing in."""
        clean = text.replace("{", "(").replace("}", ")").strip()
        if not clean:
            return None
        cap = self.cfg.captions.model_copy(deep=True)
        # Above the eyes: in a talking head the face starts around 20% down the frame.
        # Bottom of the title sits at 18% (9:16) or 20% (4:5, 1:1) of the height.
        tall = (height or self.cfg.output.height) / (width or self.cfg.output.width) > 1.5
        cap.position, cap.animation, cap.highlight.enabled = (0.18 if tall else 0.2), "pop", False
        cap.active_word = False
        cap.font.size = int(cap.font.size * 1.1)
        cap.box, cap.box_color, cap.box_opacity = True, "#101014", 0.6
        cap.uppercase = False
        block = CaptionBlock(words=[Word(w, 0.1, 2.7) for w in clean.split()], start=0.1, end=2.7)
        path = tmp / f"hook_title_{tag}.ass"
        generate_ass([block], cap, path, width or self.cfg.output.width,
                     height or self.cfg.output.height)
        return path

    def _end_card(self, last_clip: Path, tmp: Path) -> ClipMeta | None:
        frame = tmp / "last_frame.png"
        try:
            run_ffmpeg(["-sseof", "-0.5", "-i", str(last_clip), "-frames:v", "1", str(frame)],
                       description="Grab last frame", verbose=self.verbose)
        except RenderError:
            frame = None  # type: ignore[assignment]
        ec_path = tmp / "end_card.mkv"
        render_end_card(self.cfg.brand, self.cfg.output, ec_path, frame,
                        accent=self.cfg.captions.highlight.color)
        if not ec_path.exists():
            return None
        d = self.cfg.brand.end_card.duration
        return ClipMeta(path=ec_path, duration=d, segments=[(0.0, d)])

    def _write_captions(self, clips: list[ClipMeta], tmp: Path, width: int = 0, height: int = 0,
                        tag: str = "9x16") -> Path | None:
        segments = [s for c in clips if c.transcript is not None for s in c.transcript.segments]
        blocks = build_caption_blocks(Transcript(segments=segments), self.cfg.captions)
        if not blocks:
            log.warning("No speech found — no captions")
            return None
        ass_path = tmp / f"captions_{tag}.ass"
        generate_ass(blocks, self.cfg.captions, ass_path, width or self.cfg.output.width,
                     height or self.cfg.output.height)
        return ass_path

    def _composite(self, clips: list[ClipMeta], texts: dict[str, list[Path]], tmp: Path,
                   cutaways: list[Cutaway] | None = None) -> tuple[dict[str, Path], Path]:
        """One pass: join the clips (hard cuts or transitions), drift, cutaways, then per output
        format a crop, its captions/title and the overlays, exported with the final video
        settings. *texts* maps each format ("9:16", "4:5", "1:1") to its ASS files. The voice
        track goes to a WAV for mastering."""
        o = self.cfg.output
        n = len(clips)
        cutaways = cutaways or []
        durations = [c.trimmed_duration for c in clips]
        inputs: list[str] = []
        for c in clips:
            inputs += ["-i", str(c.path)]

        if self.cfg.transitions.type == "none" or n == 1:
            parts = ["".join(f"[{i}:v][{i}:a]" for i in range(n))
                     + f"concat=n={n}:v=1:a=1[vcat][acat]"]
        else:
            v_fc, v_out = build_xfade_filter(n, durations, self.cfg.transitions)
            a_fc, a_out = build_audio_crossfade(n, durations, self.cfg.transitions.duration)
            parts = [v_fc.replace(f"[{v_out}]", "[vcat]"), a_fc.replace(f"[{a_out}]", "[acat]")]

        total = self._timeline_starts(clips)[-1] + durations[-1]
        zoom = (build_zoom_filter(total, self.cfg.zoom, o.width, o.height)
                if self.cfg.zoom.enabled else "null")
        parts.append(f"[vcat]{zoom}[vz]")
        # Cutaways sit over the speaker (the voice carries on); text goes on top of them.
        base = "vz"
        for k, c in enumerate(cutaways):
            inputs += ["-i", str(c.path)]
            parts.append(f"[{n + k}:v]setpts=PTS-STARTPTS+{c.start:.3f}/TB[b{k}]")
            parts.append(f"[{base}][b{k}]overlay=eof_action=pass:"
                         f"enable='between(t,{c.start:.3f},{c.end:.3f})'[bo{k}]")
            base = f"bo{k}"

        sizes = self._formats()
        formats = list(sizes)
        if len(formats) > 1:
            parts.append(f"[{base}]split={len(formats)}" + "".join(f"[f{k}]" for k in range(len(formats))))
            heads = [f"f{k}" for k in range(len(formats))]
        else:
            heads = [base]
        fonts_dir = self.base_dir / self.cfg.captions.fonts_dir
        next_input = n + len(cutaways)
        extra: list[str] = []
        outputs: list[str] = []
        videos: dict[str, Path] = {}
        for k, fmt in enumerate(formats):
            w, h = sizes[fmt]
            chain = []
            if (w, h) != (o.width, o.height):
                # Faces sit high in a vertical talking head: crop from near the top so the
                # head keeps its headroom and the title has space above the eyes.
                chain.append(f"crop={w}:{h}:(iw-{w})/2:(ih-{h})*0.25")
            for path in texts.get(fmt, []):
                ass = f"ass=filename='{path}'"
                if fonts_dir.is_dir():
                    ass += f":fontsdir='{fonts_dir}'"
                chain.append(ass)
            parts.append(f"[{heads[k]}]{','.join(chain) or 'null'}[t{k}]")
            label, more = self._overlays(f"t{k}", next_input, parts, suffix=str(k))
            next_input += len(more) // 2
            extra += more
            parts.append(f"[{label}]format=yuv420p,setparams=range=tv:color_primaries=bt709:"
                         f"color_trc=bt709:colorspace=bt709[vout{k}]")
            videos[fmt] = tmp / f"video_{fmt.replace(':', 'x')}.mp4"
            outputs += ["-map", f"[vout{k}]", "-an", *export_video_args(o), str(videos[fmt])]

        voice = tmp / "voice.wav"
        run_ffmpeg(
            inputs + extra + ["-filter_complex", ";".join(parts)] + outputs + [
                "-map", "[acat]", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(voice),
            ],
            description="Composite & export",
            verbose=self.verbose,
        )
        return videos, voice

    def _overlays(self, label: str, first_input: int, parts: list[str],
                  suffix: str = "") -> tuple[str, list[str]]:
        """Add watermark/logo overlay chains to *parts*; return the output label and inputs."""
        extra: list[str] = []
        wm = watermark_filter_inputs(self.cfg.watermark, self.base_dir)
        if wm:
            wm_inputs, chain = wm
            idx = first_input + len(extra) // 2
            parts.append(chain.replace("[wm_in]", f"[{idx}:v]").replace("[base]", f"[{label}]")
                         .replace("[wm]", f"[wm{suffix}]")
                         .replace("[with_wm]", f"[with_wm{suffix}]"))
            extra += wm_inputs
            label = f"with_wm{suffix}"
        logo = logo_filter_inputs(self.cfg.logo, self.base_dir, self.cfg.output.width)
        if logo:
            logo_inputs, chain = logo
            idx = first_input + len(extra) // 2
            parts.append(chain.replace("[logo_in]", f"[{idx}:v]").replace("[prev]", f"[{label}]")
                         .replace("[logo]", f"[logo{suffix}]")
                         .replace("[with_logo]", f"[with_logo{suffix}]"))
            extra += logo_inputs
            label = f"with_logo{suffix}"
        return label, extra

    def _mix_and_master(self, video: Path, voice: Path, tmp: Path,
                        accents: list[Accent] | None = None) -> Path:
        """Mix the ducked music bed under the voice, measure, and master to the loudness target
        (two-pass loudnorm, linear gain). Muxes with the exported video stream copied."""
        total = probe(video).duration
        music = self.music.result()
        audio_inputs = ["-i", str(voice)]
        if music:
            audio_inputs += ["-stream_loop", "-1", "-i", str(music)]
        sfx = render_track(accents or [], total, tmp / "sfx.wav", self.cfg.sfx.level)
        sfx_input = None
        if sfx:
            sfx_input = f"{len(audio_inputs) // 2 if not music else 2}:a"
            audio_inputs += ["-i", str(sfx)]
            log.info("Sound accents: %s", ", ".join(f"{a.kind} @ {a.at:.1f}s" for a in accents or []))
        mix = build_mix_graph(total, self.cfg.music, music is not None, sfx_input)

        stats = measure_loudness(
            audio_inputs + ["-filter_complex", f"{mix};{master_filter(self.cfg.audio)}",
                            "-map", "[aout]", "-t", f"{total:.3f}"])
        log.info("Mix measured %.1f LUFS, %.1f dBTP → mastering to %.1f LUFS",
                 stats["input_i"], stats["input_tp"], self.cfg.audio.loudness_target)

        video_idx = (2 if music else 1) + (1 if sfx else 0)
        output = tmp / "final.mp4"
        run_ffmpeg(
            audio_inputs + ["-i", str(video),
                            "-filter_complex", f"{mix};{master_filter(self.cfg.audio, stats)}",
                            "-map", f"{video_idx}:v", "-map", "[aout]",
                            "-c:v", "copy", *export_audio_args(self.cfg.output),
                            "-t", f"{total:.3f}", "-movflags", "+faststart", str(output)],
            description="Mix music & master",
            verbose=self.verbose,
        )
        return output


class _quiet:
    """A no-op stand-in for StepLogger, so a step is logged once, not once per format."""

    def __enter__(self) -> _quiet:
        return self

    def __exit__(self, *_: object) -> None:
        pass
