"""Audio processing: loudness normalization, ducking, fades."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import AudioConfig, MusicConfig
from .ffmpeg_utils import loudnorm_filter, run_ffmpeg

log = logging.getLogger("reelforge")


def normalize_audio(input_path: Path, output_path: Path, cfg: AudioConfig) -> None:
    """Two-pass EBU R128 loudness normalization via FFmpeg loudnorm."""
    filter_str = loudnorm_filter(cfg.loudness_target, cfg.true_peak, cfg.lra)

    run_ffmpeg(
        [
            "-i", str(input_path),
            "-af", filter_str,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            str(output_path),
        ],
        description=f"Normalize audio for {input_path.name}",
    )


def build_mix_graph(total_duration: float, music_cfg: MusicConfig, with_music: bool,
                    sfx_input: str | None = None) -> str:
    """Filter graph that mixes the voice track with a ducked music bed, ending in ``[mix]``.

    Inputs: ``[0:a]`` the voice (the edited reel's own audio), ``[1:a]`` the music, already
    looped long enough (``-stream_loop -1``). The music is levelled to ``music_cfg.level`` LUFS,
    faded, and dipped by about ``duck_db`` whenever the voice is active, using the voice itself
    as the sidechain key. That needs no transcript, so it works with captions off, and it
    glides instead of switching.
    """
    voice = "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    # Sound effects join after the ducking, so they never make the music dip.
    sfx = f";[{sfx_input}]{fmt}[sfx]" if sfx_input else ""
    if not with_music:
        if sfx_input:
            return (f"{voice}[voice]{sfx};"
                    "[voice][sfx]amix=inputs=2:normalize=0:duration=first:dropout_transition=0[mix]")
        return f"{voice}[mix]"
    t = max(total_duration, 0.1)
    fade_out = min(music_cfg.fade_out, t / 2)
    fade_in = min(music_cfg.fade_in, t / 2)
    # Speech at -14 LUFS keys the detector roughly 14 dB over a -30 dBFS threshold, so this
    # ratio gives about duck_db of gain reduction while someone talks.
    over = 14.0
    duck = min(max(music_cfg.duck_db, 1.0), over - 1.0)
    ratio = min(max(over / (over - duck), 1.2), 20.0)
    mix = ("[voice][ducked][sfx]amix=inputs=3" if sfx_input else "[voice][ducked]amix=inputs=2")
    return (
        f"{voice},asplit=2[voice][key];"
        f"[1:a]{fmt},atrim=0:{t:.3f},asetpts=PTS-STARTPTS,"
        f"loudnorm=I={music_cfg.level}:TP=-3:LRA=11,aresample=48000,"
        f"afade=t=in:st=0:d={fade_in:.2f},"
        f"afade=t=out:st={max(0.0, t - fade_out):.3f}:d={fade_out:.2f}[bed];"
        f"[bed][key]sidechaincompress=threshold=0.0316:ratio={ratio:.2f}:"
        f"attack=25:release=500:knee=4[ducked]{sfx};"
        f"{mix}:normalize=0:duration=first:dropout_transition=0[mix]"
    )


def master_filter(cfg: AudioConfig, measured: dict[str, float] | None = None) -> str:
    """Final loudness master on ``[mix]``, ending in ``[aout]``.

    Without *measured* it is the measuring pass (prints JSON stats); with the stats of that
    pass it applies a linear gain to land on ``cfg.loudness_target`` at ``cfg.true_peak``.
    """
    base = f"loudnorm=I={cfg.loudness_target}:TP={cfg.true_peak}:LRA={cfg.lra}"
    if measured is None:
        return f"[mix]{base}:print_format=json[aout]"
    m = measured
    if m["input_i"] == float("-inf"):  # a silent reel: nothing to level
        return "[mix]anull[aout]"
    return (
        f"[mix]{base}:measured_I={m['input_i']:.2f}:measured_TP={m['input_tp']:.2f}:"
        f"measured_LRA={m['input_lra']:.2f}:measured_thresh={m['input_thresh']:.2f}:"
        f"offset={m['target_offset']:.2f}:linear=true:print_format=none,aresample=48000[aout]"
    )


VOICE_CLEANUP_FILTER = (
    "highpass=f=80,"
    "afftdn=nr=8:nf=-44:tn=1,"
    "equalizer=f=260:t=q:w=1.0:g=-2.2,"
    "equalizer=f=4200:t=q:w=1.2:g=2.2,"
    "treble=g=1.5:f=9000,"
    "acompressor=threshold=-22dB:ratio=3:attack=6:release=120:makeup=2.5,"
    "deesser=i=0.35,"
    # The chain (afftdn) delays audio by 25 ms; trim it back off to keep lip sync.
    "atrim=start=0.025,asetpts=PTS-STARTPTS,apad=pad_dur=0.025"
)
"""Rumble cut, light denoise, mud cut, presence lift, air, gentle compression, de-ess."""


def audio_fade_filter(duration: float, fade_ms: int = 80) -> str:
    """Return an FFmpeg audio filter adding tiny fades at clip boundaries."""
    fade_s = fade_ms / 1000.0
    return (
        f"afade=t=in:st=0:d={fade_s},"
        f"afade=t=out:st={max(0, duration - fade_s):.4f}:d={fade_s}"
    )
