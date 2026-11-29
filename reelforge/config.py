"""Configuration models and loader for ReelForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

MUSIC_ENGINES = ("none", "acestep", "lyria")
EXTRA_FORMATS = {"4:5": (4, 5), "1:1": (1, 1)}  # cropped from the 9:16 edit, captions refitted


class FontConfig(BaseModel):
    family: str = "Montserrat-Bold"
    size: int = 68
    color: str = "#FFFFFF"
    stroke_color: str = "#000000"
    stroke_width: int = 4


class HighlightConfig(BaseModel):
    enabled: bool = True
    color: str = "#FFD400"
    keywords: list[str] = Field(default_factory=list)
    numbers: bool = False  # also highlight any word containing a digit (₹5000, 20%, 2025)


class CaptionConfig(BaseModel):
    enabled: bool = True
    model: str = "base"
    language: str = "en"
    font: FontConfig = Field(default_factory=FontConfig)
    position: float = 0.78
    max_chars_per_line: int = 22
    words_per_block: int = 4
    highlight: HighlightConfig = Field(default_factory=HighlightConfig)
    bold: bool = True
    uppercase: bool = False
    shadow: int = 0              # drop-shadow depth in px (0 = none)
    box: bool = False            # draw a translucent box behind each caption
    box_color: str = "#000000"
    box_opacity: float = 0.55
    animation: str = "none"      # none | pop | fade: how each caption page enters
    active_word: bool = True     # the word being spoken takes the highlight colour
    fonts_dir: str = "assets/fonts"  # drop .ttf/.otf files here to use them by family name

    @field_validator("animation")
    @classmethod
    def validate_animation(cls, v: str) -> str:
        allowed = {"none", "pop", "fade"}
        if v not in allowed:
            raise ValueError(f"captions.animation must be one of {allowed}")
        return v


class MusicConfig(BaseModel):
    enabled: bool = True     # a bed under every reel: your song, the library, free music, generated
    path: str | None = None  # a specific song (the upload, or --music)
    library: str = "assets/music"  # drop royalty-free tracks here; one is picked per reel
    free: bool = True        # else a CC0 / CC BY instrumental from Openverse (credited)
    mood: str = "chill"      # Openverse search word: chill, upbeat, ambient, electronic, acoustic…
    generate: str = "none"   # none | acestep | lyria: only if the steps above found nothing
    prompt: str = (
        "minimal modern instrumental bed for a spoken social video, soft muted drums, warm keys, "
        "round subtle bass, steady and unobtrusive, no lead melody"
    )
    bpm: int = 92
    level: float = -24.0     # music loudness in LUFS before ducking (voice sits at audio.loudness_target)
    duck_db: float = 8.0     # how far the music dips while someone speaks
    fade_in: float = 0.5
    fade_out: float = 1.5

    @field_validator("generate")
    @classmethod
    def validate_generate(cls, v: str) -> str:
        if v not in MUSIC_ENGINES:
            raise ValueError(f"music.generate must be one of {MUSIC_ENGINES}")
        return v


class SfxConfig(BaseModel):
    enabled: bool = True     # synthesized accents: a pop on the hook title, whooshes into cutaways
    on_cuts: bool = False    # also a soft whoosh on every other cut (Script mode turns this on)
    level: float = 0.5       # 0-1; 0.5 sits well under the voice


class ZoomConfig(BaseModel):
    enabled: bool = True
    scale: float = 1.05
    interval: float = 4.0
    duration: float = 2.0
    punch_in: float = 1.0  # >1.0 zooms every other clip by this much, so each cut "punches in"


class LookConfig(BaseModel):
    grade: str = "none"    # none | clean | warm | cream | punchy | cool | mono
    vignette: bool = False
    grain: int = 0         # film grain strength, 0–20
    sharpen: float = 0.0   # 0–1.5; a little survives Instagram's re-encode better

    @field_validator("grade")
    @classmethod
    def validate_grade(cls, v: str) -> str:
        allowed = {"none", "clean", "warm", "cream", "punchy", "cool", "mono"}
        if v not in allowed:
            raise ValueError(f"look.grade must be one of {allowed}")
        return v


class TransitionConfig(BaseModel):
    type: str = "fade"
    duration: float = 0.25

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        allowed = {"none", "fade", "dissolve", "dip_to_black", "flash"}
        if v not in allowed:
            raise ValueError(f"transition.type must be one of {allowed}")
        return v


class SilenceConfig(BaseModel):
    trim_enabled: bool = True
    threshold_db: float = -40.0
    min_silence_ms: int = 300
    pad_ms: int = 80
    cut_pauses: bool = False  # also cut pauses inside a clip (jump cuts)
    max_pause_ms: int = 450   # pauses longer than this are cut down
    pause_pad_ms: int = 120   # breathing room kept either side of a cut pause


class WatermarkConfig(BaseModel):
    enabled: bool = True
    path: str = "assets/watermarks/watermark.png"
    position: str = "bottom_left"
    opacity: float = 0.6
    margin: int = 40


class LogoConfig(BaseModel):
    enabled: bool = False
    path: str = "assets/logos/logo.png"
    position: str = "top_right"
    scale: float = 0.08
    opacity: float = 0.9
    margin: int = 30


class OutputConfig(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    codec: str = "libx264"
    crf: int = 18
    preset: str = "veryfast"  # the server is CPU-starved; CRF still sets the quality
    pixel_format: str = "yuv420p"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    audio_rate: int = 48000
    profile: str = "high"
    level: str = "4.2"
    maxrate: str = "12M"     # caps bitrate spikes; Instagram/TikTok/Shorts re-encode above this anyway
    bufsize: str = "24M"
    fit: str = "crop"  # pad | crop | blur — how non-vertical clips fill the 9:16 frame
    extra_formats: list[str] = Field(default_factory=list)  # also export "4:5" and/or "1:1"

    @field_validator("extra_formats")
    @classmethod
    def validate_formats(cls, v: list[str]) -> list[str]:
        bad = [f for f in v if f not in EXTRA_FORMATS]
        if bad:
            raise ValueError(f"output.extra_formats: {bad} not in {list(EXTRA_FORMATS)}")
        return list(dict.fromkeys(v))

    @field_validator("fit")
    @classmethod
    def validate_fit(cls, v: str) -> str:
        allowed = {"pad", "crop", "blur"}
        if v not in allowed:
            raise ValueError(f"output.fit must be one of {allowed}")
        return v


class AudioConfig(BaseModel):
    loudness_target: float = -14.0
    true_peak: float = -1.0
    lra: float = 11.0
    voice_cleanup: bool = False  # de-rumble, denoise, EQ, compress and de-ess the voice


class ReviewConfig(BaseModel):
    enabled: bool = True     # Claude checks the hook and pacing and writes the post caption
    hook_title: bool = True  # burn Claude's short hook line over the opening seconds
    broll: bool = True       # cut away to Pexels stock footage at a few moments (PEXELS_API_KEY)
    broll_max: int = 3


class EndCardConfig(BaseModel):
    enabled: bool = True
    text: str = "Follow for more."
    duration: float = 2.5
    font_size: int = 54


class BrandConfig(BaseModel):
    handle: str = "@handle"
    end_card: EndCardConfig = Field(default_factory=EndCardConfig)


class ClipsConfig(BaseModel):
    directory: str = "clips"
    sort: str = "alphabetical"
    extensions: list[str] = Field(default_factory=lambda: [".mp4", ".mov", ".webm", ".mkv"])



class TripConfig(BaseModel):
    lengths: list[float] = Field(default_factory=lambda: [30.0])  # one reel per target length
    cut: float = 1.6      # target seconds per shot; snapped to whole beats of the music
    hook: bool = True     # open on the best-scoring shot, the rest in the order they were taken
    ai: bool = True       # Claude rates shots and writes title, labels, caption and music brief
    title: str = ""       # on-screen title over the opening shot ("" = Claude's, or none)
    labels: bool = True   # Claude's short place/moment labels on a few shots
    music_gen: str = "none"  # none | acestep | lyria: generate a track when no song is given
    free_music: bool = False  # no song given: a free, credited Openverse track that fits the brief

    @field_validator("music_gen")
    @classmethod
    def validate_music_gen(cls, v: str) -> str:
        if v not in MUSIC_ENGINES:
            raise ValueError(f"trip.music_gen must be one of {MUSIC_ENGINES}")
        return v

    @field_validator("lengths")
    @classmethod
    def validate_lengths(cls, v: list[float]) -> list[float]:
        if not v or not all(3 <= n <= 180 for n in v):
            raise ValueError("trip.lengths must be 3-180 seconds each")
        return v

    @field_validator("cut")
    @classmethod
    def validate_cut(cls, v: float) -> float:
        if not 0.3 <= v <= 10:
            raise ValueError("trip.cut must be 0.3-10 seconds")
        return v


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------


class ReelForgeConfig(BaseModel):
    style: str = "classic"
    look: LookConfig = Field(default_factory=LookConfig)
    brand: BrandConfig = Field(default_factory=BrandConfig)
    captions: CaptionConfig = Field(default_factory=CaptionConfig)
    music: MusicConfig = Field(default_factory=MusicConfig)
    zoom: ZoomConfig = Field(default_factory=ZoomConfig)
    transitions: TransitionConfig = Field(default_factory=TransitionConfig)
    silence: SilenceConfig = Field(default_factory=SilenceConfig)
    watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)
    logo: LogoConfig = Field(default_factory=LogoConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    sfx: SfxConfig = Field(default_factory=SfxConfig)
    clips: ClipsConfig = Field(default_factory=ClipsConfig)
    trip: TripConfig = Field(default_factory=TripConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


STYLES_PATH = Path(__file__).parent.parent / "config" / "styles.yaml"


def load_styles() -> dict[str, dict[str, Any]]:
    """Return the style presets from config/styles.yaml."""
    with STYLES_PATH.open() as f:
        return {k: v or {} for k, v in (yaml.safe_load(f) or {}).items()}


def build_config(
    base: dict[str, Any], overrides: dict[str, Any], style: str | None = None
) -> ReelForgeConfig:
    """Merge defaults < style preset < overrides and validate.

    The style comes from the argument, else an override's ``style:`` key,
    else the base's, else ``classic``.
    """
    name = style or overrides.get("style") or base.get("style") or "classic"
    styles = load_styles()
    if name not in styles:
        raise ValueError(f"Unknown style {name!r}. Choose from: {', '.join(styles)}")
    merged = _deep_merge(_deep_merge(base, styles[name]), overrides)
    merged["style"] = name
    return ReelForgeConfig.model_validate(merged)


def load_config(path: Path | None = None, style: str | None = None) -> ReelForgeConfig:
    """Load config from YAML file and optional style preset, falling back to defaults."""
    base: dict[str, Any] = {}
    overrides: dict[str, Any] = {}

    default_path = Path(__file__).parent.parent / "config" / "default.yaml"
    if default_path.exists():
        with default_path.open() as f:
            base = yaml.safe_load(f) or {}

    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open() as f:
            overrides = yaml.safe_load(f) or {}

    return build_config(base, overrides, style)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
