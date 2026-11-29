"""CLI entry point for ReelForge."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import click

# Load .env from project root automatically (no-op if file doesn't exist)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass
from rich.panel import Panel

from . import __version__
from .config import MUSIC_ENGINES, load_config, load_styles
from .exceptions import ReelForgeError
from .ffmpeg_utils import require_ffmpeg
from .logger import console, get_logger
from .pipeline import ReelPipeline


@click.group(context_settings={"help_option_names": ["-h", "--help"]}, invoke_without_command=True)
@click.version_option(__version__, "-V", "--version")
@click.pass_context
def main(ctx: click.Context) -> None:
    """ReelForge — convert AI talking-head clips into polished vertical reels.

    Run without a subcommand to render directly from the command line,
    or use 'reelforge ui' to open the web interface.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(render)


# ---------------------------------------------------------------------------
# UI subcommand
# ---------------------------------------------------------------------------


@main.command(name="ui")
@click.option("--host", default="127.0.0.1", show_default=True, help="Host to bind to.")
@click.option("--port", default=7433, show_default=True, help="Port to listen on.")
@click.option("--open/--no-open", "open_browser", default=True, help="Open browser automatically.")
def ui_cmd(host: str, port: int, open_browser: bool) -> None:
    """Launch the ReelForge web UI."""
    import threading
    import webbrowser

    import uvicorn

    url = f"http://{host}:{port}"
    get_logger("reelforge")

    console.print(
        Panel.fit(
            f"[bold cyan]ReelForge UI[/bold cyan]\n"
            f"[dim]Open →[/dim] [cyan]{url}[/cyan]\n"
            "[dim]Press Ctrl+C to stop[/dim]",
            border_style="cyan",
        )
    )

    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(
        "reelforge.server:app",
        host=host,
        port=port,
        log_level="warning",
    )


# ---------------------------------------------------------------------------
# Render subcommand (also called when no subcommand given)
# ---------------------------------------------------------------------------


@main.command(name="render")
@click.option("--config", "-c", type=click.Path(path_type=Path), default=None,
              help="Path to a YAML config file (defaults to config/default.yaml).")
@click.option("--input", "-i", "input_dir",
              type=click.Path(path_type=Path, exists=True, file_okay=False), default=None,
              help="Directory containing input clips (overrides config).")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Output video path (default: output/final_reel.mp4).")
@click.option("--music", "-m", type=click.Path(path_type=Path, exists=True), default=None,
              help="Optional background music file.")
@click.option("--style", "-s", type=click.Choice(list(load_styles())), default=None,
              help="Style preset from config/styles.yaml (default: classic).")
@click.option("--fit", type=click.Choice(["pad", "crop", "blur"]), default=None,
              help="How landscape clips fill the vertical frame: black bars, crop, or blurred fill.")
@click.option("--captions/--no-captions", default=None,
              help="Burn in word-by-word captions (default: on, from config).")
@click.option("--end-card/--no-end-card", "end_card", default=None,
              help="Add the closing follow card (default: on, from config).")
@click.option("--auto-music/--no-auto-music", "auto_music", default=None,
              help="Without --music, put a library or generated bed under the reel (default: on).")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Show verbose FFmpeg output.")
def render(
    config: Path | None,
    input_dir: Path | None,
    output: Path | None,
    music: Path | None,
    style: str | None,
    fit: str | None,
    captions: bool | None,
    end_card: bool | None,
    auto_music: bool | None,
    verbose: bool,
) -> None:
    """Render a reel from the command line.

    \b
    Examples:
      reelforge render
      reelforge render --config my.yaml
      reelforge render --input clips/ --output output/reel.mp4
      reelforge render --music music/song.mp3 --verbose
      reelforge render --style kinetic --fit crop
      reelforge render --no-captions --no-end-card
    """
    log = get_logger("reelforge", verbose=verbose)

    console.print(
        Panel.fit(
            f"[bold cyan]ReelForge[/bold cyan] v{__version__}\n"
            "[dim]AI clips → polished vertical reels[/dim]",
            border_style="cyan",
        )
    )

    try:
        ffmpeg_path, _ = require_ffmpeg()
        log.debug("FFmpeg found: %s", ffmpeg_path)
    except ReelForgeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        sys.exit(1)

    try:
        cfg = load_config(config, style)
        if fit:
            cfg.output.fit = fit
        if captions is not None:
            cfg.captions.enabled = captions
        if end_card is not None:
            cfg.brand.end_card.enabled = end_card
        if auto_music is not None:
            cfg.music.enabled = auto_music
    except Exception as exc:
        console.print(f"[bold red]Config error:[/bold red] {exc}")
        sys.exit(1)
    console.print(f"[dim]Style:[/dim] [cyan]{cfg.style}[/cyan]")

    t0 = time.perf_counter()
    try:
        pipeline = ReelPipeline(
            cfg,
            clips_dir=input_dir,
            output_path=output,
            music_path=music,
            verbose=verbose,
        )
        pipeline.run()
    except ReelForgeError as exc:
        console.print(f"\n[bold red]✘ Error:[/bold red] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(130)
    except Exception as exc:
        console.print(f"\n[bold red]✘ Unexpected error:[/bold red] {exc}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    console.print(f"\n[dim]Total time: {elapsed:.1f}s[/dim]")


# ---------------------------------------------------------------------------
# Trip subcommand
# ---------------------------------------------------------------------------


@main.command(name="trip")
@click.argument("dump", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--music", "-m", type=click.Path(path_type=Path, exists=True, dir_okay=False),
              default=None, help="Song to cut to. Without it (and without --music-gen), "
                                 "cuts are evenly spaced and silent.")
@click.option("--music-gen", type=click.Choice(MUSIC_ENGINES), default=None,
              help="Generate a soundtrack that fits the trip: acestep (local, free) or "
                   "lyria (Gemini API, needs GEMINI_API_KEY).")
@click.option("--free-music", is_flag=True, default=False,
              help="Without --music: cut to a free CC0/CC BY track from Openverse that fits the "
                   "trip (no key; the credit goes in the caption).")
@click.option("--output", "-o", type=click.Path(path_type=Path),
              default=Path("output/trip_reel.mp4"), show_default=True, help="Output video path.")
@click.option("--length", "-l", "lengths", type=float, multiple=True,
              help="Target length in seconds; repeat for several reels (-l 15 -l 30 -l 60).")
@click.option("--cut", type=float, default=None,
              help="Seconds per shot before snapping to the beat (smaller = faster edit).")
@click.option("--title", default=None, help="Text over the opening shot (default: Claude's).")
@click.option("--ai/--no-ai", default=None,
              help="Let Claude rate shots and write the title, labels and caption.")
@click.option("--style", "-s", type=click.Choice(list(load_styles())), default="travel",
              show_default=True, help="Style preset from config/styles.yaml.")
@click.option("--fit", type=click.Choice(["pad", "crop", "blur"]), default=None,
              help="How landscape shots fill the vertical frame.")
@click.option("--config", "-c", type=click.Path(path_type=Path), default=None,
              help="Path to a YAML config file.")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Show verbose FFmpeg output.")
def trip(dump: Path, music: Path | None, music_gen: str | None, free_music: bool, output: Path,
         lengths: tuple[float, ...], cut: float | None, title: str | None, ai: bool | None,
         style: str, fit: str | None, config: Path | None, verbose: bool) -> None:
    """Turn a folder of trip photos and clips into beat-synced reels.

    \b
    Examples:
      reelforge trip ~/Pictures/goa-2026 --music music/song.mp3
      reelforge trip ~/Pictures/goa-2026 --free-music -l 15 -l 30 -l 60
      reelforge trip ~/Pictures/goa-2026 -m song.mp3 --cut 0.8 --title "Goa, October"
    """
    from .trip import run_trip

    get_logger("reelforge", verbose=verbose)
    try:
        require_ffmpeg()
        cfg = load_config(config, style)
        if fit:
            cfg.output.fit = fit
        if lengths:
            cfg.trip.lengths = list(lengths)
        if cut:
            cfg.trip.cut = cut
        if music_gen:
            cfg.trip.music_gen = music_gen
        if free_music:
            cfg.trip.free_music = True
        if title is not None:
            cfg.trip.title = title
        if ai is not None:
            cfg.trip.ai = ai
        t0 = time.perf_counter()
        run_trip(cfg, dump, output, music, verbose)
    except ReelForgeError as exc:
        console.print(f"\n[bold red]✘ Error:[/bold red] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(130)
    console.print(f"\n[dim]Total time: {time.perf_counter() - t0:.1f}s[/dim]")



# ---------------------------------------------------------------------------
# Script subcommand
# ---------------------------------------------------------------------------


@main.command(name="script")
@click.argument("topic", required=False, default="")
@click.option("--url", "-u", default="", help="Article to build the reel from (WordPress or any page).")
@click.option("--length", "-l", type=float, default=30.0, show_default=True,
              help="Target length in seconds.")
@click.option("--voice-engine", type=click.Choice(["kokoro", "elevenlabs"]), default="kokoro",
              show_default=True, help="kokoro: free, local. elevenlabs: needs ELEVENLABS_API_KEY.")
@click.option("--voice", default="", help="Voice id (Kokoro e.g. af_heart, am_michael; "
                                          "or an ElevenLabs voice id).")
@click.option("--music", "-m", type=click.Path(path_type=Path, exists=True, dir_okay=False),
              default=None, help="Song to use instead of the library or a generated bed.")
@click.option("--output", "-o", type=click.Path(path_type=Path),
              default=Path("output/script_reel.mp4"), show_default=True)
@click.option("--style", "-s", type=click.Choice(list(load_styles())), default=None)
@click.option("--captions/--no-captions", default=None)
@click.option("--end-card/--no-end-card", "end_card", default=None)
@click.option("--plan-only", is_flag=True, help="Print the script and stop before rendering.")
@click.option("--config", "-c", type=click.Path(path_type=Path), default=None)
@click.option("--verbose", "-v", is_flag=True, default=False)
def script(topic: str, url: str, length: float, voice_engine: str, voice: str,
           music: Path | None, output: Path, style: str | None, captions: bool | None,
           end_card: bool | None, plan_only: bool, config: Path | None, verbose: bool) -> None:
    """Write, voice and edit a faceless reel from a topic or an article.

    \b
    Examples:
      reelforge script "Why WordPress sites get hacked"
      reelforge script --url https://example.com/blog/backups -l 45
      reelforge script "3 caching mistakes" --voice am_michael --plan-only
    """
    from .script_mode import render_plan, write_plan

    get_logger("reelforge", verbose=verbose)
    try:
        cfg = load_config(config, style)
        if captions is not None:
            cfg.captions.enabled = captions
        if end_card is not None:
            cfg.brand.end_card.enabled = end_card
        t0 = time.perf_counter()
        plan = write_plan(topic, url, length, cfg.brand.handle)
        console.print("\n[bold]Hooks[/bold]")
        for i, h in enumerate(plan.hooks):
            mark = "→" if i == plan.chosen_hook else " "
            console.print(f" {mark} [cyan]{h.type}[/cyan]: {h.text}")
        console.print(f"\n[bold]Title:[/bold] {plan.title}\n[bold]Script[/bold]")
        for b in plan.beats:
            console.print(f"  {b.text}  [dim]({b.broll})[/dim]")
        if plan_only:
            return
        require_ffmpeg()
        result = render_plan(plan, cfg, output, voice_engine=voice_engine, voice=voice,
                             music=music, verbose=verbose)
        console.print(f"   Caption: {result.caption_path}")
    except ReelForgeError as exc:
        console.print(f"\n[bold red]✘ Error:[/bold red] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(130)
    console.print(f"\n[dim]Total time: {time.perf_counter() - t0:.1f}s[/dim]")


if __name__ == "__main__":
    main()
