# ReelForge

> Convert AI-generated talking-head clips into polished Instagram Reels, TikTok videos, and YouTube Shorts — fully automated.

---

## What it does

You drop a folder of short clips (e.g. from Gemini or any AI video tool) and ReelForge automatically:

- Sorts and joins them with hard cuts (or a transition, per style)
- Trims dead air at clip edges and jump-cuts long pauses inside clips, punching in on every
  other cut so the jumps read as edits
- Tone-maps iPhone/Pixel HDR clips, fills the 9:16 frame, applies a clean grade and light sharpening
- Cleans up the voice (rumble cut, denoise, EQ, compression, de-ess)
- Transcribes speech with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and burns
  animated, word-highlighted captions (optional)
- Puts a music bed under the reel (your song, a track from `assets/music/`, or one generated
  with Lyria), ducked under the voice
- Masters the mix to -14 LUFS / -1 dBTP
- Ends on a branded card over the blurred last frame (optional)
- Exports H.264 High, 1080×1920 @ 30 fps, bt709, AAC 48 kHz, faststart: ready for Instagram,
  TikTok and YouTube Shorts

---

## Architecture

```
reelforge/
├── cli.py              ← Click CLI entry point
├── config.py           ← Pydantic config models + YAML loader
├── pipeline.py         ← Main orchestration pipeline
├── clip_discovery.py   ← Discover & sort input clips
├── ffmpeg_utils.py     ← FFmpeg probe, run, filter helpers
├── silence.py          ← Silence detection, edge trims & jump cuts
├── transcriber.py      ← faster-whisper speech-to-text
├── captions.py         ← ASS subtitle file generator
├── audio_processor.py  ← Voice cleanup, music ducking, loudness master
├── music_bed.py        ← Picks the music bed: your song, library, or generated
├── transitions.py      ← xfade & acrossfade filter builders
├── zoom.py             ← zoompan cinematic zoom filter
├── watermark.py        ← Watermark & logo overlay filters
└── end_card.py         ← Branded end card renderer
```

Pipeline stages (in order):

```
Discover clips
    ↓
Probe & trim silence (edge trims, pauses to cut; music generation starts in the background)
    ↓
Cut & grade clips (HDR tone map, fill, grade, jump cuts + punch-ins, voice cleanup)
    ↓
Transcribe audio (faster-whisper, on the cut clips)      ← skipped with captions off
    ↓
Render end card                                          ← skipped with the end card off
    ↓
Write captions (ASS)                                     ← skipped with captions off
    ↓
Composite & export (cuts or transitions, drift, captions, watermark/logo: one encode)
    ↓
Mix music & master (ducked bed, two-pass loudnorm to -14 LUFS, faststart)
    ↓
output/final_reel.mp4
```

Between stages the clips are near-lossless with PCM audio, so the export is the only lossy encode.

---

## Requirements

- macOS (Apple Silicon M1+ recommended) or Linux
- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- FFmpeg (with libx264 support)

```bash
# macOS
brew install ffmpeg uv

# Linux
sudo apt install ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Installation

```bash
git clone https://github.com/yourhandle/reelforge.git
cd reelforge

# Install dependencies
uv sync

# Install with dev tools
uv sync --extra dev
```

---

## Quick Start

```bash
# 1. Drop your clips in
cp ~/gemini_clips/*.mp4 clips/

# 2. Run with defaults
uv run reelforge

# 3. Find your reel at
open output/final_reel.mp4
```

---

## Usage

```
Usage: reelforge [OPTIONS]

  ReelForge — convert AI talking-head clips into polished vertical reels.

Options:
  -c, --config PATH   Path to a YAML config file (defaults to config/default.yaml).
  -i, --input PATH    Directory containing input clips (overrides config).
  -o, --output PATH   Output video path (default: output/final_reel.mp4).
  -m, --music PATH    Optional background music file.
  -s, --style NAME    classic | premium | editorial | kinetic | clean
  --fit MODE          crop | blur | pad — how landscape clips fill 9:16
  --captions / --no-captions          Burn in captions (default: on)
  --end-card / --no-end-card          Add the closing follow card (default: on)
  --auto-music / --no-auto-music      Without --music, use a library or generated bed (default: on)
  -v, --verbose       Show verbose FFmpeg output.
  -V, --version       Show the version and exit.
  -h, --help          Show this message and exit.
```

### Examples

```bash
# Use defaults
reelforge

# Custom config
reelforge --config my_brand.yaml

# Custom input/output
reelforge --input clips/ --output output/reel_v2.mp4

# With background music
reelforge --music music/lofi_beat.mp3

# No captions, no end card
reelforge render --no-captions --no-end-card

# Verbose FFmpeg output for debugging
reelforge --verbose

# Pick a style
reelforge render --style kinetic
```

### Styles

One flag changes the whole look. Presets live in `config/styles.yaml`; edit them or add your own.
Anything in your own config (or the web UI) still overrides the preset.

| Style | Feel | Captions | Picture | Cuts |
|---|---|---|---|---|
| `classic` | The default | Bold white, yellow keywords | Clean grade, light sharpening | Hard cuts, punch-in on every other cut |
| `premium` | Calm, old-money | Light Avenir, gold numbers, soft fade-in | Warm grade, vignette, grain | Slow dissolve |
| `editorial` | Magazine | Georgia serif, cream | Cream film grade, vignette, grain | Dip to black |
| `kinetic` | Loud, fast | Huge uppercase Impact, 2 words, pop-in | Punchy contrast, punch-in on every other clip | Hard cuts |
| `clean` | Phone-native | Helvetica Neue on a dark translucent card | Cool neutral grade | Quick fade |

Every style cleans up the voice (rumble cut, light denoise, EQ, compression,
de-ess; the 25 ms the chain adds is trimmed back so lip sync holds) and highlight any word with a
digit in it. Captions are always kept out of the areas Instagram's UI covers.

Landscape clips are centre-cropped to fill the vertical frame by default (`output.fit: crop`).
Use `blur` to keep the whole frame over a blurred fill, or `pad` for black bars.

To use a font that isn't installed, drop its `.ttf`/`.otf` into `assets/fonts/` and set
`captions.font.family` to its family name.

### Claude review, hook title and B-roll (talking head)

After transcribing, Claude reviews the edit: it scores the hook (first ~3 s), suggests a stronger
first line and the best clip to open on, gives up to three pacing notes, and writes the post
caption and hashtags (saved as `<reel>_caption.txt`, shown under the reel in the web UI). The
hook rules come from ai-shorts' retention checker (no "hey guys", a statement beats a question,
speech from the first frame, a sensible pace); those checks also run without Claude.

- **Hook title:** Claude's 6-word hook line sits high in the frame for the first 2.6 s.
- **B-roll:** Claude picks up to three moments and the reel cuts away to Pexels stock footage
  for ~2 s while your voice and captions carry on. Needs `PEXELS_API_KEY` (free at pexels.com/api).

Turn them off with `review.enabled`, `review.hook_title`, `review.broll` in the config, the
toggles in the web UI, or `review` / `hook_title` / `broll` on `POST /api/render`.

### Free music, sound accents, captions and feed formats

- **Music ladder** (all free by default): your uploaded song → a track from `assets/music/` → a
  CC0 / CC BY instrumental from [Openverse](https://openverse.org) picked by `music.mood` (no key
  needed). The credit goes into `<reel>_credits.txt` and the post caption, since CC BY requires it.
  Lyria / ACE-Step generation is opt-in (`music.generate`).
- **Sound accents** (`sfx`), synthesized in code: a soft pop when the hook title lands and a whoosh
  into each B-roll cutaway; Script mode adds a whoosh on every other beat. Sparing on purpose.
- **Captions** close each page at the end of a sentence (2-4 words; 3 for fast talkers), the
  spoken word takes the highlight colour until the next word starts, and each page springs in
  (86% → 104% → 100%). Side margins keep them clear of the like/comment rail.
- **Feed formats**: `output.extra_formats: ["4:5", "1:1"]` (or the checkboxes) also exports
  `<reel>_4x5.mp4` and `<reel>_1x1.mp4`, cropped from the edit with captions and title redrawn.

These follow editing rules we liked in Motion Studio's guide (pause ≤ 0.35 s, 1.08× punch-ins,
music ducked ~8 dB, a hook on the first frame); no code was taken from it.

### Script mode (faceless reels)

```bash
reelforge script "Why most WordPress sites get hacked"
reelforge script --url https://yourblog.com/backups -l 45 --voice am_michael
reelforge script "3 caching mistakes" --plan-only      # just print the hooks and script
```

From a topic or an article (WordPress REST API, or any page), Claude writes five hooks (question,
stat, contrarian, story, direct), picks one, and writes a HOOK → PATTERN BREAK → VALUE → CTA script
in short beats, each with a stock-footage search. In the web UI (**Script** tab) you pick the hook
and edit every beat before rendering. A voice reads each beat, each beat gets Pexels footage (or a
moving colour background with its key phrase when there's no Pexels key), and the normal pipeline
adds captions, the hook title, music, the end card and the -14 LUFS master.

| Voice | Cost | Setup |
|---|---|---|
| Kokoro (default) | Free, runs on the server's CPU | Nothing: the ~115 MB model downloads on first use to `~/.cache/reelforge/kokoro` (or `KOKORO_MODEL_DIR`) |
| ElevenLabs | Paid | `ELEVENLABS_API_KEY`, and optionally `ELEVENLABS_VOICE_ID`, in `.env` |

**Keys used by these features** (all optional, in `.env`): `ANTHROPIC_API_KEY` (review, Script
mode and Trip mode; the logged-in `claude` CLI works too), `PEXELS_API_KEY` (B-roll),
`ELEVENLABS_API_KEY` / `ELEVENLABS_VOICE_ID`, `GEMINI_API_KEY` (generated music).

### Who can use the web app, and reel credits

- `ALLOWED_EMAILS` (comma-separated): only these Google accounts can sign in. Unset means anyone.
- Every person gets `FREE_REELS` reels (default 2). Each reel (talking head, trip or script)
  takes one credit when it starts, and a render that fails gives it back. With none left, renders
  and script writing are refused, and the top bar shows "0 reels left".
- `ADMIN_EMAILS` (comma-separated): admins are never charged, can always sign in, and get a
  **/admin** page (the "Admin" pill in the top bar) to add or remove credits for anyone by email,
  even before that person has signed in.
- The ledger is `output/users/_credits.json` (mode 600).

### Trip mode

Point it at a whole trip dump (photos and videos, subfolders fine, iPhone HEIC and HDR included).
It picks the best moments, cuts them on the beat, keeps people in frame and writes the caption.
Or open **Trip** in the web UI (`reelforge ui`) and drop the files there.

```bash
reelforge trip ~/Pictures/goa-2026 --music music/song.mp3             # 30 s, travel style
reelforge trip ~/Pictures/goa-2026 --music-gen acestep -l 15 -l 30 -l 60
reelforge trip ~/Pictures/goa-2026 -m song.mp3 --cut 0.8 --title "Goa, October"
reelforge trip ~/Pictures/goa-2026 -m song.mp3 --style premium --fit blur --no-ai
```

1. Orders everything by capture time and reads GPS (exiftool; file time if it's missing).
2. Scores every photo and every 6 s of video: sharp, well exposed, moving but not shaky.
   Near-duplicates (bursts, the same view twice) are dropped.
3. Claude looks at the best 48 as contact sheets and re-rates them, drops the weak ones, and
   writes a title, a few place labels (from GPS), the post caption, hashtags, songs to try in
   Instagram and a brief for the music. It uses `ANTHROPIC_API_KEY` from `.env` when set,
   otherwise your logged-in Claude Code (`claude -p`). `--no-ai` skips it.
4. Music: your song (`--music`), or one generated to fit the trip (`--music-gen`, below).
5. Tracks the beats, following the tempo if it drifts. Each shot lasts a whole number of
   beats (`--cut` is the target), so every cut lands on one.
6. Opens on the best shot, then the rest in the order they happened. Photos get a slow
   zoom in or out, videos use their best stretch, HDR is tone-mapped to SDR, and wide shots
   are cropped around the faces, people or main object (Apple Vision, on-device).

For each length (`-l`, repeatable) it writes `trip_reel_<n>s.mp4` with music and a
`_nomusic` copy, plus `trip_reel_caption.txt`. Instagram's licensed songs can only be added
in the app: upload the no-music copy and pick a song there (the caption file suggests some).

**Generated music** (`--music-gen` or `trip.music_gen`):

| Engine | Cost | Setup |
|---|---|---|
| `acestep` | Free, runs on this Mac | `git clone https://github.com/ace-step/ACE-Step-1.5 ~/dev/.system/vendor/ACE-Step-1.5 && cd ~/dev/.system/vendor/ACE-Step-1.5 && uv sync`. First run downloads ~10 GB of models (keep 20 GB free). Set `ACESTEP_DIR` if it lives elsewhere. **Untested end to end:** on a 16 GB Mac macOS killed it for memory with the language model loaded, so with 16 GB or less it now runs the music model alone, and that mode hasn't been run yet. |
| `lyria` | About $0.04–0.08 per track | `GEMINI_API_KEY=...` in `.env` (Google AI Studio). Output carries Google's SynthID watermark. |

The track is instrumental, at the tempo and mood from Claude's brief, and saved next to the
reels as `trip_reel_music.*`.

The `travel` style (default here) is punchy colour, a vignette and a punch-in on every other cut.
Set `transitions.type: flash` in your config for a white flash on each cut.

---

## Configuration

Everything is controlled through YAML. Start from `config/default.yaml`.

```yaml
brand:
  handle: "@yourhandle"
  end_card:
    enabled: true
    text: "Follow for practical tips."
    duration: 2.5

captions:
  enabled: true
  model: "base"          # tiny | base | small | medium | large-v3
  font:
    family: "Montserrat-Bold"
    size: 68
    color: "#FFFFFF"
    stroke_color: "#000000"
    stroke_width: 4
  words_per_block: 4
  highlight:
    enabled: true
    color: "#FFD400"
    keywords:
      - WordPress
      - Security
      - Backup

music:
  enabled: true          # a bed under every reel, ducked under the voice
  path: null             # a specific song (--music, or the web UI upload)
  library: "assets/music" # royalty-free tracks you drop here; one is picked per reel
  generate: lyria        # none | acestep | lyria: used when there's no song or library track
  level: -24.0           # music LUFS before ducking
  duck_db: 10.0          # how far it dips while someone speaks

zoom:
  enabled: true
  scale: 1.04
  punch_in: 1.07         # every other cut punches in by this much

transitions:
  type: "none"           # none (hard cuts) | fade | dissolve | dip_to_black | flash
  duration: 0.25

silence:
  cut_pauses: true       # jump-cut pauses inside clips
  max_pause_ms: 450      # longer pauses get cut down…
  pause_pad_ms: 120      # …to this much either side

look:
  grade: clean           # none | clean | warm | cream | punchy | cool | mono
  sharpen: 0.4

watermark:
  enabled: true
  path: "assets/watermarks/watermark.png"
  position: "bottom_left"
  opacity: 0.6

output:
  width: 1080
  height: 1920
  fps: 30
  crf: 18
  preset: "slow"
```

### Whisper model sizes

| Model    | VRAM  | Speed   | Accuracy |
|----------|-------|---------|----------|
| tiny     | ~1GB  | Fast    | Low      |
| base     | ~1GB  | Fast    | Good     |
| small    | ~2GB  | Medium  | Better   |
| medium   | ~5GB  | Slow    | High     |
| large-v3 | ~10GB | Slowest | Best     |

For talking-head clips with clear speech, `base` is usually sufficient.

---

## Folder Structure

```
reelforge/
├── assets/
│   ├── fonts/           ← Custom fonts (.ttf / .otf)
│   ├── logos/           ← Logo PNGs
│   └── watermarks/      ← Watermark PNGs
├── clips/               ← Drop your input .mp4 files here
│   ├── 01_hook.mp4
│   ├── 02_problem.mp4
│   └── 03_solution.mp4
├── music/               ← Optional background music
├── output/              ← Rendered reels appear here
├── config/
│   └── default.yaml     ← Default configuration
├── reelforge/           ← Source code
├── tests/               ← pytest test suite
└── docs/
    └── architecture.md
```

---

## Adding Your Watermark

1. Create a transparent PNG: `assets/watermarks/watermark.png`
2. Enable in config:

```yaml
watermark:
  enabled: true
  path: "assets/watermarks/watermark.png"
  position: "bottom_left"
  opacity: 0.6
  margin: 40
```

---

## Caption Highlighting

Words matching your keyword list render in the highlight color (default yellow `#FFD400`). Everything else stays white.

```yaml
captions:
  highlight:
    enabled: true
    color: "#FFD400"
    keywords:
      - WordPress
      - Backup
      - Security
      - Hack
      - Malware
```

The matching is case-insensitive.

---

## Running Tests

```bash
uv run pytest
uv run pytest --cov=reelforge --cov-report=html
```

---

## Troubleshooting

### FFmpeg not found

```
Error: FFmpeg is not installed or not on PATH.
```

Install with: `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux)

### No clips found

```
Error: No video files found in clips/
```

Ensure your clips are in the `clips/` directory and have a supported extension (`.mp4`, `.mov`, `.webm`, `.mkv`).

### Whisper not installed

```
Error: faster-whisper is not installed.
```

Run: `uv add faster-whisper`

### Captions are misaligned

- Try a larger Whisper model: `model: "small"` or `"medium"`
- Ensure your clips have clear speech without background noise

### Video codec issues

ReelForge will scale and re-encode all clips to `libx264/yuv420p` by default. If you encounter issues with a specific clip, try converting it first:

```bash
ffmpeg -i problem_clip.mp4 -c:v libx264 -pix_fmt yuv420p -c:a aac clips/01_fixed.mp4
```

---

## Roadmap

- [ ] GPU acceleration (VideoToolbox on Apple Silicon)
- [ ] Auto thumbnail generation
- [ ] B-roll overlay support
- [ ] Animated emoji overlays
- [ ] Batch rendering (multiple reels in parallel)
- [ ] Watch mode (`--watch` flag, re-renders on file changes)
- [ ] Auto hashtag generation via LLM
- [ ] Web UI

---

## License

MIT
