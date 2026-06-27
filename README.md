# 🎬 Faceless Vertical Video Generation Pipeline

A fully automated Python pipeline that turns a trending news story into a
ready-to-post faceless TikTok / YouTube Shorts video — completely unattended.

```
Trending story → GPT-4o script → ElevenLabs narration → Whisper subtitles → FFmpeg 9:16 video
```

---

## Pipeline Overview

| Step | Module | Tool |
|------|--------|------|
| 1 | Content Sourcing | Hacker News RSS / Reddit JSON / mock |
| 2 | Script Generation | OpenAI GPT-4o |
| 3 | TTS Narration | ElevenLabs REST API |
| 4 | Word Timestamps + Subtitles | OpenAI Whisper (local) → `.ass` file |
| 5 | Video Stitching | FFmpeg via subprocess |

---

## Prerequisites

### 1. System dependency — FFmpeg

FFmpeg must be installed and available on your `PATH`.

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Arch Linux
sudo pacman -S ffmpeg

# Windows — download from https://ffmpeg.org/download.html and add to PATH
```

Verify: `ffmpeg -version`

### 2. Python 3.10+

```bash
python --version   # must be ≥ 3.10
```

### 3. Python packages

```bash
pip install -r requirements.txt

# Whisper also needs torch — install CPU version if no GPU:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

---

## Project Structure

```
project/
├── pipeline.py              ← Main script (run this)
├── requirements.txt
├── .env                     ← Your API keys (never commit this)
├── assets/
│   └── backgrounds/         ← Put your background gameplay videos here
│       ├── minecraft_parkour.mp4
│       └── subway_surfers.mp4
└── output/
    └── final_video.mp4      ← Generated video lands here
```

### Background Videos

Place **at least one** long-form (>90 seconds) copyright-free vertical or
landscape gameplay video in `./assets/backgrounds/`.

Good free sources:
- Pexels (https://www.pexels.com/videos/) — search "gameplay", "satisfying"
- Pixabay (https://pixabay.com/videos/)
- Your own screen recordings

Supported formats: `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`

---

## API Keys

Create a `.env` file in the project root (or export these in your shell):

```env
# Required
OPENAI_API_KEY=sk-...
ELEVENLABS_API_KEY=...

# Optional — defaults to Adam (pNInz6obpgDQGcFmaJgB)
ELEVENLABS_VOICE_ID=pNInz6obpgDQGcFmaJgB
```

Load `.env` automatically by adding this to the top of `pipeline.py`
(already supported if you have `python-dotenv` installed):

```python
from dotenv import load_dotenv
load_dotenv()
```

Get your keys:
- OpenAI: https://platform.openai.com/api-keys
- ElevenLabs: https://elevenlabs.io → Profile → API Key

---

## Usage

```bash
# Default: fetch from Hacker News
python pipeline.py

# Use Reddit r/todayilearned as source
python pipeline.py --source reddit

# Use mock content (no scraping — great for testing)
python pipeline.py --source mock

# Custom output path
python pipeline.py --output ./output/my_video.mp4

# Larger Whisper model (more accurate subtitles, slower)
python pipeline.py --whisper-model small

# Keep temp audio/subtitle files for debugging
python pipeline.py --keep-temp

# All options combined
python pipeline.py --source mock --whisper-model small --keep-temp --output test.mp4
```

### Whisper Model Sizes

| Model | VRAM | Speed | Accuracy |
|-------|------|-------|----------|
| `tiny` | ~1 GB | fastest | lowest |
| `base` | ~1 GB | fast | good (default) |
| `small` | ~2 GB | moderate | better |
| `medium` | ~5 GB | slow | great |
| `large` | ~10 GB | slowest | best |

On a T470 with 8 GB RAM and no GPU, `base` is the right choice.

---

## How It Works (in depth)

### Content Sourcing
- **Hacker News**: Parses the official HN RSS feed, takes the top story,
  then scrapes the linked article's `<p>` tags (best-effort).
- **Reddit**: Hits `r/todayilearned/top.json` (no auth required) and
  extracts the top daily post title + selftext.
- **Mock**: Returns a hardcoded story — useful for offline testing.

### Script Generation (GPT-4o)
Raw scraped text is sent to GPT-4o with a system prompt that enforces:
- 130–150 words (≈ 60 seconds at natural speaking pace)
- Hook in the first sentence
- Short punchy sentences
- Strong CTA at the end

### TTS (ElevenLabs)
Uses the `eleven_turbo_v2_5` model for a good balance of quality and speed.
Voice settings are tuned for a documentary/narrator style
(moderate stability, high similarity boost).

### Subtitles (Whisper → ASS)
`whisper.transcribe()` is called with `word_timestamps=True` which returns
per-word `start`/`end` times. The subtitle builder groups words into 5-word
cards and highlights the current word in **yellow** using ASS colour override
tags `{\c&H00FFFF&}`.

### Video Stitching (FFmpeg)
1. `ffprobe` measures background and audio duration.
2. A random time offset is chosen so the clip doesn't always start at 0.
3. The FFmpeg filter chain:
   - **Scale** the background to fill 1080×1920 (preserve aspect, no black bars)
   - **Crop** to exactly 1080×1920
   - **Subtitles** hard-burned with `subtitles=` filter
4. Narration audio replaces the background audio track.
5. Output: H.264 + AAC MP4, `faststart` flag for instant streaming.

---

## Cost Estimate (per video)

| Service | Usage | Approx. Cost |
|---------|-------|-------------|
| OpenAI GPT-4o | ~500 tokens in/out | ~$0.005 |
| ElevenLabs (Turbo) | ~150 words ≈ 900 chars | ~$0.01 |
| Whisper (local) | free | $0 |
| **Total** | | **~$0.015** |

---

## Troubleshooting

**`FileNotFoundError: No background videos found`**
→ Add at least one video file to `./assets/backgrounds/`

**`FFmpeg failed` / subprocess error**
→ Run `ffmpeg -version` to confirm it's installed. Check the logged stderr for details.

**`Background video is shorter than audio`**
→ Use a longer background clip (>90 seconds recommended).

**Whisper is slow / OOM**
→ Switch to `--whisper-model tiny`. On CPU, `base` takes ~30–60s for a 60s clip.

**ElevenLabs 401 / 403**
→ Double-check `ELEVENLABS_API_KEY`. Free tier has a monthly character limit (~10k chars).

**Subtitles not showing in output**
→ Ensure `libass` was compiled into your FFmpeg build:
  `ffmpeg -filters | grep subtitles` — if no output, reinstall FFmpeg with libass.
