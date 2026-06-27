"""
Faceless Vertical Video Generation Pipeline  —  100% Free Tier
===============================================================
Orchestrates: Content Scraping → LLM Script → TTS Audio → Whisper Subtitles → FFmpeg Video

Cost: $0.00  (all free APIs / local models)

Environment Variables Required:
    GROQ_API_KEY     — Groq Cloud (free, no credit card): https://console.groq.com
                       Limit: 14,400 req/day on llama-3.3-70b-versatile

    EDGE_TTS_VOICE   — (Optional) Microsoft Edge TTS voice name.
                       Default: en-US-AndrewMultilingualNeural
                       List all voices: python -m edge_tts --list-voices

System Dependencies:
    ffmpeg           — sudo apt install ffmpeg  /  brew install ffmpeg

Python Dependencies (pip install):
    pip install requests beautifulsoup4 feedparser groq edge-tts openai-whisper
    pip install torch --index-url https://download.pytorch.org/whl/cpu
"""

import os
import sys
import json
import time
import asyncio
import random
import logging
import argparse
import subprocess
from pathlib import Path
from typing import Optional
from datetime import datetime

# ── Third-party imports ──────────────────────────────────────────────────────
import requests
from bs4 import BeautifulSoup
import feedparser
import edge_tts
import whisper

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vidpipeline")


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & PATHS
# ══════════════════════════════════════════════════════════════════════════════

ROOT_DIR      = Path(__file__).parent
ASSETS_BG_DIR = ROOT_DIR / "assets" / "backgrounds"
OUTPUT_DIR    = ROOT_DIR / "output"
TEMP_DIR      = ROOT_DIR / ".tmp"
OUTPUT_VIDEO  = OUTPUT_DIR / "final_video.mp4"

TARGET_W, TARGET_H = 1080, 1920   # 9:16 portrait

# ASS subtitle style: large, bold, centre-bottom, white with black outline.
# MarginV=220 pushes subtitles up above the YouTube/TikTok description bar.
ASS_STYLE = (
    "Style: Default,Arial,80,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
    "-1,0,0,0,100,100,0,0,1,3,1,2,10,10,220,1"
)

# Ensure directories exist at import time
for _d in (ASSETS_BG_DIR, OUTPUT_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — CONTENT SOURCING & SCRAPING
# ══════════════════════════════════════════════════════════════════════════════

class ContentSource:
    """Fetches raw text content from various free sources."""

    HN_RSS     = "https://hnrss.org/frontpage?count=10"
    REDDIT_URL = "https://www.reddit.com/r/todayilearned/top/.json?limit=10&t=day"

    # Pool of mock stories across different genres so --source random/mock
    # always produces varied content even without network access.
    MOCK_STORIES = [
        {
            "category": "science",
            "text": (
                "TITLE: Scientists Discover Deep Ocean Creature That Produces Its Own Light\n\n"
                "Researchers at the Monterey Bay Aquarium Research Institute confirmed "
                "a previously unknown bioluminescent cephalopod at depths exceeding 4,000 meters. "
                "Nicknamed the 'Phantom Lantern', it produces blue-green light strong enough for "
                "standard cameras. Its body includes three independent hearts and a nervous system "
                "researchers describe as 'alien in its architecture.' The find challenges "
                "assumptions about complex life in high-pressure, lightless environments."
            ),
        },
        {
            "category": "history",
            "text": (
                "TITLE: The Roman Emperor Who Declared War on the Ocean\n\n"
                "In 40 AD, Emperor Caligula marched his legions to the English Channel, "
                "lined them up facing the sea, and ordered them to attack the waves with their "
                "swords. He then commanded them to collect seashells as 'spoils of war' from "
                "Neptune. Historians still debate whether this was madness, a political stunt, "
                "or a coded protest by soldiers refusing to invade Britain. The shells were "
                "reportedly paraded through Rome as trophies of conquest over the sea itself."
            ),
        },
        {
            "category": "psychology",
            "text": (
                "TITLE: The Psychological Trick That Makes People Trust You in 90 Seconds\n\n"
                "MIT researchers studying first impressions found that people decide whether to "
                "trust you within the first 90 seconds — and 80% of that judgment comes not from "
                "what you say, but from your posture and the speed at which you speak. Slowing "
                "your speech by just 15% and keeping your hands visible were the two most "
                "reliable signals of trustworthiness across all cultures studied. The effect "
                "held even in video calls with strangers who shared no common language."
            ),
        },
        {
            "category": "technology",
            "text": (
                "TITLE: The Tiny Village in Wales That Has Slower Internet Than 1990s Dial-Up\n\n"
                "Residents of Llanrhaeadr ym Mochnant in Wales recorded average download speeds "
                "of 0.3 Mbps — slower than a 1994 dial-up modem. The village, population 800, "
                "was left off every national broadband rollout for 15 years. When a local farmer "
                "finally ran fibre optic cable himself using his tractor, he connected 400 homes "
                "in three weeks. The government then offered him a grant — after the work was done."
            ),
        },
        {
            "category": "nature",
            "text": (
                "TITLE: Trees in the Same Forest Communicate Through Underground Fungal Networks\n\n"
                "A landmark study from the University of British Columbia found that Douglas firs "
                "actively share sugar and water with weaker neighbours through a network of "
                "mycorrhizal fungi stretching across entire forests. Older 'mother trees' were "
                "found to preferentially send nutrients to their own seedlings. When a tree is "
                "dying, it floods the network with carbon — a final transfer to the community "
                "it leaves behind. Researchers now call it the Wood Wide Web."
            ),
        },
        {
            "category": "crime",
            "text": (
                "TITLE: The Thief Who Accidentally Emailed the Police His Own Crime Plan\n\n"
                "In 2019, a man in Cologne attempted to extort a local supermarket chain by "
                "threatening to contaminate their products. He sent a detailed ransom note — "
                "but accidentally CC'd the Cologne police cybercrime division instead of using "
                "BCC. Investigators traced his email account within four hours. He had used "
                "his real name in the account username. Officers arrested him at his home "
                "address, which he had also listed in his email signature."
            ),
        },
    ]

    def fetch_hackernews(self) -> tuple[str, str]:
        """Pull the top Hacker News story. Returns (raw_text, category_hint)."""
        log.info("Fetching from Hacker News RSS …")
        feed = feedparser.parse(self.HN_RSS)
        if not feed.entries:
            raise RuntimeError("HN RSS returned no entries.")

        entry = feed.entries[0]
        title = entry.get("title", "")
        link  = entry.get("link", "")
        log.info("Top story: %s", title)

        article_text = self._scrape_article(link)
        raw = f"TITLE: {title}\n\nARTICLE:\n{article_text}"
        log.info("Fetched ~%d chars from HN story.", len(raw))
        return raw, "technology"

    def fetch_reddit_til(self) -> tuple[str, str]:
        """Pull the top r/todayilearned post. Returns (raw_text, category_hint)."""
        log.info("Fetching from r/todayilearned …")
        headers = {"User-Agent": "vidpipeline/1.0 (educational project)"}
        resp = requests.get(self.REDDIT_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        posts = resp.json()["data"]["children"]
        if not posts:
            raise RuntimeError("Reddit returned no posts.")

        post     = posts[0]["data"]
        title    = post.get("title", "").lower()
        selftext = post.get("selftext", "")
        url      = post.get("url", "")
        log.info("Top TIL post: %s", title)

        extra = ""
        if url and not url.startswith("https://www.reddit.com"):
            extra = self._scrape_article(url)

        raw = f"TITLE: {title}\n\n{selftext}\n\n{extra}".strip()
        log.info("Fetched ~%d chars from Reddit.", len(raw))

        # Rough category from title keywords
        category = self._infer_category(title)
        return raw, category

    def fetch_mock(self) -> tuple[str, str]:
        """Pick a random story from the mock pool. Returns (raw_text, category)."""
        story = random.choice(self.MOCK_STORIES)
        log.info("Mock story category: %s", story["category"])
        return story["text"], story["category"]

    def fetch_random(self) -> tuple[str, str]:
        """
        Pick a random real source each run: HN, Reddit, or mock (fallback).
        Gives natural content variety without manual --source selection.
        """
        sources = [self.fetch_hackernews, self.fetch_reddit_til, self.fetch_mock]
        chosen  = random.choice(sources)
        log.info("Random source selected: %s", chosen.__name__)
        try:
            return chosen()
        except Exception as exc:
            log.warning("Source %s failed (%s), falling back to mock.", chosen.__name__, exc)
            return self.fetch_mock()

    @staticmethod
    def _infer_category(text: str) -> str:
        """Lightweight keyword → category mapper for background selection."""
        text = text.lower()
        rules = [
            ("science",    ["science", "research", "study", "discovered", "biology", "space", "nasa"]),
            ("history",    ["history", "ancient", "war", "emperor", "century", "roman", "medieval"]),
            ("psychology", ["psychology", "brain", "mind", "behavior", "study shows", "mental"]),
            ("technology", ["tech", "software", "ai", "computer", "robot", "startup", "code", "internet"]),
            ("nature",     ["nature", "animal", "plant", "ocean", "forest", "climate", "species"]),
            ("crime",      ["crime", "police", "murder", "theft", "arrested", "fraud", "scam"]),
        ]
        for category, keywords in rules:
            if any(kw in text for kw in keywords):
                return category
        return "general"

    def _scrape_article(self, url: str, max_chars: int = 3000) -> str:
        """Best-effort extraction of main article text from a URL."""
        if not url:
            return ""
        try:
            headers = {"User-Agent": "Mozilla/5.0 (compatible; vidpipeline/1.0)"}
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()

            container = soup.find("article") or soup.find("main") or soup.body
            if container is None:
                return ""

            paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
            return " ".join(paragraphs)[:max_chars]
        except Exception as exc:
            log.warning("Could not scrape article (%s): %s", url, exc)
            return ""


# ══════════════════════════════════════════════════════════════════════════════
# SCRIPT RESULT DATACLASS
# ══════════════════════════════════════════════════════════════════════════════

from dataclasses import dataclass

@dataclass
class ScriptResult:
    """Structured output from the LLM — all three fields needed for posting."""
    title:       str   # YouTube/TikTok video title (≤70 chars, hook-first)
    description: str   # Full description with hashtags (≤300 chars)
    script:      str   # Narration text fed to TTS (~130-150 words)


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — LLM SCRIPT GENERATION  (Groq — free tier, no billing required)
# ══════════════════════════════════════════════════════════════════════════════

class ScriptGenerator:
    """
    Rewrites raw content into a ScriptResult (title + description + script) via Groq.

    Free tier (no credit card required):
        - 30 requests / minute
        - 14,400 requests / day
        - Model: llama-3.3-70b-versatile
    Get your key at: https://console.groq.com → API Keys
    """

    MODEL = "llama-3.3-70b-versatile"

    SYSTEM_PROMPT = (
        "You are a viral short-form video producer for TikTok and YouTube Shorts.\n"
        "Given raw content, you output a JSON object with exactly three keys:\n\n"
        "  title       — Video title. Max 70 characters. Hook-first. No clickbait lies. "
        "Start with a number, question, or shocking fact when possible.\n"
        "  description — YouTube/TikTok description. 200-280 characters. 1-2 punchy sentences "
        "summarising the video, then 4-6 relevant hashtags (e.g. #facts #history #science).\n"
        "  script      — Narration text. EXACTLY 130-150 words. Plain paragraphs only — "
        "no bullet points, no labels, no markdown. Open with an irresistible hook. "
        "Build suspense. End with a call-to-action ('Follow for more', 'Comment below', etc.).\n\n"
        "Return ONLY valid JSON. No explanation, no markdown fences, no extra keys."
    )

    def __init__(self):
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set.\n"
                "Get a free key (no card needed) at https://console.groq.com"
            )
        self.client = Groq(api_key=api_key)

    def generate(self, raw_content: str) -> ScriptResult:
        log.info("Generating script+title+description via Groq %s …", self.MODEL)

        response = self.client.chat.completions.create(
            model=self.MODEL,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user",   "content": (
                    "Generate the JSON output for this content:\n\n"
                    f"{raw_content[:4000]}"
                )},
            ],
            temperature=0.85,
            max_tokens=600,
            response_format={"type": "json_object"},  # Groq enforces valid JSON
        )

        raw_json = response.choices[0].message.content.strip()
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"LLM returned invalid JSON: {exc}\nRaw: {raw_json[:300]}")

        # Validate required keys exist
        for key in ("title", "description", "script"):
            if key not in data:
                raise RuntimeError(f"LLM JSON missing required key '{key}'. Got: {list(data.keys())}")

        result = ScriptResult(
            title=data["title"].strip(),
            description=data["description"].strip(),
            script=data["script"].strip(),
        )

        word_count = len(result.script.split())
        log.info("Script: %d words | Title: %d chars | Desc: %d chars",
                 word_count, len(result.title), len(result.description))
        if word_count < 100 or word_count > 200:
            log.warning(
                "Script word count (%d) outside ideal 130-150 range. "
                "Audio duration may deviate from ~60s.", word_count
            )
        return result


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — TTS AUDIO GENERATION  (edge-tts — completely free, no key)
# ══════════════════════════════════════════════════════════════════════════════

class AudioGenerator:
    """
    Converts script text to narration audio via Microsoft Edge TTS.

    • Completely free — uses the same engine as Microsoft Edge's Read Aloud.
    • No API key required.
    • 300+ voices across 70+ languages.
    • Output: .mp3

    List all available voices:
        python -m edge_tts --list-voices

    Recommended narrator voices:
        en-US-AndrewMultilingualNeural   ← default, warm male narrator
        en-US-BrianMultilingualNeural    ← deep, authoritative
        en-US-AvaMultilingualNeural      ← clear female narrator
        en-GB-RyanNeural                 ← British male
    """

    DEFAULT_VOICE = "en-US-AndrewMultilingualNeural"

    # Voice settings: rate controls speed, pitch shifts tone.
    # For a narrator style: slightly slower rate, natural pitch.
    RATE  = "-5%"   # -5% = slightly slower than default (clearer diction)
    PITCH = "+0Hz"  # neutral pitch

    def __init__(self):
        self.voice = os.getenv("EDGE_TTS_VOICE", self.DEFAULT_VOICE)
        log.info("TTS voice: %s", self.voice)

    def generate(self, script: str, output_path: Path) -> Path:
        """Generate audio and write to output_path (.mp3). Returns the path."""
        output_path = Path(output_path)
        log.info("Synthesizing narration with edge-tts (free, no key needed) …")

        # edge-tts exposes an async interface; we run it inside asyncio.run()
        asyncio.run(self._synthesize(script, output_path))

        size_kb = output_path.stat().st_size // 1024
        log.info("Audio saved: %s (%d KB)", output_path.name, size_kb)
        return output_path

    async def _synthesize(self, script: str, output_path: Path) -> None:
        """Async synthesis coroutine (edge-tts native interface)."""
        communicate = edge_tts.Communicate(
            text=script,
            voice=self.voice,
            rate=self.RATE,
            pitch=self.PITCH,
        )
        await communicate.save(str(output_path))


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 4 — WHISPER TRANSCRIPTION & SUBTITLE GENERATION  (local, free)
# ══════════════════════════════════════════════════════════════════════════════

class SubtitleGenerator:
    """
    Transcribes audio with OpenAI Whisper (local model, runs offline) and
    produces an ASS subtitle file with per-word karaoke-style highlighting.
    """

    def __init__(self, model_size: str = "base"):
        log.info("Loading Whisper model '%s' (downloading on first run) …", model_size)
        self.model = whisper.load_model(model_size)

    def transcribe(self, audio_path: Path) -> list[dict]:
        """Return word-level segments: [{'word': str, 'start': float, 'end': float}]"""
        log.info("Transcribing audio with Whisper …")
        result = self.model.transcribe(
            str(audio_path),
            word_timestamps=True,
            language="en",
        )
        words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                words.append({
                    "word":  w["word"].strip(),
                    "start": w["start"],
                    "end":   w["end"],
                })
        log.info("Transcription complete: %d word timestamps detected.", len(words))
        return words

    def build_ass(self, words: list[dict], output_path: Path) -> Path:
        r"""
        Build an ASS subtitle file. Layout:
          - 5 words per card (one dialogue line per word timestamp)
          - Current word: yellow  {\c&H00FFFF&}
          - Remaining words: white {\c&HFFFFFF&}
          - Centre-bottom alignment (Alignment=2 in ASS)
        """
        log.info("Building ASS subtitle file …")
        output_path = Path(output_path)

        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1080\n"
            "PlayResY: 1920\n"
            "Collisions: Normal\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"{ASS_STYLE}\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
            "Effect, Text\n"
        )

        CHUNK = 5   # words visible per card
        lines = []

        for i, word_info in enumerate(words):
            chunk_start = (i // CHUNK) * CHUNK
            chunk_end   = min(chunk_start + CHUNK, len(words))
            chunk_words = words[chunk_start:chunk_end]

            parts = []
            for j, w in enumerate(chunk_words):
                if chunk_start + j == i:
                    # Active word → yellow
                    parts.append(
                        r"{\c&H00FFFF&\3c&H000000&\b1}" + w["word"] +
                        r"{\c&HFFFFFF&\3c&H000000&\b0}"
                    )
                else:
                    parts.append(w["word"])

            display_text = " ".join(parts)
            t_start = self._fmt_ass_time(word_info["start"])
            t_end   = self._fmt_ass_time(word_info["end"])

            lines.append(f"Dialogue: 0,{t_start},{t_end},Default,,0,0,0,,{display_text}")

        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(header)
            fh.write("\n".join(lines))

        log.info("ASS subtitle written: %s (%d lines)", output_path.name, len(lines))
        return output_path

    @staticmethod
    def _fmt_ass_time(seconds: float) -> str:
        """Convert float seconds → ASS timestamp  H:MM:SS.cs"""
        cs = int(round(seconds * 100))
        h  = cs // 360000; cs %= 360000
        m  = cs // 6000;   cs %= 6000
        s  = cs // 100;    cs %= 100
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 5 — VIDEO STITCHING WITH FFMPEG
# ══════════════════════════════════════════════════════════════════════════════

class VideoStitcher:
    """
    Selects a background clip matched to content category, crops to 9:16,
    overlays TTS audio, and hard-burns ASS subtitles via FFmpeg.

    Background video naming convention (optional but recommended):
        ./assets/backgrounds/<category>_<anything>.mp4
        e.g.  nature_forest.mp4, technology_city.mp4, gaming_minecraft.mp4

    If no category match is found, a random video is used as fallback.
    Supported categories: science, history, psychology, technology, nature, crime, general
    """

    VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

    def select_background(self, category: str = "general") -> Path:
        """
        Pick a background video matched to the content category.
        Falls back to a random video if no category match exists.
        """
        all_videos = [
            f for f in ASSETS_BG_DIR.iterdir()
            if f.suffix.lower() in self.VIDEO_EXTS
        ]
        if not all_videos:
            raise FileNotFoundError(
                f"No background videos found in {ASSETS_BG_DIR}.\n"
                "Add at least one .mp4/.mov/.mkv file to ./assets/backgrounds/"
            )

        # Try to match by filename prefix (e.g. "nature_forest.mp4" matches category "nature")
        category_matches = [
            v for v in all_videos
            if v.stem.lower().startswith(category.lower())
               or category.lower() in v.stem.lower()
        ]

        if category_matches:
            chosen = random.choice(category_matches)
            log.info("Background matched category '%s': %s", category, chosen.name)
        else:
            chosen = random.choice(all_videos)
            log.info(
                "No background matched category '%s', using random: %s",
                category, chosen.name
            )
        return chosen

    def _probe_duration(self, path: Path) -> float:
        """Return media duration in seconds using ffprobe."""
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(json.loads(result.stdout)["format"]["duration"])

    def stitch(
        self,
        background: Path,
        audio: Path,
        subtitles: Path,
        output: Path,
    ) -> Path:
        """
        Produce the final 1080×1920 video:
          1. Random time offset into the background clip
          2. Scale + crop background to exact 9:16 (no black bars)
          3. Replace background audio with narration track
          4. Hard-burn ASS subtitles (karaoke word highlighting)
          5. H.264 + AAC output, faststart flag for instant streaming
        """
        log.info("Probing media durations …")
        bg_dur    = self._probe_duration(background)
        audio_dur = self._probe_duration(audio)

        if bg_dur < audio_dur:
            raise ValueError(
                f"Background ({bg_dur:.1f}s) is shorter than audio ({audio_dur:.1f}s). "
                "Please use a longer background video (recommend ≥ 90s)."
            )

        max_offset = bg_dur - audio_dur
        t_start    = random.uniform(0, max_offset)
        log.info("Background window: start=%.1fs, length=%.1fs", t_start, audio_dur)

        # Escape subtitle path for FFmpeg's subtitles= filter
        # (colons and backslashes must be escaped; forward slashes are safe)
        sub_escaped = str(subtitles.resolve()).replace("\\", "/").replace(":", "\\:")

        output.parent.mkdir(parents=True, exist_ok=True)

        # ── FFmpeg filter explanation ─────────────────────────────────────────
        # scale: fill 1080×1920 while preserving aspect ratio (no black bars).
        #        Uses conditional expression so both landscape and portrait BGs work.
        # crop=1080:1920: centre-crop to exact target resolution.
        # subtitles=: hard-burn ASS file (libass must be compiled into ffmpeg).
        # ─────────────────────────────────────────────────────────────────────
        filter_chain = (
            "[0:v]"
            "scale="
              "'if(gt(iw/ih,9/16), -2, 1080)':"
              "'if(gt(iw/ih,9/16), 1920, -2)',"
            "crop=1080:1920,"
            f"subtitles='{sub_escaped}'"
            "[vout]"
        )

        cmd = [
            "ffmpeg", "-y",
            "-ss",    str(t_start),      # fast seek before input decode
            "-i",     str(background),   # [0] background video
            "-i",     str(audio),        # [1] narration audio
            "-t",     str(audio_dur),    # output duration = audio length
            "-filter_complex", filter_chain,
            "-map",   "[vout]",
            "-map",   "1:a",             # use narration; discard bg audio
            "-c:v",   "libx264",
            "-preset","fast",
            "-crf",   "23",
            "-c:a",   "aac",
            "-b:a",   "192k",
            "-movflags", "+faststart",
            "-pix_fmt",  "yuv420p",
            str(output),
        ]

        log.info("Running FFmpeg — this may take 30–90 seconds …")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            log.error("FFmpeg stderr:\n%s", proc.stderr[-3000:])
            raise RuntimeError(f"FFmpeg exited with code {proc.returncode}.")

        size_mb = output.stat().st_size / (1024 * 1024)
        log.info("Video saved: %s (%.1f MB)", output, size_mb)
        return output


# ══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def _cleanup(*paths: Path) -> None:
    """Delete temp files silently, ignoring missing-file errors."""
    for p in paths:
        try:
            if p and Path(p).exists():
                Path(p).unlink()
                log.debug("Cleaned temp file: %s", p)
        except Exception as exc:
            log.warning("Could not remove %s: %s", p, exc)


def run_pipeline(
    source: str = "random",
    output_path: Optional[Path] = None,
    whisper_model: str = "base",
    keep_temp: bool = False,
) -> Path:
    """
    End-to-end pipeline. Returns path to the rendered video.

    Args:
        source:        'random' | 'hackernews' | 'reddit' | 'mock'
        output_path:   Override default ./output/final_video.mp4
        whisper_model: 'tiny' | 'base' | 'small' | 'medium' | 'large'
        keep_temp:     Keep intermediate .mp3 / .ass files after run
    """
    t0 = time.time()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    audio_path = TEMP_DIR / f"narration_{ts}.mp3"
    subs_path  = TEMP_DIR / f"subtitles_{ts}.ass"
    output     = Path(output_path) if output_path else OUTPUT_VIDEO

    log.info("═" * 60)
    log.info("  FACELESS VIDEO PIPELINE  —  source=%s  model=%s", source, whisper_model)
    log.info("═" * 60)

    try:
        # ── 1. Content ───────────────────────────────────────────────────────
        log.info("[1/5] Fetching source content …")
        sourcer = ContentSource()
        fetch_fn = {
            "hackernews": sourcer.fetch_hackernews,
            "reddit":     sourcer.fetch_reddit_til,
            "mock":       sourcer.fetch_mock,
            "random":     sourcer.fetch_random,
        }.get(source)
        if fetch_fn is None:
            raise ValueError(
                f"Unknown source: {source!r}. "
                "Choose: random | hackernews | reddit | mock"
            )
        raw_content, category = fetch_fn()
        log.info("Content category detected: %s", category)

        # ── 2. Script + Title + Description ──────────────────────────────────
        log.info("[2/5] Generating script, title & description via Groq …")
        result = ScriptGenerator().generate(raw_content)
        log.info("── Title ──\n%s", result.title)
        log.info("── Description ──\n%s", result.description)
        log.info("── Script ──\n%s\n%s", result.script, "─" * 40)

        # ── 3. TTS Audio ─────────────────────────────────────────────────────
        log.info("[3/5] Synthesizing narration with edge-tts …")
        AudioGenerator().generate(result.script, audio_path)

        # ── 4. Subtitles ──────────────────────────────────────────────────────
        log.info("[4/5] Transcribing audio and writing subtitle file …")
        sub_gen = SubtitleGenerator(model_size=whisper_model)
        words   = sub_gen.transcribe(audio_path)
        sub_gen.build_ass(words, subs_path)

        # ── 5. Video ──────────────────────────────────────────────────────────
        log.info("[5/5] Stitching final video with FFmpeg …")
        stitcher   = VideoStitcher()
        background = stitcher.select_background(category)
        final      = stitcher.stitch(background, audio_path, subs_path, output)

        # ── Save metadata alongside the video ─────────────────────────────────
        meta_path = final.with_suffix(".json")
        meta = {
            "generated_at": ts,
            "source":       source,
            "category":     category,
            "title":        result.title,
            "description":  result.description,
            "script":       result.script,
            "background":   background.name,
            "video":        final.name,
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)
        log.info("Metadata saved: %s", meta_path.name)

        elapsed = time.time() - t0
        log.info("═" * 60)
        log.info("  DONE in %.1fs  →  %s", elapsed, final)
        log.info("  Copy-paste ready:")
        log.info("  TITLE: %s", result.title)
        log.info("  DESC:  %s", result.description)
        log.info("═" * 60)
        return final

    finally:
        if not keep_temp:
            _cleanup(audio_path, subs_path)


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Faceless vertical video pipeline — 100% free APIs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        choices=["random", "hackernews", "reddit", "mock"],
        default="random",
        help="Content source (default: random — picks HN/Reddit/mock each run)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output path (default: ./output/final_video.mp4)",
    )
    parser.add_argument(
        "--whisper-model",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper model size (default: base). Tiny is fastest on CPU.",
    )
    parser.add_argument(
        "--keep-temp", action="store_true",
        help="Keep intermediate .mp3 and .ass files for debugging",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            source=args.source,
            output_path=args.output,
            whisper_model=args.whisper_model,
            keep_temp=args.keep_temp,
        )
    except EnvironmentError as exc:
        log.error("Config error: %s", exc)
        sys.exit(1)
    except FileNotFoundError as exc:
        log.error("Missing file: %s", exc)
        sys.exit(1)
    except Exception as exc:
        log.exception("Pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
