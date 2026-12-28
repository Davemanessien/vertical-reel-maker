"""Conversational video-editing agent with run-history memory and LLM/local command parsing."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field

from reel_maker.ai_brain import FreeAIBrain
from reel_maker.color_grade import COLOR_GRADE_PRESETS, normalize_color_grade, parse_color_grade_from_text
from reel_maker.cost_guard import CostGuardError, assert_zero_cost_config
from reel_maker.flow_clips import DEFAULT_FLOW_CLIPS_DIR, FlowClipManifest, ensure_flow_clips_dir
from reel_maker.gdrive import DEFAULT_OUTPUT_FOLDER, GoogleDriveClient, is_drive_url
from reel_maker.pipeline import (
    FlowClipsPausedError,
    PipelineConfig,
    ProgressCallback,
    RenderedStoryResult,
    run_pipeline,
)
from reel_maker.story_finder import resolve_provider
from reel_maker.style_profile import (
    DEFAULT_STYLES_DIR,
    StyleProfile,
    StyleProfileStore,
    analyze_reference_video,
    normalize_profile_name,
)

DEFAULT_HISTORY_FILE = Path("outputs") / "run_history.json"


class EditSettings(BaseModel):
    """Reusable editing recipe remembered across runs for 'edit like the previous one'."""

    min_stories: int = Field(default=5, ge=1, le=20)
    max_stories: int = Field(default=10, ge=1, le=20)
    max_duration: float = Field(default=90.0, gt=1.0, le=300.0)
    crop_mode: Literal["center", "blur"] = "center"
    font_name: str = "Arial"
    font_size: int = Field(default=74, ge=24, le=160)
    highlight_active_word: bool = True
    whisper_model: str = "base"
    whisper_backend: str = "auto"
    language: Optional[str] = None
    llm_provider: str = "auto"
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    fps: int = 30
    crf: Optional[int] = None
    preset: str = "medium"
    video_bitrate: str = "12M"
    enable_hook_detection: bool = True
    enable_hook_zoom: bool = True
    enable_hook_sfx: bool = True
    enable_auto_zoom: bool = True
    color_grade: str = "none"
    renderer: Literal["auto", "hyperframes", "ffmpeg"] = "auto"
    use_flow_clips: bool = False
    style_profile_name: Optional[str] = None
    upload_to_drive: Optional[bool] = None
    drive_folder_name: str = DEFAULT_OUTPUT_FOLDER
    drive_make_public: bool = True
    custom_instructions: Optional[str] = None

    def describe(self) -> str:
        """Return a concise human-readable summary of this editing recipe."""
        count_label = (
            f"{self.min_stories} reels"
            if self.min_stories == self.max_stories
            else f"{self.min_stories}-{self.max_stories} reels"
        )
        hl = "active-word highlight ON" if self.highlight_active_word else "plain captions"
        hook_str = ", 3-5s hook+SFX" if self.enable_hook_detection else ""
        zoom_str = ", 3-5s auto-zoom" if self.enable_auto_zoom else ""
        grade_key = normalize_color_grade(self.color_grade)
        grade_str = f", color grade '{COLOR_GRADE_PRESETS[grade_key].label}'" if grade_key != "none" else ""
        style_str = f", style profile '{self.style_profile_name}'" if self.style_profile_name else ""
        drive = (
            f", upload to Drive '{self.drive_folder_name}'"
            if self.upload_to_drive
            else ""
        )
        notes = f", focus: '{self.custom_instructions}'" if self.custom_instructions else ""
        return (
            f"{count_label}, max {self.max_duration:.0f}s, {self.crop_mode} 9:16 1080p ({self.video_bitrate} H.264), "
            f"{self.font_size}px captions ({hl}){hook_str}{zoom_str}{grade_str}{style_str}{drive}{notes}"
        )


class RunRecord(BaseModel):
    """Persisted metadata about a completed editing run."""

    run_id: str
    created_at: str
    source_video: str
    user_instruction: str
    settings: EditSettings
    output_dir: str
    reel_count: int
    reel_files: List[str] = Field(default_factory=list)
    drive_links: List[str] = Field(default_factory=list)


class RunHistoryStore:
    """JSON-backed persistence of completed editing runs."""

    def __init__(self, history_path: Path = DEFAULT_HISTORY_FILE) -> None:
        self.history_path = Path(history_path)

    def load(self) -> List[RunRecord]:
        if not self.history_path.is_file():
            return []
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [RunRecord.model_validate(item) for item in raw]
        except Exception:
            return []
        return []

    def get_latest(self) -> Optional[RunRecord]:
        records = self.load()
        return records[-1] if records else None

    def append(self, record: RunRecord) -> None:
        records = self.load()
        records.append(record)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(
            json.dumps([r.model_dump() for r in records[-50:]], indent=2),
            encoding="utf-8",
        )


class AgentDecision(BaseModel):
    """Structured plan inferred from a typed or voice-transcribed user instruction."""

    action: Literal["run_pipeline", "copy_style", "reply"] = Field(
        description=(
            "'run_pipeline' to generate reels now, 'copy_style' to download & analyze a "
            "reference video into a saved style profile, or 'reply' to answer/clarify."
        )
    )
    assistant_reply: str = Field(
        description="Friendly, concise response to display in the chat box."
    )
    use_previous_settings: bool = Field(
        default=False,
        description="True if the user asks to edit like the previous video/run or repeat last settings/style.",
    )
    video_source: Optional[str] = Field(
        default=None,
        description="Video URL or local file path mentioned directly in the user message, if any.",
    )
    style_name: Optional[str] = Field(
        default=None,
        description="Name of a style profile to save (for copy_style) or apply (for run_pipeline), e.g. 'my-youtube-style'.",
    )
    min_stories: Optional[int] = Field(default=None, ge=1, le=20)
    max_stories: Optional[int] = Field(default=None, ge=1, le=20)
    max_duration: Optional[float] = Field(default=None, gt=1.0, le=300.0)
    crop_mode: Optional[Literal["center", "blur"]] = None
    font_size: Optional[int] = Field(default=None, ge=24, le=160)
    highlight_active_word: Optional[bool] = None
    enable_hook_detection: Optional[bool] = None
    enable_auto_zoom: Optional[bool] = None
    enable_hook_sfx: Optional[bool] = None
    color_grade: Optional[str] = None
    use_flow_clips: Optional[bool] = None
    upload_to_drive: Optional[bool] = None
    drive_folder_name: Optional[str] = None
    reuse_transcript: Optional[bool] = None
    custom_instructions: Optional[str] = Field(
        default=None,
        description="Any creative focus mentioned by the user (e.g. 'focus on funny moments').",
    )


@dataclass
class AgentResponse:
    """Result returned by ReelEditorAgent after handling a chat or voice turn."""

    reply: str
    ran_pipeline: bool = False
    settings_used: Optional[EditSettings] = None
    results: List[RenderedStoryResult] = field(default_factory=list)
    output_dir: Optional[Path] = None
    decision: Optional[AgentDecision] = None
    saved_style: Optional[StyleProfile] = None
    saved_style_path: Optional[Path] = None
    paused_for_flow: bool = False
    flow_manifest: Optional[FlowClipManifest] = None


AGENT_SYSTEM_PROMPT = """You are an AI vertical video editor assistant inside a web app.
You help users turn long videos (local files or Google Drive links) into 1080p reels with Whisper captions, and copy editing styles from reference videos.

Decide which action to take:
- `action: "copy_style"`: when the user provides a reference video link/path and asks to copy, analyze, extract, or learn its style (e.g. "copy style from https://... and name it my-youtube-style"). Put the URL/path in `video_source` and the desired profile name in `style_name`.
- `action: "run_pipeline"`: when the user asks to edit or make reels (e.g. "make 5 reels from this video", "edit this video like the previous one", "apply my-youtube-style to this video").
  - If NO video is attached and none is mentioned, set `action = "reply"` and ask them to upload a video or paste a link.
  - If the user mentions a saved style name, set `style_name`.
  - If the user says "like the previous one" / "same style as last time", set `use_previous_settings = true`.
- `action: "reply"`: for questions, listing styles, or clarifications.
- If the user requests an exact reel count (e.g. "make 5 reels"), set BOTH `min_stories = 5` and `max_stories = 5`.
- Return ONLY valid JSON matching the schema.
"""


def _extract_json_block(raw: str) -> str:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        return cleaned[first : last + 1]
    return cleaned


def _extract_video_source_from_text(text: str) -> Optional[str]:
    """Pull any HTTP(S) video URL (Drive, YouTube, TikTok, direct MP4) or local video path from text."""
    url_match = re.search(r"https?://[^\s\"'<>]+", text)
    if url_match:
        return url_match.group(0).rstrip(".,);")

    # Quoted local path ending in a common video extension.
    quoted = re.search(
        r"[\"']([^\"']+\.(?:mp4|mov|mkv|webm|avi|m4v))[\"']",
        text,
        flags=re.IGNORECASE,
    )
    if quoted:
        return quoted.group(1)

    unquoted = re.search(
        r"((?:[A-Za-z]:\\|\.{0,2}[\\/]|[\w.-]+[\\/])?[\w./\\-]+\.(?:mp4|mov|mkv|webm|avi|m4v))",
        text,
        flags=re.IGNORECASE,
    )
    if unquoted:
        return unquoted.group(1)
    return None


def _extract_style_name_from_text(text: str, known_styles: List[str]) -> Optional[str]:
    """Extract an explicit style profile name from commands like 'save as my-youtube-style' or 'using my-youtube-style'."""
    named_patterns = (
        r"(?:save(?:\s+it)?\s+as|name(?:\s+it)?|call(?:\s+it)?|as\s+style|named|called)\s+[\"']?([a-zA-Z0-9][a-zA-Z0-9_-]{1,50})[\"']?",
        r"(?:using|with|apply|in)\s+(?:the\s+)?(?:style\s+(?:profile\s+)?)?[\"']?([a-zA-Z0-9][a-zA-Z0-9_-]{1,50})[\"']?\s+style\b",
        r"(?:style(?:\s+profile)?)\s+[\"']?([a-zA-Z0-9][a-zA-Z0-9_-]{1,50})[\"']?",
    )
    for pat in named_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            candidate = normalize_profile_name(m.group(1))
            if candidate not in {"from", "of", "this", "the", "a", "an", "profile", "video", "previous", "last"}:
                return candidate

    lower = text.lower()
    for name in known_styles:
        if name.lower() in lower:
            return name
    return None


_SPOKEN_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


def _normalize_spoken_numbers(text: str) -> str:
    """Convert spoken English numbers (e.g. 'five', 'forty five') into digits for voice transcripts."""
    # Compound tens + ones like "forty five" / "forty-five" -> "45"
    tens = "(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    ones = "(?:one|two|three|four|five|six|seven|eight|nine)"

    def _compound_repl(match: re.Match[str]) -> str:
        t_val = int(_SPOKEN_NUMBERS[match.group(1).lower()])
        o_val = int(_SPOKEN_NUMBERS[match.group(2).lower()])
        return str(t_val + o_val)

    normalized = re.sub(
        rf"\b({tens})[\s-]+({ones})\b",
        _compound_repl,
        text,
        flags=re.IGNORECASE,
    )
    single_pat = r"\b(" + "|".join(_SPOKEN_NUMBERS.keys()) + r")\b"
    normalized = re.sub(
        single_pat,
        lambda m: _SPOKEN_NUMBERS[m.group(1).lower()],
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def _parse_instruction_local(
    instruction: str,
    active_video: Optional[str],
    previous_run: Optional[RunRecord],
    known_styles: Optional[List[str]] = None,
    latest_style: Optional[StyleProfile] = None,
) -> AgentDecision:
    """Deterministic natural-language command parser for offline/no-API-key operation."""
    text = instruction.strip()
    lower = text.lower()
    lower_nums = _normalize_spoken_numbers(lower)
    known = known_styles or []

    extracted_source = _extract_video_source_from_text(text)
    extracted_style_name = _extract_style_name_from_text(text, known)
    effective_video = extracted_source or active_video

    # List saved style profiles query
    if re.search(r"\b(list|show|what)\b.*\b(style\s+profiles?|saved\s+styles?|my\s+styles?)\b", lower):
        if not known:
            return AgentDecision(
                action="reply",
                assistant_reply=(
                    "No style profiles saved yet. Give me a reference video link and say: "
                    "*\"copy style from https://... and save as my-youtube-style\"*."
                ),
            )
        listing = ", ".join(f"`{s}`" for s in known)
        return AgentDecision(
            action="reply",
            assistant_reply=f"Saved style profiles: {listing}. Say *\"edit this video using {known[0]}\"* to apply one!",
        )

    # Copy / analyze style from a reference video
    is_copy_style = bool(
        re.search(
            r"\b(copy|analyze|extract|learn|clone|save|capture)\s+(the\s+)?(editing\s+)?style\b|"
            r"\bstyle\s+copy\b|\bcreate\s+(a\s+)?style\s+profile\b",
            lower,
        )
    )
    if is_copy_style:
        if not effective_video:
            return AgentDecision(
                action="reply",
                assistant_reply=(
                    "Paste a reference video link (YouTube, Google Drive, or direct URL) or upload one, "
                    "for example: *\"copy style from https://... and save as my-youtube-style\"*."
                ),
            )
        chosen_name = extracted_style_name or "custom-style"
        return AgentDecision(
            action="copy_style",
            assistant_reply=f"Analyzing reference video and saving style profile `{chosen_name}`...",
            video_source=effective_video,
            style_name=chosen_name,
        )

    # Conversational / help / inspection queries (no pipeline run)
    if re.search(r"\b(previous|last)\s+settings?\b|\bwhat\s+did\s+(we|you)\s+use\b", lower) and not re.search(
        r"\b(edit|make|create|generate|render|process|cut|turn|apply|do|run)\b", lower
    ):
        if previous_run is None and latest_style is None:
            return AgentDecision(
                action="reply",
                assistant_reply="No previous edits or style profiles are saved yet. Attach a video and tell me how many reels to make!",
            )
        parts = []
        if previous_run is not None:
            parts.append(
                f"Last edit on `{Path(previous_run.source_video).name}`: "
                f"**{previous_run.settings.describe()}** ({previous_run.reel_count} reels)."
            )
        if latest_style is not None:
            parts.append(f"Latest saved style profile: {latest_style.describe()}.")
        return AgentDecision(action="reply", assistant_reply="\n\n".join(parts))

    if re.fullmatch(r"(hi|hello|hey|help|\?|what can you do\??)", lower):
        return AgentDecision(
            action="reply",
            assistant_reply=(
                "Attach a video or paste a link, then tell me (by typing or voice) what you want:\n"
                "- *\"Make 5 reels from this video\"*\n"
                "- *\"Copy style from https://... and save as my-youtube-style\"*\n"
                "- *\"Edit this video like the previous one\"*\n"
                "- *\"Edit this video using my-youtube-style\"*"
            ),
        )

    use_previous = bool(
        re.search(
            r"\b(like\s+the\s+(previous|last)|same\s+(as|style|settings)\s+(the\s+)?(previous|last|before)|"
            r"repeat\s+(the\s+)?(previous|last)|previous\s+(one|video|style|edit))\b",
            lower,
        )
    )

    # Number of reels: "5 to 8 reels", "between six and nine clips", or "make five reels"
    min_stories: Optional[int] = None
    max_stories: Optional[int] = None
    range_match = re.search(
        r"\b(\d{1,2})\s*(?:to|-|–|and)\s*(\d{1,2})\s*(?:short\s+)?(?:reels?|clips?|shorts?|videos?|stories?)\b",
        lower_nums,
    )
    if range_match:
        a, b = int(range_match.group(1)), int(range_match.group(2))
        min_stories, max_stories = max(1, min(a, b)), min(20, max(a, b))
    else:
        single_match = re.search(
            r"\b(\d{1,2})\s*(?:short\s+|vertical\s+|hd\s+)?(?:reels?|clips?|shorts?|videos?|stories?)\b",
            lower_nums,
        )
        if single_match:
            n = max(1, min(20, int(single_match.group(1))))
            min_stories = n
            max_stories = n
        elif re.search(r"\b(?:a|one|the|single)\s+(?:highlight\s+|event\s+|short\s+|vertical\s+|hd\s+)?reel\b", lower):
            min_stories = 1
            max_stories = 1

    # Duration: "under 60 seconds", "max forty five seconds", "30 second reels"
    max_duration: Optional[float] = None
    dur_match = re.search(
        r"(?:under|max(?:imum)?|up\s+to|limit(?:ed)?\s+to|below|less\s+than)?\s*(\d{1,3})\s*(?:s|sec|secs|second|seconds)\b",
        lower_nums,
    )
    if dur_match:
        secs = float(dur_match.group(1))
        if 5.0 <= secs <= 300.0:
            max_duration = secs

    # Crop / framing mode
    crop_mode: Optional[Literal["center", "blur"]] = None
    if re.search(r"\b(blur|blurred|letterbox|pillarbox|backdrop|full\s+frame)\b", lower):
        crop_mode = "blur"
    elif re.search(r"\b(center\s*crop|crop\s+to\s+fill|fill\s+screen|zoom\s+crop)\b", lower):
        crop_mode = "center"

    # Caption highlight & font size
    highlight_active_word: Optional[bool] = None
    if re.search(r"\b(no|without|disable|turn\s+off|remove)\s+(word\s+|yellow\s+)?highlight", lower) or "plain captions" in lower:
        highlight_active_word = False
    elif re.search(r"\b(with|enable|turn\s+on|add)\s+(word\s+|yellow\s+)?highlight", lower):
        highlight_active_word = True

    font_size: Optional[int] = None
    font_match = re.search(r"\b(\d{2,3})\s*(?:px|pt)\b|font\s+size\s+(\d{2,3})\b", lower)
    if font_match:
        val = int(font_match.group(1) or font_match.group(2))
        if 24 <= val <= 160:
            font_size = val
    elif "bigger captions" in lower or "larger captions" in lower:
        font_size = 90
    elif "smaller captions" in lower:
        font_size = 56

    # Hook detection, SFX, and auto-zoom toggles
    enable_hook_detection: Optional[bool] = None
    if re.search(r"\b(no|without|disable|turn\s+off|skip)\s+(opening\s+)?hook\b", lower):
        enable_hook_detection = False
    elif re.search(r"\b(with|enable|add|detect)\s+(opening\s+)?hook\b", lower):
        enable_hook_detection = True

    enable_auto_zoom: Optional[bool] = None
    if re.search(r"\b(no|without|disable|turn\s+off)\s+(auto[\s-]?zoom|zoom|cuts)\b", lower):
        enable_auto_zoom = False
    elif re.search(r"\b(with|enable|add)\s+(auto[\s-]?zoom|zoom)\b", lower):
        enable_auto_zoom = True

    enable_hook_sfx: Optional[bool] = None
    if re.search(r"\b(no|without|disable|mute)\s+(sound\s+effects?|sfx|sound\s+emphasis)\b", lower):
        enable_hook_sfx = False

    color_grade = parse_color_grade_from_text(text)

    use_flow_clips: Optional[bool] = None
    if re.search(r"\b(flow|ai\s+b-?roll|ai\s+clips?|ai\s+footage|flow_clips|resume\s+edit)\b", lower):
        use_flow_clips = True
    elif re.search(r"\b(no|without|skip)\s+(flow|ai\s+b-?roll|ai\s+clips?)\b", lower):
        use_flow_clips = False

    # Google Drive upload intent
    upload_to_drive: Optional[bool] = None
    if re.search(r"\b(don'?t|do\s+not|no|skip)\s+upload", lower) or "local only" in lower:
        upload_to_drive = False
    elif re.search(r"\b(upload|save|push|send)\b.*\bdrive\b", lower):
        upload_to_drive = True

    reuse_transcript: Optional[bool] = None
    if re.search(r"\b(reuse\s+transcript|re-?render|same\s+transcript|just\s+change\s+captions)\b", lower):
        reuse_transcript = True

    # Creative focus notes (e.g. "focus on funny moments")
    custom_instructions: Optional[str] = None
    focus_match = re.search(r"\b(?:focus(?:ing)?\s+on|about|highlighting|emphasiz(?:e|ing))\s+([^.,;!\n]+)", text, flags=re.IGNORECASE)
    if focus_match:
        custom_instructions = focus_match.group(1).strip()

    is_edit_command = bool(
        use_previous
        or extracted_style_name is not None
        or use_flow_clips is not None
        or color_grade is not None
        or min_stories is not None
        or max_duration is not None
        or crop_mode is not None
        or highlight_active_word is not None
        or font_size is not None
        or upload_to_drive is not None
        or extracted_source is not None
        or re.search(
            r"\b(make|create|generate|edit|cut|turn|render|process|produce|build|extract|re-?edit|apply|resume|combine|merge|form|stitch|compile|assemble)\b",
            lower,
        )
    )

    if not is_edit_command:
        return AgentDecision(
            action="reply",
            assistant_reply=(
                "I'm ready to edit! Try saying *\"make 5 reels from this video\"*, "
                "*\"copy style from <link> as my-youtube-style\"*, or *\"edit this video like the previous one\"*."
            ),
        )

    if use_previous and previous_run is None and latest_style is None:
        return AgentDecision(
            action="reply",
            assistant_reply=(
                "I don't have a previous edit or style profile saved yet. Copy a reference video's style "
                "or run your first edit, and I'll remember it for *\"edit this video like the previous one\"*!"
            ),
        )

    if not effective_video:
        return AgentDecision(
            action="reply",
            assistant_reply=(
                "Got it — please upload a video, pick a local file in the sidebar, or paste a "
                "Google Drive link in the chat so I know which video to edit."
            ),
        )

    return AgentDecision(
        action="run_pipeline",
        assistant_reply="Starting your edit now!",
        use_previous_settings=use_previous,
        video_source=extracted_source,
        style_name=extracted_style_name,
        min_stories=min_stories,
        max_stories=max_stories,
        max_duration=max_duration,
        crop_mode=crop_mode,
        font_size=font_size,
        highlight_active_word=highlight_active_word,
        enable_hook_detection=enable_hook_detection,
        enable_auto_zoom=enable_auto_zoom,
        enable_hook_sfx=enable_hook_sfx,
        color_grade=color_grade,
        use_flow_clips=use_flow_clips,
        upload_to_drive=upload_to_drive,
        reuse_transcript=reuse_transcript,
        custom_instructions=custom_instructions,
    )


def _parse_instruction_llm(
    instruction: str,
    active_video: Optional[str],
    previous_run: Optional[RunRecord],
    chat_history: List[dict[str, str]],
    provider: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> AgentDecision:
    """Use the swappable Free AI Brain (local Ollama or free-tier Gemini) to interpret chat/voice instructions."""
    prev_summary = (
        json.dumps(
            {
                "source_video": previous_run.source_video,
                "user_instruction": previous_run.user_instruction,
                "settings": previous_run.settings.model_dump(),
            },
            indent=2,
        )
        if previous_run
        else "None (no previous edit recorded yet)"
    )
    recent_turns = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in chat_history[-6:]
    )
    prompt = (
        f"Active attached video: {active_video or 'None'}\n"
        f"Previous completed run:\n{prev_summary}\n\n"
        f"Recent conversation:\n{recent_turns or '(empty)'}\n\n"
        f"Latest user instruction:\n{instruction}\n"
    )

    brain = FreeAIBrain(provider=provider, model=model, ollama_host=base_url)
    return brain.generate_structured_json(
        system_instruction=AGENT_SYSTEM_PROMPT,
        user_prompt=prompt,
        schema_model=AgentDecision,
        operation="agent_command_parse",
    )


class ReelEditorAgent:
    """Stateful zero-cost conversational editing agent powering the web UI."""

    def __init__(
        self,
        history_store: Optional[RunHistoryStore] = None,
        style_store: Optional[StyleProfileStore] = None,
        output_root: Path = Path("outputs"),
        download_dir: Path = Path("downloads"),
        styles_dir: Path = DEFAULT_STYLES_DIR,
        flow_clips_dir: Path = DEFAULT_FLOW_CLIPS_DIR,
    ) -> None:
        self.output_root = Path(output_root)
        self.download_dir = Path(download_dir)
        self.flow_clips_dir = ensure_flow_clips_dir(flow_clips_dir)
        self.history = history_store or RunHistoryStore(self.output_root / "run_history.json")
        self.styles = style_store or StyleProfileStore(styles_dir)

    def parse_instruction(
        self,
        instruction: str,
        active_video: Optional[str] = None,
        chat_history: Optional[List[dict[str, str]]] = None,
        llm_provider: str = "auto",
        llm_model: Optional[str] = None,
        llm_base_url: Optional[str] = None,
    ) -> AgentDecision:
        """Interpret a typed or voice-transcribed instruction into a structured AgentDecision."""
        assert_zero_cost_config(llm_provider=llm_provider, llm_base_url=llm_base_url)
        previous_run = self.history.get_latest()
        known_styles = self.styles.list_names()
        latest_style = self.styles.get_latest()
        resolved = "local"
        if llm_provider != "local":
            try:
                resolved = resolve_provider(llm_provider, base_url=llm_base_url)
            except Exception:
                resolved = "local"

        if resolved in {"ollama", "gemini"}:
            try:
                return _parse_instruction_llm(
                    instruction=instruction,
                    active_video=active_video,
                    previous_run=previous_run,
                    chat_history=chat_history or [],
                    provider=resolved,
                    model=llm_model,
                    base_url=llm_base_url,
                )
            except Exception:
                pass

        return _parse_instruction_local(
            instruction=instruction,
            active_video=active_video,
            previous_run=previous_run,
            known_styles=known_styles,
            latest_style=latest_style,
        )

    def resolve_effective_settings(
        self,
        decision: AgentDecision,
        base_settings: Optional[EditSettings] = None,
    ) -> EditSettings:
        """Merge previous run settings / latest style profile and explicit overrides into final EditSettings."""
        previous_run = self.history.get_latest()
        latest_style = self.styles.get_latest()

        if decision.use_previous_settings and previous_run is not None:
            merged = previous_run.settings.model_copy(deep=True)
            if base_settings is not None:
                merged.llm_provider = base_settings.llm_provider
                if base_settings.llm_model:
                    merged.llm_model = base_settings.llm_model
                if base_settings.llm_base_url:
                    merged.llm_base_url = base_settings.llm_base_url
                merged.whisper_backend = base_settings.whisper_backend
            # If a newer style profile was copied after the last edit run, apply it automatically!
            if latest_style is not None and (
                not merged.style_profile_name or latest_style.created_at > previous_run.created_at
            ):
                merged.style_profile_name = latest_style.name
        else:
            merged = (base_settings or EditSettings()).model_copy(deep=True)
            if decision.use_previous_settings and latest_style is not None:
                merged.style_profile_name = latest_style.name

        if decision.style_name:
            merged.style_profile_name = normalize_profile_name(decision.style_name)

        if decision.min_stories is not None:
            merged.min_stories = decision.min_stories
        if decision.max_stories is not None:
            merged.max_stories = decision.max_stories
        if merged.max_stories < merged.min_stories:
            merged.max_stories = merged.min_stories
        if decision.max_duration is not None:
            merged.max_duration = decision.max_duration
        if decision.crop_mode is not None:
            merged.crop_mode = decision.crop_mode
        if decision.font_size is not None:
            merged.font_size = decision.font_size
        if decision.highlight_active_word is not None:
            merged.highlight_active_word = decision.highlight_active_word
        if decision.enable_hook_detection is not None:
            merged.enable_hook_detection = decision.enable_hook_detection
            merged.enable_hook_zoom = decision.enable_hook_detection
        if decision.enable_auto_zoom is not None:
            merged.enable_auto_zoom = decision.enable_auto_zoom
        if decision.enable_hook_sfx is not None:
            merged.enable_hook_sfx = decision.enable_hook_sfx
        if decision.color_grade is not None:
            merged.color_grade = normalize_color_grade(decision.color_grade)
        if decision.use_flow_clips is not None:
            merged.use_flow_clips = decision.use_flow_clips
        if decision.upload_to_drive is not None:
            merged.upload_to_drive = decision.upload_to_drive
        if decision.drive_folder_name is not None:
            merged.drive_folder_name = decision.drive_folder_name
        if decision.custom_instructions is not None:
            merged.custom_instructions = decision.custom_instructions

        return merged

    def handle_instruction(
        self,
        instruction: str,
        active_video: Optional[str] = None,
        active_videos: Optional[List[str]] = None,
        base_settings: Optional[EditSettings] = None,
        chat_history: Optional[List[dict[str, str]]] = None,
        progress_callback: Optional[ProgressCallback] = None,
        drive_client: Optional[GoogleDriveClient] = None,
        drive_credentials_path: Optional[Path] = None,
        drive_token_path: Optional[Path] = None,
    ) -> AgentResponse:
        """Parse an instruction (typed or voice-transcribed), copy a style or run the pipeline, and save history."""
        defaults = base_settings or EditSettings()
        # Support multiple attached videos AND multiple pasted Drive links in one message!
        pasted_drive_links = re.findall(r"https?://(?:drive|docs)\.google\.com/[^\s\"'<>]+", instruction or "")
        selected_videos: List[str] = [str(v).strip() for v in (active_videos or []) if str(v).strip()]
        if not selected_videos and active_video and str(active_video).strip():
            selected_videos = [str(active_video).strip()]
        primary_active = selected_videos[0] if selected_videos else active_video

        decision = self.parse_instruction(
            instruction=instruction,
            active_video=primary_active,
            chat_history=chat_history,
            llm_provider=defaults.llm_provider,
            llm_model=defaults.llm_model,
            llm_base_url=defaults.llm_base_url,
        )

        # Handle Style Copy requests ("copy style from <link> as my-youtube-style")
        if decision.action == "copy_style":
            ref_source = decision.video_source or active_video
            if not ref_source:
                return AgentResponse(
                    reply="Please provide a reference video link or upload a reference video to copy its style.",
                    ran_pipeline=False,
                    decision=decision,
                )
            profile_name = normalize_profile_name(decision.style_name or "custom-style")
            if progress_callback:
                progress_callback(0.15, f"Downloading & analyzing reference video for style '{profile_name}'...")
            profile, saved_path = analyze_reference_video(
                source=ref_source,
                profile_name=profile_name,
                styles_dir=self.styles.styles_dir,
                download_dir=self.download_dir / "references",
                llm_provider=defaults.llm_provider,
                llm_model=defaults.llm_model,
                llm_base_url=defaults.llm_base_url,
                drive_client=drive_client,
                drive_credentials_path=drive_credentials_path,
                drive_token_path=drive_token_path,
                save_profile=True,
            )
            if progress_callback:
                progress_callback(1.0, f"Saved style profile '{profile.name}'!")
            reply = (
                f"Saved reusable style profile **`{profile.name}`** (`{saved_path.name if saved_path else profile.name + '.json'}`)!\n\n"
                f"- **Aspect ratio:** {profile.aspect_ratio} ({profile.width}×{profile.height}, `{profile.crop_mode}` framing)\n"
                f"- **Average cut length:** {profile.average_cut_length_seconds:.1f}s ({profile.cut_count_detected} cuts detected)\n"
                f"- **Captions:** {profile.captions.font_name}, {profile.captions.font_size}px, "
                f"`{profile.captions.primary_color_hex}` (highlight `{profile.captions.highlight_color_hex}`), position `{profile.captions.position}`\n"
                f"- **Zoom pattern:** `{profile.zoom.pattern}` ({profile.zoom.min_zoom:.2f}x–{profile.zoom.max_zoom:.2f}x every {profile.zoom.interval_seconds:.1f}s)\n"
                f"- **Transitions:** `{profile.transitions.primary_type}`"
                + (f" ({profile.transitions.duration_seconds:.2f}s)" if profile.transitions.duration_seconds > 0 else "")
                + "\n"
                f"- **Background music:** "
                + (
                    f"{profile.background_music.energy_level} ({profile.background_music.estimated_volume_db:.0f} dB"
                    + (f", ~{int(profile.background_music.tempo_bpm)} BPM" if profile.background_music.tempo_bpm else "")
                    + ")"
                    if profile.background_music.has_music
                    else "none detected"
                )
                + "\n\nNow attach any new video and say **\"edit this video like the previous one\"** "
                f"or **\"edit this video using {profile.name}\"**!"
            )
            return AgentResponse(
                reply=reply,
                ran_pipeline=False,
                decision=decision,
                saved_style=profile,
                saved_style_path=saved_path,
            )

        if decision.action != "run_pipeline":
            return AgentResponse(
                reply=decision.assistant_reply,
                ran_pipeline=False,
                decision=decision,
            )

        if len(pasted_drive_links) >= 2:
            target_videos = pasted_drive_links
        elif decision.video_source and decision.video_source not in selected_videos and len(selected_videos) <= 1:
            target_videos = [decision.video_source]
        elif selected_videos:
            target_videos = selected_videos
        elif decision.video_source:
            target_videos = [decision.video_source]
        else:
            target_videos = []

        target_video = target_videos[0] if target_videos else None
        if not target_video:
            return AgentResponse(
                reply=(
                    "Please upload one or more videos, pick local files in the sidebar, or paste "
                    "Google Drive link(s) so I can generate your reel(s)."
                ),
                ran_pipeline=False,
                decision=decision,
            )

        previous_run = self.history.get_latest()
        latest_style = self.styles.get_latest()
        if decision.use_previous_settings and previous_run is None and latest_style is None:
            return AgentResponse(
                reply="There is no previous edit or style profile saved yet to copy settings from.",
                ran_pipeline=False,
                decision=decision,
            )

        effective = self.resolve_effective_settings(decision, base_settings=defaults)
        # When combining 2+ marked event clips and no explicit reel count was requested, build 1 cohesive highlight reel!
        if len(target_videos) >= 2 and decision.min_stories is None and decision.max_stories is None:
            effective.min_stories = 1
            effective.max_stories = 1

        # Resolve LLM provider gracefully when no API key is configured in the environment.
        effective_provider = effective.llm_provider
        if effective_provider == "auto":
            try:
                effective_provider = resolve_provider("auto")
            except RuntimeError:
                effective_provider = "local"

        # Reuse cached transcript automatically if re-editing the exact same source video.
        reuse_transcript = bool(decision.reuse_transcript)
        cached_transcript_file = self.output_root / "transcript.json"
        if len(target_videos) == 1 and not reuse_transcript and previous_run is not None and cached_transcript_file.is_file():
            if str(previous_run.source_video) == str(target_video):
                reuse_transcript = True

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_output_dir = self.output_root

        config = PipelineConfig(
            video_path=target_video,
            video_paths=target_videos if len(target_videos) >= 2 else None,
            output_dir=run_output_dir,
            whisper_model=effective.whisper_model,
            whisper_backend=effective.whisper_backend,
            language=effective.language,
            llm_provider=effective_provider,
            llm_model=effective.llm_model,
            llm_base_url=effective.llm_base_url,
            min_stories=effective.min_stories,
            max_stories=effective.max_stories,
            max_duration=effective.max_duration,
            crop_mode=effective.crop_mode,
            fps=effective.fps,
            crf=effective.crf,
            preset=effective.preset,
            video_bitrate=effective.video_bitrate,
            font_name=effective.font_name,
            font_size=effective.font_size,
            highlight_active_word=effective.highlight_active_word,
            enable_hook_detection=effective.enable_hook_detection,
            enable_hook_zoom=effective.enable_hook_zoom,
            enable_hook_sfx=effective.enable_hook_sfx,
            enable_auto_zoom=effective.enable_auto_zoom,
            color_grade=normalize_color_grade(effective.color_grade),
            style_profile=effective.style_profile_name,
            styles_dir=self.styles.styles_dir,
            renderer=effective.renderer,
            use_flow_clips=effective.use_flow_clips,
            flow_clips_dir=self.flow_clips_dir,
            pause_for_missing_flow_clips=True,
            reuse_transcript=reuse_transcript,
            custom_instructions=effective.custom_instructions,
            upload_to_drive=effective.upload_to_drive,
            drive_folder_name=effective.drive_folder_name,
            drive_credentials_path=drive_credentials_path,
            drive_token_path=drive_token_path,
            drive_make_public=effective.drive_make_public,
            download_dir=self.download_dir,
            drive_client=drive_client,
            progress_callback=progress_callback,
        )

        try:
            results = run_pipeline(config)
        except FlowClipsPausedError as paused:
            manifest = paused.manifest
            pending_lines = "\n".join(
                f"- **Clip {i}** (`{r.expected_filename}`, {r.duration_seconds:.0f}s, {r.aspect_ratio}): {r.flow_prompt}"
                for i, r in enumerate(manifest.pending_requests, start=1)
            )
            pause_reply = (
                f"⏸️ **Paused for Manual Google Flow AI Clips ({len(manifest.pending_requests)} clip(s) needed)**\n\n"
                f"Ready-to-paste prompts were saved to **`{manifest.prompts_markdown_path}`**.\n"
                f"1. Open **Google Flow** using your free daily credits and paste each prompt below.\n"
                f"2. Download the `.mp4` clip(s) and drop them into **`{manifest.flow_clips_dir}`**.\n"
                f"3. Say **\"resume edit\"** (or click **Resume Edit** in the Flow panel) and I will splice them right into your reels!\n\n"
                f"{pending_lines}"
            )
            return AgentResponse(
                reply=pause_reply,
                ran_pipeline=False,
                settings_used=effective,
                output_dir=run_output_dir,
                decision=decision,
                paused_for_flow=True,
                flow_manifest=manifest,
            )

        record = RunRecord(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            source_video=str(target_video),
            user_instruction=instruction,
            settings=effective,
            output_dir=str(run_output_dir.resolve()),
            reel_count=len(results),
            reel_files=[str(r.video_path) for r in results],
            drive_links=[r.drive_reel_link for r in results if r.drive_reel_link],
        )
        self.history.append(record)

        copied_note = (
            f" (applying style `{effective.style_profile_name}`)"
            if effective.style_profile_name
            else (
                " (reusing your previous edit style)"
                if decision.use_previous_settings and previous_run is not None
                else ""
            )
        )
        drive_note = ""
        drive_links = [r.drive_reel_link for r in results if r.drive_reel_link]
        if drive_links:
            drive_note = f" Uploaded all {len(drive_links)} reels to Google Drive (`{effective.drive_folder_name}`)."

        if len(target_videos) >= 2:
            reply = (
                f"Done! Picked the best shots from **{len(target_videos)} marked event clips** and generated "
                f"**{len(results)} 1080p H.264 reel(s)**{copied_note} using: {effective.describe()}.{drive_note}"
            )
        else:
            reply = (
                f"Done! Generated **{len(results)} 1080p H.264 reels**{copied_note} using: "
                f"{effective.describe()}.{drive_note}"
            )
        return AgentResponse(
            reply=reply,
            ran_pipeline=True,
            settings_used=effective,
            results=results,
            output_dir=run_output_dir,
            decision=decision,
        )
