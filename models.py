"""Data models for transcription, story angles, and rendered reels."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    """A single transcribed word with start and end timestamps in seconds."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class TranscriptSegment(BaseModel):
    """A Whisper transcript segment with optional word-level timestamps."""

    id: int
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: List[WordTimestamp] = Field(default_factory=list)


class Transcript(BaseModel):
    """Full video transcription payload."""

    source_video: str
    duration: float = Field(ge=0.0)
    language: Optional[str] = None
    model: str = "unknown"
    segments: List[TranscriptSegment] = Field(default_factory=list)

    def to_timestamped_text(self) -> str:
        """Render the transcript with [MM:SS.ss - MM:SS.ss] timestamps for LLM prompts."""
        lines: List[str] = []
        for seg in self.segments:
            text = seg.text.strip()
            if not text:
                continue
            lines.append(f"[{seg.start:07.2f}s - {seg.end:07.2f}s] {text}")
        return "\n".join(lines)


class StorySegment(BaseModel):
    """A selected clip range (in source video seconds) belonging to a story angle."""

    start: float = Field(
        ge=0.0,
        description="Start timestamp in seconds from the source transcript.",
    )
    end: float = Field(
        ge=0.0,
        description="End timestamp in seconds from the source transcript (must be > start).",
    )
    reason: str = Field(
        default="",
        description="Brief explanation of why this clip is essential to the story.",
    )

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class HookSelection(BaseModel):
    """The strongest 3-5 second viral hook detected via transcript + audio energy."""

    start: float = Field(ge=0.0, description="Start timestamp in source video seconds.")
    end: float = Field(ge=0.0, description="End timestamp in source video seconds.")
    transcript_text: str = Field(default="", description="Spoken words during the hook clip.")
    bold_caption: str = Field(
        default="",
        description="Short punchy 3-6 word uppercase hook headline displayed at the start of the reel.",
    )
    audio_energy_score: float = Field(default=0.0, ge=0.0, le=1.0)
    transcript_score: float = Field(default=0.0, ge=0.0, le=1.0)
    combined_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_cold_open: bool = Field(
        default=False,
        description="True when the hook clip is prepended from later in the story as a cold-open teaser.",
    )
    reason: str = Field(default="", description="Why this 3-5s clip is the strongest hook.")

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class StoryAngle(BaseModel):
    """A single standalone vertical reel story angle selected by the LLM."""

    title: str = Field(description="Catchy, concise title for the short reel (3-10 words).")
    hook: str = Field(description="One-sentence opening hook or viral angle.")
    summary: str = Field(description="Brief 1-2 sentence summary of the story arc.")
    segments: List[StorySegment] = Field(
        min_length=1,
        description=(
            "Ordered list of 1 or more clip segments from the source video that form "
            "a coherent, self-contained narrative totaling at most 90 seconds."
        ),
    )
    hook_clip: Optional[HookSelection] = Field(
        default=None,
        description="Detected strongest 3-5 second hook clip placed at the start of the reel.",
    )

    @property
    def total_duration(self) -> float:
        return sum(seg.duration for seg in self.segments)


class StoryPlan(BaseModel):
    """Collection of 5 to 10 distinct story angles identified in the transcript."""

    stories: List[StoryAngle] = Field(
        min_length=1,
        description="List of 5 to 10 distinct, non-overlapping or thematically distinct story angles.",
    )


class CaptionEvent(BaseModel):
    """A caption cue mapped to the output reel timeline."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: List[WordTimestamp] = Field(default_factory=list)
