"""LLM-powered story angle discovery, segment selection, and <=90s duration enforcement."""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional

from reel_maker.ai_brain import FreeAIBrain
from reel_maker.cost_guard import assert_zero_cost_config
from reel_maker.models import StoryAngle, StoryPlan, StorySegment, Transcript

SYSTEM_PROMPT = """You are an expert short-form video producer and story editor for Instagram Reels, YouTube Shorts, and TikTok.
You are given a timestamped transcript of a longer video.
Your job is to find between {min_stories} and {max_stories} distinct, compelling story angles that each stand alone as a high-retention vertical reel.

Rules:
1. Return between {min_stories} and {max_stories} distinct story angles (unless the video is too short to support that many without repeating the exact same footage).
2. Each story angle MUST have a distinct theme, lesson, anecdote, or hook — do not return duplicates.
3. For each story angle, select 1 or more timestamped segments `[start, end]` from the transcript in narrative order.
4. Keep every story's total combined duration strictly under {max_duration:.0f} seconds (aim for 20-75 seconds for long videos, or shorter if the source video itself is short).
5. Use exact timestamps grounded in the transcript. Start cleanly at sentence beginnings and end cleanly at sentence endings so speech is never cut mid-word.
6. Return ONLY valid JSON matching the requested schema.
"""


def build_user_prompt(
    transcript: Transcript,
    min_stories: int = 5,
    max_stories: int = 10,
    max_duration: float = 90.0,
    custom_instructions: Optional[str] = None,
) -> str:
    """Format the transcript and task instructions for the LLM."""
    extra = ""
    if custom_instructions and custom_instructions.strip():
        extra = f"Additional creative direction from the editor: {custom_instructions.strip()}\n"
    return (
        f"Source video duration: {transcript.duration:.2f} seconds.\n"
        f"Target story angles: {min_stories} to {max_stories}.\n"
        f"Maximum reel duration per story: {max_duration:.0f} seconds.\n"
        f"{extra}\n"
        "Timestamped transcript:\n"
        f"{transcript.to_timestamped_text()}\n\n"
        "Identify the best distinct story angles and return the JSON object with a `stories` array."
    )


def _extract_json_block(raw: str) -> str:
    """Strip optional markdown code fences around a JSON response."""
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


def _find_stories_gemini(
    transcript: Transcript,
    model: str,
    min_stories: int,
    max_stories: int,
    max_duration: float,
    custom_instructions: Optional[str] = None,
) -> StoryPlan:
    """Call Gemini using the official google-genai Interactions API with structured output."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The `google-genai` package is required for Gemini. Install it with `pip install -U google-genai`."
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Set it in your environment or .env file."
        )

    client = genai.Client(api_key=api_key)
    system_instruction = SYSTEM_PROMPT.format(
        min_stories=min_stories,
        max_stories=max_stories,
        max_duration=max_duration,
    )
    user_prompt = build_user_prompt(
        transcript,
        min_stories=min_stories,
        max_stories=max_stories,
        max_duration=max_duration,
        custom_instructions=custom_instructions,
    )

    interaction = client.interactions.create(
        model=model,
        system_instruction=system_instruction,
        input=user_prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": StoryPlan.model_json_schema(),
        },
    )
    output_text = interaction.output_text
    if not output_text:
        raise RuntimeError("Gemini returned an empty response while finding story angles.")
    return StoryPlan.model_validate_json(_extract_json_block(output_text))


def _make_concise_title(text: str, index: int) -> str:
    """Generate a clean short title from transcript text for local heuristic mode."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    first_sentence = re.split(r"[.!?]", cleaned, maxsplit=1)[0].strip()
    words = [w.strip(",;:\"'()[]") for w in first_sentence.split() if w.strip(",;:\"'()[]")]
    if not words:
        return f"Story Angle {index}"
    title = " ".join(words[:7])
    return title[0].upper() + title[1:]


def _find_stories_local(
    transcript: Transcript,
    min_stories: int,
    max_stories: int,
    max_duration: float,
) -> StoryPlan:
    """Offline heuristic story splitter for local testing without an LLM API key.

    Groups contiguous transcript segments into `min_stories..max_stories` distinct
    story arcs by splitting on the largest inter-segment pauses (topic shifts)
    and balancing duration.
    """
    non_empty = [s for s in transcript.segments if s.text.strip() and s.end > s.start]
    if not non_empty:
        raise RuntimeError("Transcript has no speech segments to build story angles from.")

    # Decide target story count between min_stories and max_stories, bounded by segment count.
    n_segs = len(non_empty)
    if n_segs <= min_stories:
        target_count = n_segs
    else:
        # Estimate natural story count (~1 story per 45-75s for long videos, at least min_stories).
        est = max(min_stories, min(max_stories, int(round(transcript.duration / 60.0)) or min_stories))
        target_count = min(max_stories, max(min_stories, est), n_segs)

    # Pick (target_count - 1) split boundaries favoring the largest pauses while keeping balanced chunks.
    boundaries: List[int] = [0]
    if target_count > 1:
        # Score each candidate split index i (between seg i-1 and seg i).
        ideal_step = n_segs / target_count
        chosen: List[int] = []
        for k in range(1, target_count):
            ideal_idx = int(round(k * ideal_step))
            low = max((chosen[-1] + 1) if chosen else 1, ideal_idx - max(1, int(ideal_step * 0.4)))
            high = min(n_segs - (target_count - k), ideal_idx + max(1, int(ideal_step * 0.4)))
            if low > high:
                best_idx = min(max(1, ideal_idx), n_segs - 1)
            else:
                best_idx = max(
                    range(low, high + 1),
                    key=lambda idx: (
                        non_empty[idx].start - non_empty[idx - 1].end,
                        -abs(idx - ideal_idx),
                    ),
                )
            chosen.append(best_idx)
        boundaries.extend(sorted(set(chosen)))
    boundaries.append(n_segs)

    stories: List[StoryAngle] = []
    for story_idx in range(len(boundaries) - 1):
        group = non_empty[boundaries[story_idx] : boundaries[story_idx + 1]]
        if not group:
            continue
        start = group[0].start
        end = min(group[-1].end, start + max_duration)
        full_text = " ".join(seg.text.strip() for seg in group)
        title = _make_concise_title(full_text, story_idx + 1)
        hook = re.split(r"(?<=[.!?])\s+", full_text.strip(), maxsplit=1)[0]
        summary = full_text[:220].rstrip() + ("..." if len(full_text) > 220 else "")
        stories.append(
            StoryAngle(
                title=title,
                hook=hook,
                summary=summary,
                segments=[
                    StorySegment(
                        start=start,
                        end=end,
                        reason="Contiguous story arc extracted by pause-aware segmentation.",
                    )
                ],
            )
        )

    return StoryPlan(stories=stories)


def _snap_end_to_word_boundary(
    transcript: Transcript,
    clip_start: float,
    target_end: float,
) -> float:
    """If a clip must be trimmed to hit max_duration, snap to the last word finishing <= target_end."""
    best_end: Optional[float] = None
    for seg in transcript.segments:
        if seg.words:
            for w in seg.words:
                if clip_start + 0.5 <= w.end <= target_end:
                    if best_end is None or w.end > best_end:
                        best_end = w.end
        elif clip_start + 0.5 <= seg.end <= target_end:
            if best_end is None or seg.end > best_end:
                best_end = seg.end
    return best_end if best_end is not None else target_end


def sanitize_story_plan(
    plan: StoryPlan,
    transcript: Transcript,
    max_duration: float = 90.0,
    max_stories: int = 10,
) -> StoryPlan:
    """Clamp timestamps to video bounds, merge overlaps, and strictly enforce max_duration."""
    video_duration = max(0.0, transcript.duration)
    sanitized: List[StoryAngle] = []

    for story in plan.stories[:max_stories]:
        # 1. Clamp to [0, video_duration] and filter invalid clips.
        valid_clips: List[StorySegment] = []
        for seg in story.segments:
            s = max(0.0, min(video_duration, float(seg.start)))
            e = max(0.0, min(video_duration, float(seg.end)))
            if e - s >= 0.4:
                valid_clips.append(StorySegment(start=s, end=e, reason=seg.reason))

        if not valid_clips:
            continue

        # 2. Merge overlapping or near-adjacent segments (< 0.25s apart) when monotonic.
        merged: List[StorySegment] = [valid_clips[0]]
        for clip in valid_clips[1:]:
            prev = merged[-1]
            if clip.start >= prev.start and clip.start <= prev.end + 0.25:
                merged[-1] = StorySegment(
                    start=prev.start,
                    end=max(prev.end, clip.end),
                    reason=prev.reason or clip.reason,
                )
            else:
                merged.append(clip)

        # 3. Trim combined duration strictly to <= max_duration.
        trimmed: List[StorySegment] = []
        remaining = max_duration
        for clip in merged:
            if remaining <= 0.4:
                break
            if clip.duration <= remaining:
                trimmed.append(clip)
                remaining -= clip.duration
            else:
                raw_cutoff = clip.start + remaining
                snapped_end = _snap_end_to_word_boundary(transcript, clip.start, raw_cutoff)
                final_end = min(raw_cutoff, max(clip.start + 0.5, snapped_end))
                trimmed.append(
                    StorySegment(
                        start=clip.start,
                        end=round(final_end, 3),
                        reason=clip.reason,
                    )
                )
                remaining = 0.0
                break

        if trimmed:
            sanitized.append(
                StoryAngle(
                    title=story.title.strip() or f"Story {len(sanitized) + 1}",
                    hook=story.hook.strip(),
                    summary=story.summary.strip(),
                    segments=trimmed,
                )
            )

    if not sanitized:
        raise RuntimeError("No valid story segments remained after timestamp validation.")

    return StoryPlan(stories=sanitized)


def slugify(text: str, max_len: int = 48) -> str:
    """Convert a story title into a safe lowercase folder slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    if not slug:
        return "story"
    return slug[:max_len].rstrip("_") or "story"


def resolve_provider(provider: str, base_url: Optional[str] = None) -> str:
    """Resolve 'auto' strictly to a free LLM provider (local Ollama -> free-tier Gemini -> offline local)."""
    assert_zero_cost_config(llm_provider=provider, llm_base_url=base_url)
    brain = FreeAIBrain(provider=provider, ollama_host=base_url)
    active, _ = brain.resolve_provider()
    return active


def find_story_angles(
    transcript: Transcript,
    provider: str = "auto",
    model: Optional[str] = None,
    min_stories: int = 5,
    max_stories: int = 10,
    max_duration: float = 90.0,
    base_url: Optional[str] = None,
    custom_instructions: Optional[str] = None,
) -> StoryPlan:
    """Discover distinct story angles using only free AI providers and trim each to <= max_duration."""
    assert_zero_cost_config(llm_provider=provider, llm_base_url=base_url)
    brain = FreeAIBrain(provider=provider, model=model, ollama_host=base_url)
    resolved, active_model = brain.resolve_provider()

    if resolved in {"ollama", "gemini"}:
        system_instruction = SYSTEM_PROMPT.format(
            min_stories=min_stories,
            max_stories=max_stories,
            max_duration=max_duration,
        )
        user_prompt = build_user_prompt(
            transcript=transcript,
            min_stories=min_stories,
            max_stories=max_stories,
            max_duration=max_duration,
            custom_instructions=custom_instructions,
        )
        print(f"      Using Free AI Brain: {resolved} ({active_model})")
        raw_plan = brain.generate_structured_json(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            schema_model=StoryPlan,
            operation="story_angle_discovery",
        )
    else:
        raw_plan = _find_stories_local(
            transcript=transcript,
            min_stories=min_stories,
            max_stories=max_stories,
            max_duration=max_duration,
        )

    return sanitize_story_plan(
        plan=raw_plan,
        transcript=transcript,
        max_duration=max_duration,
        max_stories=max_stories,
    )
