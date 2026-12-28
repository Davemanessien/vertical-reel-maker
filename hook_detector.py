"""Hook detection combining transcript analysis and audio energy to find the strongest 3-5s clip."""

from __future__ import annotations

import json
import os
import re
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from pydantic import BaseModel, Field

from reel_maker.ai_brain import FreeAIBrain
from reel_maker.cost_guard import assert_zero_cost_config
from reel_maker.ffmpeg_utils import extract_audio_wav, probe_media
from reel_maker.models import HookSelection, StoryAngle, StorySegment, Transcript, WordTimestamp

# Rhetorical, surprise, bold-claim, and emotional trigger terms for transcript hook scoring.
_BOLD_CLAIM_PATTERNS = (
    r"\b(never|always|every|most|nobody|everyone|secret|truth|mistake|myth|lie|stop|quit)\b",
    r"\b(double|doubles|triple|triples|half|percent|million|billion|hundred|zero|single|only)\b",
    r"\b(best|worst|biggest|fastest|easiest|hardest|most\s+important|game\s+changer)\b",
)
_SURPRISE_PATTERNS = (
    r"\b(but|instead|actually|however|surprising|shocking|unexpected|weird|wrong|forgive)\b",
    r"\b(until|unless|turns\s+out|here'?s\s+why|the\s+reason|what\s+if|imagine)\b",
)
_EMOTIONAL_URGENCY_PATTERNS = (
    r"\b(immediately|instantly|fast|waste|drains|burning\s+out|burnout|leave|quit|hate|love|fear)\b",
    r"\b(attention|curiosity|payoff|confuses|effortless|engaged|memorable|powerful|critical)\b",
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "but", "by", "for", "from",
    "has", "he", "if", "in", "is", "it", "its", "of", "on", "or", "so", "than", "that",
    "the", "then", "these", "they", "their", "this", "those", "to", "was", "were",
    "when", "which", "while", "who", "will", "with", "you", "your",
}


@dataclass(frozen=True)
class AudioEnergyProfile:
    """Short-window RMS audio energy profile normalized to [0.0, 1.0]."""

    frame_seconds: float
    rms_values: np.ndarray
    p95_rms: float

    @property
    def duration(self) -> float:
        return len(self.rms_values) * self.frame_seconds

    def score_window(self, start: float, end: float) -> float:
        """Return a [0.0, 1.0] vocal energy score combining sustained loudness and dynamic peaks."""
        if len(self.rms_values) == 0 or end <= start or self.p95_rms <= 1e-7:
            return 0.0
        i0 = max(0, int(start / self.frame_seconds))
        i1 = min(len(self.rms_values), max(i0 + 1, int(np.ceil(end / self.frame_seconds))))
        window = self.rms_values[i0:i1]
        if len(window) == 0:
            return 0.0

        mean_norm = float(np.mean(window) / self.p95_rms)
        peak_norm = float(np.percentile(window, 90) / self.p95_rms)
        # Dynamic contrast (energy bursts / vocal emphasis) adds punch.
        std_norm = float(np.std(window) / self.p95_rms)
        raw = 0.50 * min(1.2, mean_norm) + 0.35 * min(1.2, peak_norm) + 0.15 * min(1.0, std_norm * 2.0)
        return round(max(0.0, min(1.0, raw / 1.15)), 4)


def compute_audio_energy_profile(
    video_path: Path,
    frame_seconds: float = 0.1,
    chunk_seconds: float = 300.0,
) -> AudioEnergyProfile:
    """Extract 16kHz mono PCM audio in memory-safe chunks and compute normalized RMS energy frames."""
    video_path = Path(video_path)
    info = probe_media(video_path)
    total_dur = max(0.0, float(info.duration))

    if total_dur <= chunk_seconds + 5.0:
        with tempfile.TemporaryDirectory(prefix="reel_maker_energy_") as tmpdir:
            wav_path = extract_audio_wav(video_path, Path(tmpdir) / "energy_16k.wav")
            return compute_audio_energy_from_wav(wav_path, frame_seconds=frame_seconds)

    # Stream 5-minute chunks for 1-hour+ videos so RAM stays tiny (~15 MB peak).
    rms_chunks: List[np.ndarray] = []
    cursor = 0.0
    with tempfile.TemporaryDirectory(prefix="reel_maker_energy_") as tmpdir:
        tmp = Path(tmpdir)
        idx = 0
        while cursor < total_dur - 0.5:
            idx += 1
            dur = min(chunk_seconds, total_dur - cursor)
            wav_path = tmp / f"energy_{idx:03d}.wav"
            extract_audio_wav(
                video_path,
                wav_path,
                start_seconds=cursor if cursor > 0.0 else None,
                duration_seconds=dur,
            )
            chunk_prof = compute_audio_energy_from_wav(wav_path, frame_seconds=frame_seconds)
            if len(chunk_prof.rms_values) > 0:
                rms_chunks.append(chunk_prof.rms_values)
            if wav_path.exists():
                wav_path.unlink()
            cursor += chunk_seconds

    if not rms_chunks:
        return AudioEnergyProfile(
            frame_seconds=frame_seconds,
            rms_values=np.zeros(0, dtype=np.float32),
            p95_rms=0.0,
        )
    all_rms = np.concatenate(rms_chunks, axis=0)
    non_silent = all_rms[all_rms > 1e-4]
    p95 = float(np.percentile(non_silent, 95)) if len(non_silent) > 0 else float(np.max(all_rms))
    return AudioEnergyProfile(frame_seconds=frame_seconds, rms_values=all_rms, p95_rms=p95)


def compute_audio_energy_from_wav(
    wav_path: Path,
    frame_seconds: float = 0.1,
) -> AudioEnergyProfile:
    """Compute a normalized RMS energy profile directly from a mono 16-bit WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    if not raw:
        return AudioEnergyProfile(
            frame_seconds=frame_seconds,
            rms_values=np.zeros(0, dtype=np.float32),
            p95_rms=0.0,
        )

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)

    hop = max(1, int(round(sample_rate * frame_seconds)))
    n_frames = max(1, len(pcm) // hop)
    trimmed = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12).astype(np.float32)

    non_silent = rms[rms > 1e-4]
    p95 = float(np.percentile(non_silent, 95)) if len(non_silent) > 0 else float(np.max(rms))
    return AudioEnergyProfile(frame_seconds=frame_seconds, rms_values=rms, p95_rms=p95)


def score_transcript_hookiness(text: str) -> tuple[float, str]:
    """Score how strong a 3-5s snippet is as a bold claim, surprise, or emotional hook."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return 0.0, "Empty transcript snippet."

    lower = cleaned.lower()
    reasons: List[str] = []
    score = 0.18  # Baseline for coherent speech

    bold_hits = sum(len(re.findall(p, lower)) for p in _BOLD_CLAIM_PATTERNS)
    if bold_hits:
        score += min(0.32, 0.14 * bold_hits)
        reasons.append("bold claim")

    surprise_hits = sum(len(re.findall(p, lower)) for p in _SURPRISE_PATTERNS)
    if surprise_hits:
        score += min(0.28, 0.14 * surprise_hits)
        reasons.append("contrast/surprise")

    emotion_hits = sum(len(re.findall(p, lower)) for p in _EMOTIONAL_URGENCY_PATTERNS)
    if emotion_hits:
        score += min(0.28, 0.12 * emotion_hits)
        reasons.append("emotional/urgency punch")

    if "?" in cleaned or "!" in cleaned:
        score += 0.10
        reasons.append("punchy phrasing")

    if re.search(r"\b\d+\b", cleaned):
        score += 0.08
        reasons.append("concrete number")

    word_count = len(cleaned.split())
    # Ideal 3-5s spoken hook has ~6-18 words (high information density, not dead air).
    if 6 <= word_count <= 18:
        score += 0.10
    elif word_count < 4:
        score -= 0.12

    reason_text = (
        f"Strong {', '.join(reasons)}."
        if reasons
        else "Clear spoken delivery with high vocal energy."
    )
    return round(max(0.0, min(1.0, score)), 4), reason_text


def build_bold_hook_caption(text: str, max_words: int = 5) -> str:
    """Distill a 3-5s hook transcript into a punchy 3-5 word uppercase banner caption."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return "WAIT FOR THIS"

    clauses = [c.strip() for c in re.split(r"[.!?]+", cleaned) if c.strip()]
    best_clause = max(clauses, key=lambda c: score_transcript_hookiness(c)[0]) if clauses else cleaned
    raw_words = [w.strip(",;:\"'()[]") for w in best_clause.split() if w.strip(",;:\"'()[]")]
    if not raw_words:
        return "WATCH THIS FIRST"

    if len(raw_words) <= max_words:
        return " ".join(raw_words).upper()

    selected = raw_words[:max_words]
    while len(selected) > 3 and selected[-1].lower() in _STOPWORDS:
        selected.pop()
    return " ".join(selected).upper()


@dataclass
class _HookCandidate:
    start: float
    end: float
    text: str
    audio_score: float
    transcript_score: float
    combined_score: float
    reason: str


def _collect_story_words(transcript: Transcript, segments: List[StorySegment]) -> List[WordTimestamp]:
    """Gather all words (or proportional word estimates) that fall inside a story's segments."""
    words: List[WordTimestamp] = []
    for seg in transcript.segments:
        if seg.words:
            seg_words = [
                WordTimestamp(word=w.word.strip(), start=w.start, end=max(w.start, w.end))
                for w in seg.words
                if w.word.strip()
            ]
        elif seg.text.strip():
            tokens = seg.text.strip().split()
            span = max(0.05, seg.end - seg.start)
            step = span / max(1, len(tokens))
            seg_words = [
                WordTimestamp(
                    word=tok,
                    start=seg.start + i * step,
                    end=seg.start + (i + 1) * step,
                )
                for i, tok in enumerate(tokens)
            ]
        else:
            seg_words = []

        for w in seg_words:
            mid = 0.5 * (w.start + w.end)
            if any(clip.start - 0.05 <= mid <= clip.end + 0.05 for clip in segments):
                words.append(w)

    words.sort(key=lambda w: (w.start, w.end))
    return words


def _extract_candidates(
    transcript: Transcript,
    story: StoryAngle,
    energy_profile: Optional[AudioEnergyProfile],
    min_hook_sec: float = 3.0,
    max_hook_sec: float = 5.0,
) -> List[_HookCandidate]:
    """Generate clean 3.0-5.0s word-bounded candidate clips inside `story.segments`."""
    candidates: List[_HookCandidate] = []
    story_words = _collect_story_words(transcript, story.segments)

    for clip in story.segments:
        clip_words = [
            w for w in story_words if clip.start - 0.05 <= 0.5 * (w.start + w.end) <= clip.end + 0.05
        ]
        if clip_words:
            start_indices: List[int] = [0]
            for i in range(1, len(clip_words)):
                prev_word = clip_words[i - 1].word
                if prev_word[-1:] in {".", "!", "?", ";", ":"} or i % 2 == 0:
                    start_indices.append(i)

            for i in start_indices:
                w_start = max(clip.start, clip_words[i].start)
                best_j: Optional[int] = None
                for j in range(i, len(clip_words)):
                    w_end = min(clip.end, clip_words[j].end)
                    dur = w_end - w_start
                    if min_hook_sec <= dur <= max_hook_sec:
                        best_j = j
                        if clip_words[j].word[-1:] in {".", "!", "?"}:
                            break
                    elif dur > max_hook_sec:
                        break

                if best_j is not None:
                    c_start = round(w_start, 3)
                    c_end = round(min(clip.end, max(c_start + min_hook_sec, clip_words[best_j].end + 0.08)), 3)
                    if c_end - c_start > max_hook_sec:
                        c_end = round(c_start + max_hook_sec, 3)
                    text = " ".join(w.word for w in clip_words[i : best_j + 1]).strip()
                    t_score, reason = score_transcript_hookiness(text)
                    a_score = energy_profile.score_window(c_start, c_end) if energy_profile else 0.5
                    combined = round(0.55 * t_score + 0.45 * a_score, 4)
                    candidates.append(
                        _HookCandidate(
                            start=c_start,
                            end=c_end,
                            text=text,
                            audio_score=a_score,
                            transcript_score=t_score,
                            combined_score=combined,
                            reason=reason,
                        )
                    )

        if not any(clip.start <= c.start <= clip.end for c in candidates) and clip.duration >= min_hook_sec:
            cursor = clip.start
            target_len = min(max_hook_sec, max(min_hook_sec, min(4.0, clip.duration)))
            while cursor + min_hook_sec <= clip.end + 0.01:
                c_end = min(clip.end, cursor + target_len)
                seg_text = " ".join(
                    w.word for w in clip_words if cursor <= 0.5 * (w.start + w.end) <= c_end
                ).strip()
                t_score, reason = score_transcript_hookiness(seg_text)
                a_score = energy_profile.score_window(cursor, c_end) if energy_profile else 0.5
                combined = round(0.55 * t_score + 0.45 * a_score, 4)
                candidates.append(
                    _HookCandidate(
                        start=round(cursor, 3),
                        end=round(c_end, 3),
                        text=seg_text,
                        audio_score=a_score,
                        transcript_score=t_score,
                        combined_score=combined,
                        reason=reason,
                    )
                )
                cursor += 2.0

    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    deduped: List[_HookCandidate] = []
    for cand in candidates:
        overlaps = False
        for kept in deduped:
            inter = max(0.0, min(cand.end, kept.end) - max(cand.start, kept.start))
            if inter > 0.65 * min(cand.end - cand.start, kept.end - kept.start):
                overlaps = True
                break
        if not overlaps:
            deduped.append(cand)
        if len(deduped) >= 8:
            break

    return deduped


class _LLMHookChoice(BaseModel):
    candidate_index: int = Field(ge=0, description="0-based index of the strongest 3-5s hook candidate.")
    bold_caption: str = Field(
        description="Punchy 3-5 word uppercase hook banner caption to flash over the opening hook."
    )
    reason: str = Field(
        description="Brief 1-sentence reason why this clip is the strongest bold claim, surprise, or emotional moment."
    )


def _rank_candidates_with_llm(
    story: StoryAngle,
    candidates: List[_HookCandidate],
    provider: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Optional[_LLMHookChoice]:
    """Use the swappable Free AI Brain (local Ollama or free-tier Gemini) to rank hook candidates."""
    lines = []
    for idx, c in enumerate(candidates):
        lines.append(
            f"[{idx}] {c.start:.2f}s - {c.end:.2f}s ({c.end - c.start:.1f}s) | "
            f"audio_energy={int(c.audio_score * 100)}/100 | "
            f"text=\"{c.text}\""
        )
    system_prompt = (
        "You are a viral short-form video editor picking the single strongest 3 to 5 second opening hook "
        "for a vertical reel. Choose the candidate with the strongest bold claim, surprise, or emotional punch "
        "backed by high vocal energy. Also write an ultra-punchy 3-5 word UPPERCASE opening hook banner."
    )
    user_prompt = (
        f"Story title: {story.title}\n"
        f"Story summary: {story.summary}\n\n"
        "Candidate 3-5 second clips (with measured vocal audio energy):\n"
        + "\n".join(lines)
        + "\n\nSelect the single strongest candidate_index and return JSON."
    )

    try:
        brain = FreeAIBrain(provider=provider, model=model, ollama_host=base_url)
        active_prov, _ = brain.resolve_provider()
        if active_prov not in {"ollama", "gemini"}:
            return None
        choice = brain.generate_structured_json(
            system_instruction=system_prompt,
            user_prompt=user_prompt,
            schema_model=_LLMHookChoice,
            operation="hook_ranking",
        )
        if 0 <= choice.candidate_index < len(candidates):
            return choice
    except Exception:
        return None
    return None


def detect_story_hook(
    transcript: Transcript,
    story: StoryAngle,
    energy_profile: Optional[AudioEnergyProfile] = None,
    llm_provider: str = "local",
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    min_hook_sec: float = 3.0,
    max_hook_sec: float = 5.0,
) -> Optional[HookSelection]:
    """Find the strongest 3-5 second hook moment inside a story using transcript + audio energy."""
    assert_zero_cost_config(llm_provider=llm_provider, llm_base_url=llm_base_url)
    if not story.segments or story.total_duration < min_hook_sec:
        return None

    candidates = _extract_candidates(
        transcript=transcript,
        story=story,
        energy_profile=energy_profile,
        min_hook_sec=min_hook_sec,
        max_hook_sec=max_hook_sec,
    )
    if not candidates:
        return None

    chosen = candidates[0]
    bold_caption = build_bold_hook_caption(chosen.text)
    reason = chosen.reason

    if llm_provider != "local" and len(candidates) > 1:
        llm_choice = _rank_candidates_with_llm(
            story=story,
            candidates=candidates,
            provider=llm_provider,
            model=llm_model,
            base_url=llm_base_url,
        )
        if llm_choice is not None:
            chosen = candidates[llm_choice.candidate_index]
            bold_caption = llm_choice.bold_caption.strip().upper() or bold_caption
            reason = llm_choice.reason.strip() or reason

    first_seg_start = story.segments[0].start
    is_cold_open = chosen.start > first_seg_start + 0.65

    return HookSelection(
        start=chosen.start,
        end=chosen.end,
        transcript_text=chosen.text,
        bold_caption=bold_caption,
        audio_energy_score=chosen.audio_score,
        transcript_score=chosen.transcript_score,
        combined_score=chosen.combined_score,
        is_cold_open=is_cold_open,
        reason=reason,
    )


def apply_hook_to_story(
    story: StoryAngle,
    hook: Optional[HookSelection],
    max_duration: float = 90.0,
) -> StoryAngle:
    """Place the detected 3-5s hook at the start of the reel while keeping total duration <= max_duration."""
    if hook is None:
        return story

    new_segments: List[StorySegment] = []
    if hook.is_cold_open:
        hook_seg = StorySegment(
            start=hook.start,
            end=hook.end,
            reason=f"Opening viral hook teaser: {hook.reason}",
        )
        new_segments.append(hook_seg)
        remaining = max(0.0, max_duration - hook_seg.duration)
    else:
        remaining = max_duration

    for seg in story.segments:
        if remaining <= 0.4:
            break
        if seg.duration <= remaining:
            new_segments.append(seg)
            remaining -= seg.duration
        else:
            new_segments.append(
                StorySegment(
                    start=seg.start,
                    end=round(seg.start + remaining, 3),
                    reason=seg.reason,
                )
            )
            remaining = 0.0
            break

    return StoryAngle(
        title=story.title,
        hook=story.hook,
        summary=story.summary,
        segments=new_segments,
        hook_clip=hook,
    )
