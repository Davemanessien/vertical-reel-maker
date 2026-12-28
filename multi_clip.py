"""Multi-clip Event Reel Maker: analyze multiple video clips, pick the best shots from each, and form a cohesive reel.

Designed for creators who film several short scenes of an event (e.g., on a phone) and want the agent
to automatically score visual quality (sharpness, dynamic motion, exposure) + audio excitement, extract
the strongest shot(s) from every clip, open with the best hook, normalize mixed orientations/FPS/audio,
and hand the assembled timeline into the full zero-cost HyperFrames + FFmpeg + Whisper pipeline.
"""

from __future__ import annotations

import gc
import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

from reel_maker.captions import build_caption_events, extract_remapped_words, write_ass, write_srt
from reel_maker.ffmpeg_utils import MediaInfo, get_ffmpeg_path, probe_media
from reel_maker.hook_detector import AudioEnergyProfile, compute_audio_energy_profile
from reel_maker.hyperframes_renderer import render_reel_with_hyperframes
from reel_maker.models import CaptionEvent, StoryAngle, StorySegment, Transcript
from reel_maker.renderer import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_BUFSIZE,
    DEFAULT_MAXRATE,
    DEFAULT_VIDEO_BITRATE,
)
from reel_maker.story_finder import slugify
from reel_maker.style_profile import StyleProfile
from reel_maker.transcribe import transcribe_video

ProgressCallback = Callable[[float, str], None]


@dataclass
class ClipShotCandidate:
    """One scored candidate window inside a source video clip."""

    clip_index: int
    clip_path: Path
    clip_name: str
    start: float
    end: float
    visual_score: float
    audio_score: float
    total_score: float
    sharpness: float
    motion: float
    brightness: float
    reason: str
    media_info: MediaInfo

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class EventReelPlan:
    """Ordered best-shot plan assembled from multiple source event clips."""

    index: int
    title: str
    hook_caption: str
    summary: str
    shots: List[ClipShotCandidate] = field(default_factory=list)
    hook_duration: float = 0.0

    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.shots)


def _sample_lowres_rgb(
    video_path: Path,
    media: MediaInfo,
    sample_fps: float = 2.0,
    max_seconds: float = 120.0,
) -> tuple[np.ndarray, float]:
    """Sample compact RGB frames via FFmpeg pipe for fast, low-memory shot scoring."""
    ffmpeg = get_ffmpeg_path()
    # Keep tiny dimensions (~120x68 or 68x120) so RAM stays < 4 MB even on long clips.
    if media.width >= media.height:
        w, h = 120, 68
    else:
        w, h = 68, 120

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-t",
        f"{min(max_seconds, max(0.5, media.duration)):.2f}",
        "-vf",
        f"fps={sample_fps},scale={w}:{h}:flags=fast_bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    frame_size = w * h * 3
    if res.returncode != 0 or len(res.stdout) < frame_size:
        return np.zeros((0, h, w, 3), dtype=np.uint8), sample_fps

    n_frames = len(res.stdout) // frame_size
    arr = np.frombuffer(res.stdout[: n_frames * frame_size], dtype=np.uint8)
    return arr.reshape((n_frames, h, w, 3)), sample_fps


def score_clip_shots(
    clip_path: Path,
    clip_index: int,
    target_shot_seconds: float = 4.5,
    max_candidates: int = 3,
    enable_audio_scoring: bool = True,
) -> List[ClipShotCandidate]:
    """Analyze a single clip and return the top non-overlapping best-shot windows."""
    clip_path = Path(clip_path).resolve()
    media = probe_media(clip_path)
    duration = max(0.5, float(media.duration))
    clip_name = clip_path.name

    # If clip is already short, return the whole clean clip (trimming tiny shaky edges if > 3s).
    effective_win = min(max(1.5, float(target_shot_seconds)), duration)
    if duration <= effective_win + 0.6:
        trim_edge = 0.25 if duration > 3.2 else 0.0
        s0 = trim_edge
        e0 = max(s0 + 1.0, duration - trim_edge)
        frames, _ = _sample_lowres_rgb(clip_path, media, sample_fps=2.0, max_seconds=duration)
        vis_score, sharp, mot, bright = _score_frame_slice(frames)
        aud_score = 0.5
        if enable_audio_scoring and media.has_audio:
            try:
                ep = compute_audio_energy_profile(clip_path)
                aud_score = ep.score_window(s0, e0)
            except Exception:
                aud_score = 0.5
        total = round(0.68 * vis_score + 0.32 * aud_score, 4)
        return [
            ClipShotCandidate(
                clip_index=clip_index,
                clip_path=clip_path,
                clip_name=clip_name,
                start=round(s0, 3),
                end=round(e0, 3),
                visual_score=round(vis_score, 4),
                audio_score=round(aud_score, 4),
                total_score=total,
                sharpness=round(sharp, 4),
                motion=round(mot, 4),
                brightness=round(bright, 4),
                reason=_describe_shot_quality(sharp, mot, aud_score),
                media_info=media,
            )
        ]

    sample_fps = 2.0
    frames, sample_fps = _sample_lowres_rgb(clip_path, media, sample_fps=sample_fps, max_seconds=120.0)
    energy_profile: Optional[AudioEnergyProfile] = None
    if enable_audio_scoring and media.has_audio:
        try:
            energy_profile = compute_audio_energy_profile(clip_path)
        except Exception:
            energy_profile = None

    if len(frames) < 2:
        # Fallback if frame sampling returned empty
        start = min(0.4, max(0.0, duration - effective_win))
        end = min(duration, start + effective_win)
        return [
            ClipShotCandidate(
                clip_index=clip_index,
                clip_path=clip_path,
                clip_name=clip_name,
                start=round(start, 3),
                end=round(end, 3),
                visual_score=0.5,
                audio_score=0.5,
                total_score=0.5,
                sharpness=0.5,
                motion=0.5,
                brightness=0.5,
                reason="Clean representative segment",
                media_info=media,
            )
        ]

    # Precompute per-frame visual quality scores.
    f_float = frames.astype(np.float32) / 255.0
    gray = 0.299 * f_float[:, :, :, 0] + 0.587 * f_float[:, :, :, 1] + 0.114 * f_float[:, :, :, 2]

    # Sharpness per frame (mean spatial gradient magnitude)
    gx = np.abs(np.diff(gray, axis=2))
    gy = np.abs(np.diff(gray, axis=1))
    sharp_raw = np.mean(gx[:, :-1, :], axis=(1, 2)) + np.mean(gy[:, :, :-1], axis=(1, 2))
    sharp_p90 = float(np.percentile(sharp_raw, 90)) + 1e-6
    sharp_norm = np.clip(sharp_raw / max(0.08, sharp_p90), 0.0, 1.0)

    # Exposure / brightness quality (penalize pitch-dark or blown-out frames)
    luma = np.mean(gray, axis=(1, 2))
    # Ideal luma ~ 0.22..0.82 -> score 1.0; dark < 0.08 or white > 0.94 -> near 0
    bright_norm = np.where(
        luma < 0.22,
        np.clip((luma - 0.05) / 0.17, 0.0, 1.0),
        np.where(luma > 0.82, np.clip((0.97 - luma) / 0.15, 0.0, 1.0), 1.0),
    )

    # Color vibrancy (saturation)
    sat_raw = np.mean(np.max(f_float, axis=3) - np.min(f_float, axis=3), axis=(1, 2))
    sat_norm = np.clip(sat_raw / 0.35, 0.0, 1.0)

    # Motion sweet spot: lively movement (0.025..0.13) scores highest; dead still or violent shake penalized
    diffs = np.zeros(len(f_float), dtype=np.float32)
    diffs[1:] = np.mean(np.abs(f_float[1:] - f_float[:-1]), axis=(1, 2, 3))
    motion_norm = np.where(
        diffs < 0.05,
        np.clip(diffs / 0.05, 0.15, 1.0),
        np.where(diffs <= 0.15, 1.0, np.clip(1.0 - (diffs - 0.15) / 0.20, 0.15, 1.0)),
    )

    frame_visual = 0.38 * sharp_norm + 0.32 * motion_norm + 0.20 * bright_norm + 0.10 * sat_norm

    # Slide window skipping first/last 0.4s of shaky phone start/stop when clip is long enough.
    margin_s = 0.4 if duration >= effective_win + 1.2 else 0.0
    max_analyzed = min(duration - margin_s, len(frames) / sample_fps)
    win_frames = max(2, int(round(effective_win * sample_fps)))

    scored: List[ClipShotCandidate] = []
    start_idx = int(round(margin_s * sample_fps))
    max_start_idx = max(start_idx, len(frames) - win_frames)

    for i in range(start_idx, max_start_idx + 1):
        j = min(len(frames), i + win_frames)
        t_start = i / sample_fps
        t_end = min(duration, t_start + effective_win)
        if t_end - t_start < 1.0:
            continue
        vis = float(np.mean(frame_visual[i:j]))
        sh = float(np.mean(sharp_norm[i:j]))
        mo = float(np.mean(motion_norm[i:j]))
        br = float(np.mean(bright_norm[i:j]))
        aud = energy_profile.score_window(t_start, t_end) if energy_profile is not None else 0.5
        # Slight bonus for middle-of-clip stability vs very ends
        total = 0.68 * vis + 0.32 * aud
        scored.append(
            ClipShotCandidate(
                clip_index=clip_index,
                clip_path=clip_path,
                clip_name=clip_name,
                start=round(t_start, 3),
                end=round(t_end, 3),
                visual_score=round(vis, 4),
                audio_score=round(aud, 4),
                total_score=round(total, 4),
                sharpness=round(sh, 4),
                motion=round(mo, 4),
                brightness=round(br, 4),
                reason=_describe_shot_quality(sh, mo, aud),
                media_info=media,
            )
        )

    if not scored:
        s0 = margin_s
        e0 = min(duration, s0 + effective_win)
        return [
            ClipShotCandidate(
                clip_index=clip_index,
                clip_path=clip_path,
                clip_name=clip_name,
                start=round(s0, 3),
                end=round(e0, 3),
                visual_score=0.5,
                audio_score=0.5,
                total_score=0.5,
                sharpness=0.5,
                motion=0.5,
                brightness=0.5,
                reason="Best available shot",
                media_info=media,
            )
        ]

    # Greedy non-overlapping top-K selection.
    scored.sort(key=lambda c: c.total_score, reverse=True)
    picked: List[ClipShotCandidate] = []
    for cand in scored:
        if any(not (cand.end <= p.start + 0.3 or cand.start >= p.end - 0.3) for p in picked):
            continue
        picked.append(cand)
        if len(picked) >= max_candidates:
            break
    return picked


def _score_frame_slice(frames: np.ndarray) -> tuple[float, float, float, float]:
    if len(frames) == 0:
        return 0.5, 0.5, 0.5, 0.5
    f = frames.astype(np.float32) / 255.0
    gray = 0.299 * f[:, :, :, 0] + 0.587 * f[:, :, :, 1] + 0.114 * f[:, :, :, 2]
    gx = np.abs(np.diff(gray, axis=2))
    gy = np.abs(np.diff(gray, axis=1))
    sharp = float(np.clip((np.mean(gx[:, :-1, :]) + np.mean(gy[:, :, :-1])) / 0.12, 0.0, 1.0))
    luma = float(np.mean(gray))
    bright = 1.0 if 0.22 <= luma <= 0.82 else (max(0.0, (luma - 0.05) / 0.17) if luma < 0.22 else max(0.0, (0.97 - luma) / 0.15))
    if len(f) > 1:
        diff = float(np.mean(np.abs(f[1:] - f[:-1])))
        mot = min(1.0, max(0.2, diff / 0.05)) if diff < 0.05 else (1.0 if diff <= 0.15 else max(0.2, 1.0 - (diff - 0.15) / 0.20))
    else:
        mot = 0.5
    sat = float(np.clip(np.mean(np.max(f, axis=3) - np.min(f, axis=3)) / 0.35, 0.0, 1.0))
    vis = 0.38 * sharp + 0.32 * mot + 0.20 * bright + 0.10 * sat
    return vis, sharp, mot, bright


def _describe_shot_quality(sharp: float, motion: float, audio: float) -> str:
    tags = []
    if sharp >= 0.65:
        tags.append("crisp focus")
    if motion >= 0.70:
        tags.append("dynamic action")
    if audio >= 0.62:
        tags.append("high energy audio")
    return ", ".join(tags) if tags else "clean well-exposed shot"


def plan_multi_clip_reels(
    video_paths: Sequence[Path],
    reel_count: int = 1,
    max_duration: float = 60.0,
    enable_hook: bool = True,
    preferred_cut_length: Optional[float] = None,
    custom_instructions: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> List[EventReelPlan]:
    """Score every clip, pick the best shot(s) from each clip, and assemble 1+ highlight reel plans."""
    if not video_paths:
        raise ValueError("At least one video path is required.")

    n_clips = len(video_paths)
    max_duration = max(6.0, float(max_duration))
    reel_count = max(1, min(10, int(reel_count)))

    # Decide ideal per-shot duration so EVERY selected clip (up to 20 clips!) gets represented cleanly!
    if preferred_cut_length and 1.5 <= preferred_cut_length <= 8.0:
        target_shot = float(preferred_cut_length)
    else:
        raw_budget = max_duration / max(1, n_clips + (1 if enable_hook else 0))
        target_shot = max(1.5, min(6.0, raw_budget))

    per_clip_candidates: List[List[ClipShotCandidate]] = []
    for idx, vp in enumerate(video_paths):
        if progress_callback:
            progress_callback(
                0.08 + 0.32 * (idx / max(1, n_clips)),
                f"Finding best shots in clip {idx + 1}/{n_clips}: {vp.name}...",
            )
        cands = score_clip_shots(
            clip_path=vp,
            clip_index=idx,
            target_shot_seconds=target_shot,
            max_candidates=max(2, reel_count),
        )
        per_clip_candidates.append(cands)
        # Free per-clip frame buffers immediately so scoring 20 clips stays flat in RAM on Streamlit Cloud.
        gc.collect()

    plans: List[EventReelPlan] = []
    focus_label = (custom_instructions or "").strip()

    for r_idx in range(reel_count):
        # Pick 1 primary best shot from EVERY clip (using runner-up shot on reel 2+ if clip had >1 distinct shot!)
        primary_shots: List[ClipShotCandidate] = []
        bonus_shots: List[ClipShotCandidate] = []

        for cands in per_clip_candidates:
            if not cands:
                continue
            pick_pos = min(r_idx, len(cands) - 1)
            primary_shots.append(cands[pick_pos])
            for alt_i, alt in enumerate(cands):
                if alt_i != pick_pos:
                    bonus_shots.append(alt)

        if not primary_shots:
            continue

        # Identify the strongest viral opening hook shot across all clips.
        ranked = sorted(primary_shots, key=lambda s: s.total_score, reverse=True)
        hook_source = ranked[min(r_idx, len(ranked) - 1)]

        assembled: List[ClipShotCandidate] = []
        hook_dur = 0.0

        if enable_hook and len(primary_shots) >= 2:
            # Put the strongest 3.0-4.5s moment right at the start as the attention hook!
            hook_len = min(4.2, max(2.5, hook_source.duration))
            hook_shot = ClipShotCandidate(
                clip_index=hook_source.clip_index,
                clip_path=hook_source.clip_path,
                clip_name=hook_source.clip_name,
                start=hook_source.start,
                end=round(hook_source.start + hook_len, 3),
                visual_score=hook_source.visual_score,
                audio_score=hook_source.audio_score,
                total_score=hook_source.total_score,
                sharpness=hook_source.sharpness,
                motion=hook_source.motion,
                brightness=hook_source.brightness,
                reason=f"OPENING HOOK ({hook_source.reason})",
                media_info=hook_source.media_info,
            )
            assembled.append(hook_shot)
            hook_dur = hook_shot.duration

        # Add remaining best shots from every clip in narrative/event order (or energetic shuffle for reel 2+)
        body = [s for s in primary_shots if not (enable_hook and len(primary_shots) >= 2 and s is hook_source)]
        if r_idx % 2 == 1 and len(body) > 2:
            # Alternate energetic order (highest-energy first) for variety on multi-reel variations
            body = sorted(body, key=lambda s: s.total_score, reverse=True)
        assembled.extend(body)

        # If we still have generous room under max_duration, sprinkle top non-overlapping bonus shots from longer clips!
        current_dur = sum(s.duration for s in assembled)
        bonus_shots.sort(key=lambda s: s.total_score, reverse=True)
        for b in bonus_shots:
            if current_dur + b.duration <= max_duration * 0.92 and len(assembled) < 24:
                assembled.append(b)
                current_dur += b.duration

        # Enforce hard max_duration cap gracefully while keeping as many clips represented as possible.
        total_dur = sum(s.duration for s in assembled)
        if total_dur > max_duration:
            scale = max_duration / total_dur
            trimmed: List[ClipShotCandidate] = []
            acc = 0.0
            for s in assembled:
                new_len = max(1.5, round(s.duration * scale, 2))
                if acc + new_len > max_duration:
                    rem = round(max_duration - acc, 2)
                    if rem < 1.2:
                        break
                    new_len = rem
                trimmed.append(
                    ClipShotCandidate(
                        clip_index=s.clip_index,
                        clip_path=s.clip_path,
                        clip_name=s.clip_name,
                        start=s.start,
                        end=round(min(s.media_info.duration, s.start + new_len), 3),
                        visual_score=s.visual_score,
                        audio_score=s.audio_score,
                        total_score=s.total_score,
                        sharpness=s.sharpness,
                        motion=s.motion,
                        brightness=s.brightness,
                        reason=s.reason,
                        media_info=s.media_info,
                    )
                )
                acc += new_len
            assembled = trimmed
            if enable_hook and assembled:
                hook_dur = assembled[0].duration

        if reel_count == 1:
            title = f"Event Highlight Reel ({focus_label})" if focus_label else f"Event Highlight Reel ({n_clips} Scenes)"
        else:
            style_tag = ["Best Moments Cut", "High-Energy Cut", "Alternate Scene Cut"][r_idx % 3]
            title = f"Event Reel {r_idx + 1} — {style_tag}"

        hook_text = focus_label.upper()[:36] if focus_label else "BEST MOMENTS"
        summary = (
            f"Combined {len(assembled)} top-scoring shots across {len({s.clip_index for s in assembled})}/{n_clips} "
            f"event clips ({sum(s.duration for s in assembled):.1f}s total)."
        )
        plans.append(
            EventReelPlan(
                index=r_idx + 1,
                title=title,
                hook_caption=hook_text,
                summary=summary,
                shots=assembled,
                hook_duration=hook_dur,
            )
        )

    return plans


def _build_shot_normalize_filter(
    crop_mode: str,
    width: int,
    height: int,
    fps: int,
    input_label: str = "[0:v]",
    output_label: str = "[vout]",
) -> str:
    if crop_mode == "blur":
        return (
            f"{input_label}fps={fps},split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=20:2[bgb];"
            f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1{output_label}"
        )
    return (
        f"{input_label}fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1{output_label}"
    )


def _normalize_and_stitch_shots(
    shots: List[ClipShotCandidate],
    output_stitched_mp4: Path,
    width: int,
    height: int,
    fps: int,
    crop_mode: str,
) -> tuple[Path, List[StorySegment], MediaInfo]:
    """Normalize mixed-orientation/FPS/audio shots and concatenate them into one clean intermediate MP4."""
    ffmpeg = get_ffmpeg_path()
    output_stitched_mp4 = Path(output_stitched_mp4)
    output_stitched_mp4.parent.mkdir(parents=True, exist_ok=True)

    temp_parts: List[Path] = []
    stitched_segments: List[StorySegment] = []
    cursor = 0.0

    with tempfile.TemporaryDirectory(prefix="reel_maker_mc_parts_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, shot in enumerate(shots):
            part_path = tmp / f"part_{idx:03d}.mp4"
            dur = max(0.5, shot.end - shot.start)
            crop_vf = _build_shot_normalize_filter(
                crop_mode=crop_mode,
                width=width,
                height=height,
                fps=fps,
                input_label="[0:v]",
                output_label="[vout]",
            )

            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{shot.start:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(shot.clip_path),
            ]
            if not shot.media_info.has_audio:
                cmd.extend(["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
                af_map = "[1:a]aresample=48000,aformat=channel_layouts=stereo[aout]"
            else:
                af_map = "aresample=48000,aformat=channel_layouts=stereo"

            if not shot.media_info.has_audio:
                cmd.extend(
                    [
                        "-filter_complex",
                        f"{crop_vf};{af_map}",
                        "-map",
                        "[vout]",
                        "-map",
                        "[aout]",
                    ]
                )
            else:
                cmd.extend(
                    [
                        "-filter_complex",
                        f"{crop_vf};[0:a]{af_map}[aout]",
                        "-map",
                        "[vout]",
                        "-map",
                        "[aout]",
                    ]
                )

            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    str(fps),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-shortest",
                    str(part_path),
                ]
            )
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed normalizing clip '{shot.clip_name}' ({shot.start:.1f}-{shot.end:.1f}s):\n"
                    f"{res.stderr.strip()}"
                )
            part_info = probe_media(part_path)
            actual_dur = max(0.3, part_info.duration)
            temp_parts.append(part_path)
            stitched_segments.append(
                StorySegment(
                    start=round(cursor, 3),
                    end=round(cursor + actual_dur, 3),
                    reason=f"{shot.clip_name} [{shot.start:.1f}-{shot.end:.1f}s] ({shot.reason})",
                )
            )
            cursor += actual_dur

        # Concatenate normalized uniform parts cleanly (stream copy is instant and lossless!).
        concat_list = tmp / "concat.txt"
        concat_lines = [f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in temp_parts]
        concat_list.write_text("\n".join(concat_lines), encoding="utf-8")

        concat_cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_stitched_mp4),
        ]
        c_res = subprocess.run(concat_cmd, capture_output=True, text=True)
        if c_res.returncode != 0:
            raise RuntimeError(f"FFmpeg concat failed while stitching event shots:\n{c_res.stderr.strip()}")

    stitched_info = probe_media(output_stitched_mp4)
    return output_stitched_mp4, stitched_segments, stitched_info


def render_multi_clip_reel_plan(
    plan: EventReelPlan,
    output_dir: Path,
    whisper_model: str = "tiny",
    whisper_backend: str = "auto",
    language: Optional[str] = None,
    whisper_device: str = "cpu",
    whisper_compute_type: str = "auto",
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crop_mode: str = "center",
    max_duration: float = 90.0,
    crf: Optional[int] = None,
    preset: str = "medium",
    video_bitrate: str = DEFAULT_VIDEO_BITRATE,
    maxrate: str = DEFAULT_MAXRATE,
    bufsize: str = DEFAULT_BUFSIZE,
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE,
    font_name: str = "Arial",
    font_size: int = 74,
    primary_color_hex: str = "#FFFFFF",
    highlight_color_hex: str = "#FFEA00",
    outline_color_hex: str = "#000000",
    caption_position: str = "bottom",
    caption_margin_v: int = 290,
    caption_bold: bool = True,
    caption_uppercase: bool = True,
    highlight_active_word: bool = True,
    enable_hook_zoom: bool = True,
    enable_hook_sfx: bool = True,
    enable_auto_zoom: bool = True,
    zoom_pattern: str = "dynamic_mix",
    beat_interval_seconds: Optional[float] = None,
    min_zoom: float = 1.00,
    max_zoom: float = 1.20,
    transition_type: str = "hard_cut",
    transition_duration: float = 0.0,
    bg_music_enabled: bool = False,
    bg_music_volume_db: float = -20.0,
    bg_music_energy: str = "subtle",
    bg_music_tempo_bpm: Optional[float] = None,
    bg_music_track_path: Optional[Path] = None,
    color_grade: str = "none",
    renderer_preference: str = "auto",
    enable_3d_motion: bool = True,
    active_style: Optional[StyleProfile] = None,
) -> dict:
    """Stitch best shots, transcribe any speech for captions, and render final 1080p vertical reel."""
    slug = slugify(plan.title)
    story_dir = Path(output_dir) / f"{plan.index:02d}_{slug}"
    story_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="reel_maker_mc_stitch_") as tmpdir:
        stitched_mp4 = Path(tmpdir) / "stitched_event.mp4"
        _, stitched_segments, stitched_info = _normalize_and_stitch_shots(
            shots=plan.shots,
            output_stitched_mp4=stitched_mp4,
            width=width,
            height=height,
            fps=fps,
            crop_mode=crop_mode,
        )

        # Transcribe speech if any clip had real audio; never crash on silent/music-only B-roll!
        caption_events: List[CaptionEvent] = []
        any_real_audio = any(s.media_info.has_audio for s in plan.shots)
        if any_real_audio:
            try:
                stitched_transcript: Transcript = transcribe_video(
                    video_path=stitched_mp4,
                    model_size=whisper_model,
                    backend=whisper_backend,
                    language=language,
                    device=whisper_device,
                    compute_type=whisper_compute_type,
                )
                remapped_words = extract_remapped_words(stitched_transcript, stitched_segments)
                caption_events = build_caption_events(remapped_words, max_words=4, max_chars=26)
            except Exception:
                caption_events = []

        # Pick hook banner text: use best opening caption phrase if spoken, else plan hook_caption
        hook_banner = plan.hook_caption
        if caption_events and len(caption_events[0].text.strip()) >= 4:
            hook_banner = caption_events[0].text.strip().upper()[:42]

        srt_path = write_srt(caption_events, story_dir / "captions.srt")
        ass_path = write_ass(
            caption_events,
            story_dir / "captions.ass",
            play_res_x=width,
            play_res_y=height,
            font_name=font_name,
            font_size=font_size,
            highlight_active_word=highlight_active_word,
            hook_caption=hook_banner if plan.hook_duration > 0.2 else None,
            hook_duration=plan.hook_duration,
            primary_color_hex=primary_color_hex,
            highlight_color_hex=highlight_color_hex,
            outline_color_hex=outline_color_hex,
            position=caption_position,
            margin_v=caption_margin_v,
            bold=caption_bold,
            uppercase=caption_uppercase,
        )

        stitched_story = StoryAngle(
            title=plan.title,
            hook=hook_banner,
            summary=plan.summary,
            segments=stitched_segments,
        )

        # If all event clips were silent B-roll and no style music was set, add a clean subtle music bed!
        effective_music = bg_music_enabled or (not any_real_audio)
        effective_music_energy = bg_music_energy if bg_music_enabled else "moderate"

        reel_path = story_dir / "reel.mp4"
        _, engine_used, comp_html_path = render_reel_with_hyperframes(
            source_video=stitched_mp4,
            story=stitched_story,
            output_path=reel_path,
            media_info=stitched_info,
            caption_events=caption_events,
            ass_path=ass_path if (caption_events or plan.hook_duration > 0.2) else None,
            width=width,
            height=height,
            fps=fps,
            crop_mode="center",  # Already normalized to exact width x height!
            max_duration=max_duration,
            crf=crf,
            preset=preset,
            video_bitrate=video_bitrate,
            maxrate=maxrate,
            bufsize=bufsize,
            audio_bitrate=audio_bitrate,
            hook_caption=hook_banner if plan.hook_duration > 0.2 else None,
            hook_duration=plan.hook_duration,
            is_cold_open_hook=False,
            enable_hook_zoom=enable_hook_zoom,
            enable_hook_sfx=enable_hook_sfx,
            enable_auto_zoom=enable_auto_zoom,
            zoom_pattern=zoom_pattern,
            beat_interval_seconds=beat_interval_seconds,
            min_zoom=min_zoom,
            max_zoom=max_zoom,
            transition_type=transition_type,
            transition_duration=transition_duration,
            bg_music_enabled=effective_music,
            bg_music_volume_db=bg_music_volume_db,
            bg_music_energy=effective_music_energy,
            bg_music_tempo_bpm=bg_music_tempo_bpm,
            bg_music_track_path=bg_music_track_path,
            color_grade=color_grade,
            font_name=font_name,
            font_size=font_size,
            primary_color_hex=primary_color_hex,
            highlight_color_hex=highlight_color_hex,
            outline_color_hex=outline_color_hex,
            caption_position=caption_position,
            caption_uppercase=caption_uppercase,
            enable_3d_motion=enable_3d_motion,
            renderer_preference=renderer_preference,
        )

    out_info = probe_media(reel_path)
    meta_path = story_dir / "metadata.json"
    meta_payload = {
        "index": plan.index,
        "mode": "multi_clip_event_reel",
        "title": plan.title,
        "hook": hook_banner,
        "summary": plan.summary,
        "source_clips": [
            {
                "clip_index": s.clip_index + 1,
                "clip_name": s.clip_name,
                "start": s.start,
                "end": s.end,
                "duration": round(s.duration, 2),
                "visual_score": s.visual_score,
                "audio_score": s.audio_score,
                "total_score": s.total_score,
                "reason": s.reason,
            }
            for s in plan.shots
        ],
        "duration_seconds": round(out_info.duration, 2),
        "resolution": f"{out_info.width}x{out_info.height}",
        "caption_cues": len(caption_events),
        "crop_mode": crop_mode,
        "color_grade": color_grade,
        "renderer_engine": engine_used,
        "hyperframes_composition": str(comp_html_path),
        "style_profile": active_style.name if active_style else None,
        "video_bitrate": video_bitrate,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return {
        "index": plan.index,
        "title": plan.title,
        "folder": story_dir,
        "video_path": reel_path,
        "srt_path": srt_path,
        "ass_path": ass_path,
        "metadata_path": meta_path,
        "duration": out_info.duration,
        "caption_count": len(caption_events),
    }
