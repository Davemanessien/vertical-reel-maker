"""FFmpeg-based 1080p H.264 high-bitrate vertical 9:16 reel renderer with hook FX and auto-zoom."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from reel_maker.color_grade import get_color_grade_filter
from reel_maker.ffmpeg_utils import MediaInfo, escape_ffmpeg_filter_path, get_ffmpeg_path
from reel_maker.models import StoryAngle

DEFAULT_VIDEO_BITRATE = "12M"
DEFAULT_MAXRATE = "16M"
DEFAULT_BUFSIZE = "24M"
DEFAULT_AUDIO_BITRATE = "256k"


@dataclass(frozen=True)
class ZoomBeat:
    """One visual framing beat in the reel timeline (in seconds)."""

    start: float
    end: float
    z_start: float
    z_end: float
    x_bias: float = 0.50
    y_bias: float = 0.48
    label: str = "beat"


def ffmpeg_supports_filter(filter_name: str) -> bool:
    """Return True if the active FFmpeg binary supports a given filter (e.g. 'ass')."""
    ffmpeg = get_ffmpeg_path()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return False
    for line in result.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == filter_name:
            return True
    return False


def build_dynamic_zoom_schedule(
    total_duration: float,
    hook_duration: float = 0.0,
    enable_hook_zoom: bool = True,
    enable_auto_zoom: bool = True,
    zoom_pattern: str = "dynamic_mix",
    beat_interval_seconds: Optional[float] = None,
    min_zoom: float = 1.00,
    max_zoom: float = 1.20,
) -> List[ZoomBeat]:
    """Build opening hook quick zoom-in + eye-catching auto-zoom / cut-change beats matching a style profile."""
    total_duration = max(0.5, float(total_duration))
    min_zoom = max(1.00, float(min_zoom))
    max_zoom = max(min_zoom, float(max_zoom))
    mid_zoom = round(min_zoom + 0.62 * (max_zoom - min_zoom), 3)
    soft_zoom = round(min_zoom + 0.35 * (max_zoom - min_zoom), 3)
    beats: List[ZoomBeat] = []
    cursor = 0.0

    # 1. Opening hook quick zoom-in (fast 0.45s punch-in -> dynamic hold across hook).
    effective_hook = min(total_duration, max(0.0, float(hook_duration)))
    if enable_hook_zoom and effective_hook > 0.5:
        punch_end = min(effective_hook, 0.45)
        hook_peak = max(1.16, max_zoom)
        beats.append(
            ZoomBeat(
                start=0.0,
                end=punch_end,
                z_start=min_zoom,
                z_end=hook_peak,
                x_bias=0.50,
                y_bias=0.46,
                label="hook_quick_zoom_in",
            )
        )
        if effective_hook > punch_end + 0.05:
            beats.append(
                ZoomBeat(
                    start=punch_end,
                    end=effective_hook,
                    z_start=hook_peak,
                    z_end=round(max(min_zoom, hook_peak - 0.05), 3),
                    x_bias=0.50,
                    y_bias=0.46,
                    label="hook_hold",
                )
            )
        cursor = effective_hook

    if not enable_auto_zoom or zoom_pattern == "static":
        if cursor < total_duration:
            beats.append(
                ZoomBeat(
                    start=cursor,
                    end=total_duration,
                    z_start=min_zoom,
                    z_end=min_zoom,
                    x_bias=0.50,
                    y_bias=0.50,
                    label="static",
                )
            )
        return beats

    # 2. Alternating editorial jump cuts & smooth zooms driven by profile cadence (default 3.0-5.0s).
    if beat_interval_seconds is not None and beat_interval_seconds >= 1.5:
        base = float(beat_interval_seconds)
        cadence_seconds = (
            max(1.5, base * 0.90),
            max(1.5, base * 1.08),
            max(1.5, base * 0.96),
            max(1.5, base * 1.06),
        )
    else:
        cadence_seconds = (3.5, 4.2, 3.8, 4.6, 3.4, 4.4)

    if zoom_pattern == "slow_push":
        shot_styles = (
            ("slow_push", min_zoom, soft_zoom, 0.50, 0.48),
            ("slow_pull", soft_zoom, min_zoom, 0.50, 0.48),
        )
    elif zoom_pattern == "punch_cuts":
        shot_styles = (
            ("wide_hold", min_zoom, min_zoom, 0.50, 0.50),
            ("punch_in_cut", max_zoom, max_zoom, 0.50, 0.44),
            ("mid_cut", mid_zoom, mid_zoom, 0.44, 0.48),
            ("punch_in_right", max_zoom, max_zoom, 0.58, 0.46),
        )
    else:
        shot_styles = (
            ("wide_push", min_zoom, soft_zoom, 0.50, 0.48),
            ("punch_in_cut", mid_zoom, max_zoom, 0.50, 0.44),
            ("left_drift", soft_zoom, mid_zoom, 0.38, 0.48),
            ("pull_out", mid_zoom, min_zoom, 0.50, 0.50),
            ("right_drift", soft_zoom, mid_zoom, 0.62, 0.48),
        )

    max_tail = max(5.0, max(cadence_seconds) * 1.15)
    step_idx = 0
    while cursor < total_duration - 0.05:
        step_len = cadence_seconds[step_idx % len(cadence_seconds)]
        remaining = total_duration - cursor
        if remaining <= max_tail and remaining <= step_len * 1.25:
            end_t = total_duration
        elif remaining - step_len < 1.8:
            end_t = round(cursor + remaining / 2.0, 3)
        else:
            end_t = round(cursor + step_len, 3)

        label, z0, z1, xb, yb = shot_styles[step_idx % len(shot_styles)]
        beats.append(
            ZoomBeat(
                start=round(cursor, 3),
                end=round(min(total_duration, end_t), 3),
                z_start=z0,
                z_end=z1,
                x_bias=xb,
                y_bias=yb,
                label=label,
            )
        )
        cursor = end_t
        step_idx += 1

    return beats


def _build_zoompan_expressions(beats: List[ZoomBeat], fps: int) -> tuple[str, str, str]:
    """Compile a list of ZoomBeats into FFmpeg zoompan (z, x, y) per-frame expressions."""
    if not beats:
        return "1.0", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"

    z_expr = "1.0000"
    x_bias_expr = "0.5000"
    y_bias_expr = "0.5000"

    # Nest `if(lt(on, end_frame), value, rest)` from last beat backwards.
    for beat in reversed(beats):
        f_start = int(round(beat.start * fps))
        f_end = max(f_start + 1, int(round(beat.end * fps)))
        f_span = max(1, f_end - f_start)

        if abs(beat.z_end - beat.z_start) < 1e-4:
            beat_z = f"{beat.z_start:.4f}"
        else:
            delta = beat.z_end - beat.z_start
            beat_z = f"({beat.z_start:.4f}+({delta:.4f})*min(1,max(0,(on-{f_start})/{f_span})))"

        z_expr = f"if(lt(on,{f_end}),{beat_z},{z_expr})"
        x_bias_expr = f"if(lt(on,{f_end}),{beat.x_bias:.4f},{x_bias_expr})"
        y_bias_expr = f"if(lt(on,{f_end}),{beat.y_bias:.4f},{y_bias_expr})"

    x_expr = f"(iw-iw/zoom)*({x_bias_expr})"
    y_expr = f"(ih-ih/zoom)*({y_bias_expr})"
    return z_expr, x_expr, y_expr


def render_vertical_reel(
    source_video: Path,
    story: StoryAngle,
    output_path: Path,
    media_info: MediaInfo,
    ass_path: Optional[Path] = None,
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
    hook_duration: float = 0.0,
    is_cold_open_hook: bool = False,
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
    flow_broll_clips: Optional[List[tuple[Path, float, float]]] = None,
    color_grade: str = "none",
) -> Path:
    """Trim, stitch, splice optional manual Google Flow B-roll clips, apply style/hook FX + auto-zoom + music, burn captions, and encode high-bitrate H.264."""
    if not story.segments:
        raise ValueError(f"Story '{story.title}' has no segments to render.")
    if crop_mode not in {"center", "blur"}:
        raise ValueError(f"Unsupported crop_mode '{crop_mode}'. Use 'center' or 'blur'.")

    ffmpeg = get_ffmpeg_path()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    filter_parts: List[str] = []
    n_segs = len(story.segments)
    expected_duration = min(max_duration, story.total_duration)
    trans_dur = max(0.0, min(0.6, float(transition_duration)))

    for idx, seg in enumerate(story.segments):
        v_chain = f"[0:v]trim=start={seg.start:.3f}:end={seg.end:.3f},setpts=PTS-STARTPTS"
        # Apply dip-to-black fades at internal segment boundaries when transition_type == 'fade_black'.
        if transition_type == "fade_black" and n_segs > 1 and trans_dur > 0.05:
            half_d = min(trans_dur * 0.6, seg.duration * 0.25)
            if idx > 0 and half_d > 0.04:
                v_chain += f",fade=t=in:st=0:d={half_d:.3f}"
            if idx < n_segs - 1 and half_d > 0.04:
                out_st = max(0.0, seg.duration - half_d)
                v_chain += f",fade=t=out:st={out_st:.3f}:d={half_d:.3f}"
        filter_parts.append(f"{v_chain}[v{idx}]")

        if media_info.has_audio:
            filter_parts.append(
                f"[0:a]atrim=start={seg.start:.3f}:end={seg.end:.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )

    if n_segs > 1:
        use_xfade = (
            transition_type == "crossfade"
            and trans_dur > 0.05
            and all(seg.duration > trans_dur * 2.2 for seg in story.segments)
        )
        if use_xfade:
            # Normalize fps/timebase before xfade across segments.
            for idx in range(n_segs):
                filter_parts.append(f"[v{idx}]fps={fps},format=yuv420p[vx{idx}]")
            cur_v = "vx0"
            cur_offset = story.segments[0].duration - trans_dur
            for idx in range(1, n_segs):
                out_v = f"vxf{idx}"
                filter_parts.append(
                    f"[{cur_v}][vx{idx}]xfade=transition=fade:duration={trans_dur:.3f}:"
                    f"offset={max(0.0, cur_offset):.3f}[{out_v}]"
                )
                cur_v = out_v
                cur_offset += story.segments[idx].duration - trans_dur
            video_label = cur_v

            if media_info.has_audio:
                cur_a = "a0"
                for idx in range(1, n_segs):
                    out_a = f"axf{idx}"
                    filter_parts.append(
                        f"[{cur_a}][a{idx}]acrossfade=d={trans_dur:.3f}:c1=tri:c2=tri[{out_a}]"
                    )
                    cur_a = out_a
                audio_label = cur_a
            else:
                audio_label = None
        elif media_info.has_audio:
            concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(n_segs))
            filter_parts.append(f"{concat_inputs}concat=n={n_segs}:v=1:a=1[vcat][acat]")
            video_label = "vcat"
            audio_label = "acat"
        else:
            concat_inputs = "".join(f"[v{i}]" for i in range(n_segs))
            filter_parts.append(f"{concat_inputs}concat=n={n_segs}:v=1:a=0[vcat]")
            video_label = "vcat"
            audio_label = None
    else:
        video_label = "v0"
        audio_label = "a0" if media_info.has_audio else None

    # Reframe to target 1080p aspect ratio (default 1080x1920 9:16).
    if crop_mode == "center":
        filter_parts.append(
            f"[{video_label}]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},setsar=1,fps={fps}[vvert]"
        )
    else:
        filter_parts.append(f"[{video_label}]split=2[bg][fg]")
        filter_parts.append(
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},boxblur=25:5,setsar=1[bgblur]"
        )
        filter_parts.append(
            f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[fgscaled]"
        )
        filter_parts.append(
            f"[bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={fps}[vvert]"
        )

    current_video = "vvert"
    extra_inputs: List[str] = []
    next_input_idx = 1

    # Splice manually dropped Google Flow AI B-roll clips visually over the timeline (preserving speaker audio).
    valid_flow_clips = [
        (Path(p), float(ins_t), float(dur))
        for (p, ins_t, dur) in (flow_broll_clips or [])
        if Path(p).is_file() and dur >= 0.5 and ins_t < expected_duration - 0.3
    ]
    for f_idx, (clip_path, ins_t, clip_dur) in enumerate(valid_flow_clips):
        extra_inputs.extend(["-i", str(clip_path)])
        in_idx = next_input_idx
        next_input_idx += 1
        end_t = min(expected_duration, ins_t + clip_dur)
        eff_dur = max(0.5, end_t - ins_t)
        broll_lbl = f"fbroll{f_idx}"
        out_lbl = f"vflow{f_idx}"
        filter_parts.append(
            f"[{in_idx}:v]trim=start=0:duration={eff_dur:.3f},setpts=PTS-STARTPTS+{ins_t:.3f}/TB,"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},setsar=1,fps={fps}[{broll_lbl}]"
        )
        filter_parts.append(
            f"[{current_video}][{broll_lbl}]overlay=0:0:"
            f"enable='between(t,{ins_t:.3f},{end_t:.3f})':eof_action=pass[{out_lbl}]"
        )
        current_video = out_lbl

    # Dynamic hook quick zoom-in + style-driven auto-zoom / jump-cut framing changes.
    apply_motion = (enable_hook_zoom and hook_duration > 0.5) or (
        enable_auto_zoom and zoom_pattern != "static"
    )
    if apply_motion:
        beats = build_dynamic_zoom_schedule(
            total_duration=expected_duration,
            hook_duration=hook_duration,
            enable_hook_zoom=enable_hook_zoom,
            enable_auto_zoom=enable_auto_zoom,
            zoom_pattern=zoom_pattern,
            beat_interval_seconds=beat_interval_seconds,
            min_zoom=min_zoom,
            max_zoom=max_zoom,
        )
        z_expr, x_expr, y_expr = _build_zoompan_expressions(beats, fps=fps)
        filter_parts.append(
            f"[{current_video}]zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
            f"d=1:s={width}x{height}:fps={fps},setsar=1[vzoom]"
        )
        current_video = "vzoom"

    # Apply free FFmpeg color grading preset BEFORE captions so subtitles stay crisp and un-tinted.
    grade_vf = get_color_grade_filter(color_grade)
    if grade_vf:
        filter_parts.append(f"[{current_video}]{grade_vf}[vgrade]")
        current_video = "vgrade"

    # Burn in styled ASS captions (including bold opening hook banner when present).
    if ass_path is not None and Path(ass_path).is_file():
        ass_text = Path(ass_path).read_text(encoding="utf-8")
        if "Dialogue:" in ass_text:
            if not ffmpeg_supports_filter("ass"):
                raise RuntimeError(
                    "Your FFmpeg binary was built without libass ('ass' filter), which is "
                    "required to burn in styled captions. Please install a full FFmpeg build "
                    "(e.g. `winget install Gyan.FFmpeg` on Windows or `brew install ffmpeg` on macOS)."
                )
            escaped_ass = escape_ffmpeg_filter_path(Path(ass_path))
            filter_parts.append(f"[{current_video}]ass='{escaped_ass}'[vout]")
            current_video = "vout"

    # Build audio mix: voice + optional hook SFX + optional background music bed.
    final_audio_label = audio_label
    want_sfx = audio_label is not None and enable_hook_sfx and hook_duration > 0.5
    want_music = audio_label is not None and bg_music_enabled

    if audio_label is not None and (want_sfx or want_music):
        filter_parts.append(
            f"[{audio_label}]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[avoice]"
        )
        mix_labels: List[str] = ["avoice"]

        if want_sfx:
            filter_parts.append(
                "aevalsrc=exprs='0.34*sin(2*PI*(125*t-42*t*t))*exp(-6.5*t)*min(1,t/0.015)':"
                "s=48000:d=0.55:c=stereo[sboom]"
            )
            filter_parts.append(
                "anoisesrc=color=pink:amplitude=0.16:sample_rate=48000:duration=0.45,"
                "bandpass=f=1100:width_type=h:w=900,"
                "afade=t=in:st=0:d=0.12,afade=t=out:st=0.18:d=0.25,"
                "aformat=channel_layouts=stereo[swhoosh]"
            )
            if is_cold_open_hook and hook_duration < expected_duration - 0.5:
                delay_ms = max(0, int(round((hook_duration - 0.12) * 1000)))
                filter_parts.append(
                    "anoisesrc=color=pink:amplitude=0.12:sample_rate=48000:duration=0.30,"
                    "bandpass=f=1500:width_type=h:w=1000,"
                    "afade=t=in:st=0:d=0.10,afade=t=out:st=0.12:d=0.16,"
                    f"aformat=channel_layouts=stereo,adelay={delay_ms}|{delay_ms}[strans]"
                )
                filter_parts.append(
                    "[sboom][swhoosh][strans]amix=inputs=3:duration=longest:normalize=0[hsfx]"
                )
            else:
                filter_parts.append(
                    "[sboom][swhoosh]amix=inputs=2:duration=longest:normalize=0[hsfx]"
                )
            mix_labels.append("hsfx")

        if want_music:
            music_gain = 10.0 ** (max(-36.0, min(-8.0, float(bg_music_volume_db))) / 20.0)
            fade_out_st = max(0.5, expected_duration - 1.2)
            if bg_music_track_path is not None and Path(bg_music_track_path).is_file():
                extra_inputs.extend(["-stream_loop", "-1", "-i", str(bg_music_track_path)])
                music_in_idx = next_input_idx
                next_input_idx += 1
                filter_parts.append(
                    f"[{music_in_idx}:a]atrim=0:{expected_duration + 1.0:.2f},aresample=48000,"
                    f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={music_gain:.4f},afade=t=in:st=0:d=0.6,"
                    f"afade=t=out:st={fade_out_st:.2f}:d=1.0[bgbed]"
                )
            else:
                # Synthesize a warm, non-distracting ambient chord pulse bed tuned to tempo/energy.
                beat_hz = round((bg_music_tempo_bpm or (112.0 if bg_music_energy == "upbeat" else 92.0)) / 60.0, 3)
                pulse_depth = 0.25 if bg_music_energy == "upbeat" else 0.14
                filter_parts.append(
                    "aevalsrc=exprs='"
                    f"{music_gain:.4f}*(0.45*sin(2*PI*110*t)+0.30*sin(2*PI*164.81*t)"
                    f"+0.25*sin(2*PI*220*t)+0.18*sin(2*PI*261.63*t))"
                    f"*(1-{pulse_depth:.2f}+{pulse_depth:.2f}*sin(2*PI*{beat_hz:.3f}*t))':"
                    f"s=48000:d={expected_duration + 1.0:.2f}:c=stereo,"
                    f"lowpass=f=900,afade=t=in:st=0:d=0.6,"
                    f"afade=t=out:st={fade_out_st:.2f}:d=1.0[bgbed]"
                )
            mix_labels.append("bgbed")

        inputs_str = "".join(f"[{lbl}]" for lbl in mix_labels)
        filter_parts.append(
            f"{inputs_str}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95[aout]"
        )
        final_audio_label = "aout"

    filter_complex = ";".join(filter_parts)

    cmd: List[str] = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(source_video),
        *extra_inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        f"[{current_video}]",
    ]
    if final_audio_label is not None:
        cmd.extend(["-map", f"[{final_audio_label}]"])

    # 1080p high-bitrate H.264 export settings.
    encode_args: List[str] = [
        "-t",
        f"{max_duration:.3f}",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-level:v",
        "4.2",
        "-preset",
        preset,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if video_bitrate:
        encode_args.extend(
            [
                "-b:v",
                video_bitrate,
                "-maxrate",
                maxrate,
                "-bufsize",
                bufsize,
            ]
        )
    elif crf is not None:
        encode_args.extend(["-crf", str(crf)])

    cmd.extend(encode_args)

    if final_audio_label is not None:
        cmd.extend(["-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2"])

    cmd.append(str(output_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed while rendering '{story.title}' (exit {result.returncode}):\n"
            f"{result.stderr}"
        )

    return output_path
