"""End-to-end orchestration pipeline from long video (local or Google Drive) to vertical HD reels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Union

from reel_maker.captions import build_caption_events, extract_remapped_words, write_ass, write_srt
from reel_maker.cost_guard import assert_zero_cost_config
from reel_maker.ffmpeg_utils import probe_media
from reel_maker.flow_clips import (
    DEFAULT_FLOW_CLIPS_DIR,
    FlowClipManifest,
    ensure_flow_clips_dir,
    plan_flow_clips_for_stories,
)
from reel_maker.gdrive import (
    DEFAULT_OUTPUT_FOLDER,
    DriveUploadSummary,
    GoogleDriveClient,
    is_drive_folder_url,
    is_drive_url,
    print_share_links,
)
from reel_maker.hook_detector import (
    AudioEnergyProfile,
    apply_hook_to_story,
    compute_audio_energy_profile,
    detect_story_hook,
)
from reel_maker.hyperframes_renderer import render_reel_with_hyperframes
from reel_maker.models import StoryPlan, Transcript
from reel_maker.multi_clip import plan_multi_clip_reels, render_multi_clip_reel_plan
from reel_maker.renderer import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_BUFSIZE,
    DEFAULT_MAXRATE,
    DEFAULT_VIDEO_BITRATE,
)
from reel_maker.story_finder import find_story_angles, slugify
from reel_maker.style_profile import DEFAULT_STYLES_DIR, StyleProfile, StyleProfileStore
from reel_maker.transcribe import transcribe_video

ProgressCallback = Callable[[float, str], None]


class FlowClipsPausedError(RuntimeError):
    """Raised intentionally when AI B-roll Flow prompts have been saved and the edit pauses for user clips."""

    def __init__(self, manifest: FlowClipManifest) -> None:
        self.manifest = manifest
        pending = len(manifest.pending_requests)
        super().__init__(
            f"Paused for {pending} manual Google Flow AI clip(s). "
            f"Open `{manifest.prompts_markdown_path}`, paste the prompts into Google Flow (free daily credits), "
            f"drop the downloaded .mp4 files into `{manifest.flow_clips_dir}`, and re-run to resume."
        )


@dataclass
class PipelineConfig:
    """Configuration for the video-to-reels pipeline."""

    video_path: Union[str, Path] = ""
    video_paths: Optional[List[Union[str, Path]]] = None
    output_dir: Path = Path("outputs")
    whisper_model: str = "base"
    whisper_backend: str = "auto"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "auto"
    language: Optional[str] = None
    llm_provider: str = "auto"
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    min_stories: int = 5
    max_stories: int = 10
    max_duration: float = 90.0
    crop_mode: str = "center"
    fps: int = 30
    crf: Optional[int] = None
    preset: str = "medium"
    video_bitrate: str = DEFAULT_VIDEO_BITRATE
    maxrate: str = DEFAULT_MAXRATE
    bufsize: str = DEFAULT_BUFSIZE
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE
    font_name: str = "Arial"
    font_size: int = 74
    highlight_active_word: bool = True
    # Hook detection & dynamic retention motion
    enable_hook_detection: bool = True
    enable_hook_zoom: bool = True
    enable_hook_sfx: bool = True
    enable_auto_zoom: bool = True
    color_grade: str = "none"
    # Optional reusable style profile (name, JSON path, or StyleProfile instance)
    style_profile: Optional[Union[str, Path, StyleProfile]] = None
    styles_dir: Path = DEFAULT_STYLES_DIR
    # Rendering engine: 'auto' (HyperFrames Apache 2.0 + Three.js -> FFmpeg fallback), 'hyperframes', or 'ffmpeg'
    renderer: str = "auto"
    enable_3d_motion: bool = True
    # Free manual Google Flow AI B-roll workflow
    use_flow_clips: bool = False
    flow_clips_dir: Path = DEFAULT_FLOW_CLIPS_DIR
    pause_for_missing_flow_clips: bool = True
    reuse_transcript: bool = False
    custom_instructions: Optional[str] = None
    # Google Drive integration options
    upload_to_drive: Optional[bool] = None
    drive_folder_name: str = DEFAULT_OUTPUT_FOLDER
    drive_credentials_path: Optional[Path] = None
    drive_token_path: Optional[Path] = None
    drive_make_public: bool = True
    download_dir: Path = Path("downloads")
    drive_client: Optional[GoogleDriveClient] = None
    # Live UI progress hook: (progress_0_to_1, status_message)
    progress_callback: Optional[ProgressCallback] = None


@dataclass
class RenderedStoryResult:
    """Paths and summary metadata for one rendered reel."""

    index: int
    title: str
    folder: Path
    video_path: Path
    srt_path: Path
    ass_path: Path
    metadata_path: Path
    duration: float
    caption_count: int
    drive_reel_link: Optional[str] = None
    drive_folder_link: Optional[str] = None


def run_pipeline(config: PipelineConfig) -> List[RenderedStoryResult]:
    """Execute the full zero-cost workflow: Cost Guard -> (Drive download) -> Whisper -> Free AI -> Hook -> (Flow clips) -> HyperFrames/FFmpeg -> (Drive upload)."""
    # Mandatory pre-job Cost Guard verification (refuses any paid API/service immediately).
    assert_zero_cost_config(
        llm_provider=config.llm_provider,
        whisper_backend=config.whisper_backend,
        llm_base_url=config.llm_base_url,
        renderer=config.renderer,
        rea_video_vlm=False,
    )
    ensure_flow_clips_dir(config.flow_clips_dir)

    raw_sources: List[str] = [str(p).strip() for p in (config.video_paths or []) if str(p).strip()]
    if not raw_sources and str(config.video_path).strip():
        raw_sources = [str(config.video_path).strip()]
    if not raw_sources:
        raise ValueError("No video path or Google Drive link provided.")

    any_drive_folder = any(is_drive_folder_url(src) for src in raw_sources)
    is_multi_clip = len(raw_sources) >= 2 or any_drive_folder
    raw_source = raw_sources[0]
    any_drive_input = any(is_drive_url(src) for src in raw_sources)
    is_drive_input = is_drive_url(raw_source)
    should_upload = config.upload_to_drive if config.upload_to_drive is not None else any_drive_input

    # Resolve optional reusable StyleProfile (by name, path, or object).
    active_style: Optional[StyleProfile] = None
    if config.style_profile is not None:
        if isinstance(config.style_profile, StyleProfile):
            active_style = config.style_profile
        else:
            store = StyleProfileStore(config.styles_dir)
            active_style = store.load(config.style_profile)
            store.set_latest(active_style.name)

    render_width = active_style.width if active_style else 1080
    render_height = active_style.height if active_style else 1920
    render_aspect = active_style.aspect_ratio if active_style else "9:16"
    render_fps = active_style.fps if active_style else config.fps
    render_crop_mode = active_style.crop_mode if active_style else config.crop_mode
    caption_font_name = active_style.captions.font_name if active_style else config.font_name
    caption_font_size = active_style.captions.font_size if active_style else config.font_size
    caption_primary_hex = active_style.captions.primary_color_hex if active_style else "#FFFFFF"
    caption_highlight_hex = active_style.captions.highlight_color_hex if active_style else "#FFEA00"
    caption_outline_hex = active_style.captions.outline_color_hex if active_style else "#000000"
    caption_position = active_style.captions.position if active_style else "bottom"
    caption_margin_v = active_style.captions.margin_v if active_style else 290
    caption_bold = active_style.captions.bold if active_style else True
    caption_uppercase = active_style.captions.uppercase if active_style else True
    caption_highlight = (
        active_style.captions.highlight_active_word if active_style else config.highlight_active_word
    )
    zoom_pattern = active_style.zoom.pattern if active_style else "dynamic_mix"
    zoom_enabled = (active_style.zoom.enabled and config.enable_auto_zoom) if active_style else config.enable_auto_zoom
    zoom_interval = active_style.zoom.interval_seconds if active_style else None
    zoom_min = active_style.zoom.min_zoom if active_style else 1.00
    zoom_max = active_style.zoom.max_zoom if active_style else 1.20
    hook_zoom = (active_style.zoom.hook_zoom_in and config.enable_hook_zoom) if active_style else config.enable_hook_zoom
    transition_type = active_style.transitions.primary_type if active_style else "hard_cut"
    transition_dur = active_style.transitions.duration_seconds if active_style else 0.0
    bg_music_on = active_style.background_music.has_music if active_style else False
    bg_music_vol_db = active_style.background_music.estimated_volume_db if active_style else -20.0
    bg_music_energy = active_style.background_music.energy_level if active_style else "subtle"
    bg_music_tempo = active_style.background_music.tempo_bpm if active_style else None
    bg_music_track = (
        Path(active_style.background_music.music_track_path)
        if active_style and active_style.background_music.music_track_path
        else None
    )

    if active_style is not None:
        print(f"[Style Profile] Applying {active_style.describe()}")

    total_steps = 4 + (1 if is_drive_input else 0) + (1 if should_upload else 0)
    step = 0

    def emit(pct: float, message: str) -> None:
        if config.progress_callback is not None:
            config.progress_callback(max(0.0, min(1.0, pct)), message)

    def next_step(label: str, pct: float) -> None:
        nonlocal step
        step += 1
        msg = f"[{step}/{total_steps}] {label}"
        print(msg)
        emit(pct, msg)

    drive_client = config.drive_client
    output_dir = Path(config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Multi-Clip Event Reel Mode (2+ clips marked: pick best shots from each & form cohesive reel(s)) ---
    if is_multi_clip:
        resolved_clips: List[Path] = []
        if any_drive_input:
            next_step(f"Downloading {sum(1 for s in raw_sources if is_drive_url(s))} Google Drive clip(s)...", 0.05)
            if drive_client is None:
                drive_client = GoogleDriveClient.from_oauth(
                    credentials_path=config.drive_credentials_path,
                    token_path=config.drive_token_path,
                )
        for src in raw_sources:
            if is_drive_folder_url(src):
                assert drive_client is not None
                resolved_clips.extend(drive_client.download_folder_videos(src, config.download_dir, max_videos=20))
            elif is_drive_url(src):
                assert drive_client is not None
                resolved_clips.append(drive_client.download_video(src, config.download_dir))
            else:
                p = Path(src).resolve()
                if not p.is_file():
                    raise FileNotFoundError(f"Video file not found: {p}")
                resolved_clips.append(p)
        resolved_clips = resolved_clips[:20]

        reel_count = config.min_stories if config.min_stories == config.max_stories else 1
        next_step(
            f"Scoring {len(resolved_clips)} event clips to find the best shots from each...",
            0.12,
        )
        plans = plan_multi_clip_reels(
            video_paths=resolved_clips,
            reel_count=reel_count,
            max_duration=config.max_duration,
            enable_hook=config.enable_hook_detection,
            preferred_cut_length=active_style.average_cut_length_seconds if active_style else None,
            custom_instructions=config.custom_instructions,
            progress_callback=emit,
        )

        next_step(
            f"Rendering {len(plans)} multi-clip 1080p high-bitrate H.264 reel(s) from {len(resolved_clips)} scenes...",
            0.50,
        )
        results: List[RenderedStoryResult] = []
        for idx, plan in enumerate(plans, start=1):
            emit(
                0.50 + 0.38 * ((idx - 1) / max(1, len(plans))),
                f"Stitching & rendering reel {idx}/{len(plans)}: {plan.title} ({len(plan.shots)} best shots)...",
            )
            rendered = render_multi_clip_reel_plan(
                plan=plan,
                output_dir=output_dir,
                whisper_model=config.whisper_model,
                whisper_backend=config.whisper_backend,
                language=config.language,
                whisper_device=config.whisper_device,
                whisper_compute_type=config.whisper_compute_type,
                width=render_width,
                height=render_height,
                fps=render_fps,
                crop_mode=render_crop_mode,
                max_duration=config.max_duration,
                crf=config.crf,
                preset=config.preset,
                video_bitrate=config.video_bitrate,
                maxrate=config.maxrate,
                bufsize=config.bufsize,
                audio_bitrate=config.audio_bitrate,
                font_name=caption_font_name,
                font_size=caption_font_size,
                primary_color_hex=caption_primary_hex,
                highlight_color_hex=caption_highlight_hex,
                outline_color_hex=caption_outline_hex,
                caption_position=caption_position,
                caption_margin_v=caption_margin_v,
                caption_bold=caption_bold,
                caption_uppercase=caption_uppercase,
                highlight_active_word=caption_highlight,
                enable_hook_zoom=hook_zoom,
                enable_hook_sfx=config.enable_hook_sfx,
                enable_auto_zoom=zoom_enabled,
                zoom_pattern=zoom_pattern,
                beat_interval_seconds=zoom_interval,
                min_zoom=zoom_min,
                max_zoom=zoom_max,
                transition_type=transition_type,
                transition_duration=transition_dur,
                bg_music_enabled=bg_music_on,
                bg_music_volume_db=bg_music_vol_db,
                bg_music_energy=bg_music_energy,
                bg_music_tempo_bpm=bg_music_tempo,
                bg_music_track_path=bg_music_track,
                color_grade=config.color_grade,
                renderer_preference=config.renderer,
                enable_3d_motion=config.enable_3d_motion,
                active_style=active_style,
            )
            print(
                f"      ({idx}/{len(plans)}) '{plan.title}' "
                f"[{rendered['duration']:.1f}s, {len(plan.shots)} best shots from {len(resolved_clips)} clips, "
                f"{rendered['caption_count']} caption cues] -> {rendered['video_path'].relative_to(output_dir)}"
            )
            results.append(
                RenderedStoryResult(
                    index=rendered["index"],
                    title=rendered["title"],
                    folder=rendered["folder"],
                    video_path=rendered["video_path"],
                    srt_path=rendered["srt_path"],
                    ass_path=rendered["ass_path"],
                    metadata_path=rendered["metadata_path"],
                    duration=rendered["duration"],
                    caption_count=rendered["caption_count"],
                )
            )

        print(f"\nSaved {len(results)} multi-clip vertical HD reel(s) locally to: {output_dir}")

        if should_upload:
            next_step(
                f"Uploading {len(results)} finished reels to Google Drive folder '{config.drive_folder_name}'...",
                0.90,
            )
            if drive_client is None:
                drive_client = GoogleDriveClient.from_oauth(
                    credentials_path=config.drive_credentials_path,
                    token_path=config.drive_token_path,
                )
            summary: DriveUploadSummary = drive_client.upload_reels(
                results=results,
                root_folder_name=config.drive_folder_name,
                make_public=config.drive_make_public,
            )
            by_index = {s.index: s for s in summary.stories}
            for res in results:
                uploaded = by_index.get(res.index)
                if uploaded:
                    res.drive_reel_link = uploaded.reel_link
                    res.drive_folder_link = uploaded.folder_link
            links_path = output_dir / "drive_links.json"
            links_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
            print_share_links(summary)

        emit(1.0, f"Finished! Created {len(results)} multi-clip reel(s) from {len(resolved_clips)} event videos.")
        return results

    if is_drive_input:
        next_step("Authenticating with Google Drive & downloading source video...", 0.05)
        if drive_client is None:
            drive_client = GoogleDriveClient.from_oauth(
                credentials_path=config.drive_credentials_path,
                token_path=config.drive_token_path,
            )
        video_path = drive_client.download_video(raw_source, config.download_dir)
    else:
        video_path = Path(raw_source).resolve()

    next_step(f"Inspecting source video: {video_path.name}", 0.12)
    media_info = probe_media(video_path)
    print(
        f"      Resolution: {media_info.width}x{media_info.height} | "
        f"Duration: {media_info.duration:.2f}s | FPS: {media_info.fps:.2f} | "
        f"Audio: {'yes' if media_info.has_audio else 'no'}"
    )

    transcript_path = output_dir / "transcript.json"
    if config.reuse_transcript and transcript_path.is_file():
        next_step(f"Reusing cached transcript: {transcript_path.name}", 0.25)
        transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    else:
        next_step(
            f"Transcribing with Whisper (backend={config.whisper_backend}, "
            f"model={config.whisper_model})...",
            0.22,
        )
        transcript = transcribe_video(
            video_path=video_path,
            model_size=config.whisper_model,
            backend=config.whisper_backend,
            language=config.language,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
        )
        transcript_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        print(
            f"      Transcribed {len(transcript.segments)} segments "
            f"(language={transcript.language or 'unknown'}) -> {transcript_path.name}"
        )

    next_step(
        f"Finding {config.min_stories}-{config.max_stories} distinct story angles "
        f"(provider={config.llm_provider}, max_duration={config.max_duration:.0f}s)...",
        0.42,
    )
    story_plan: StoryPlan = find_story_angles(
        transcript=transcript,
        provider=config.llm_provider,
        model=config.llm_model,
        min_stories=config.min_stories,
        max_stories=config.max_stories,
        max_duration=config.max_duration,
        base_url=config.llm_base_url,
        custom_instructions=config.custom_instructions,
    )
    plan_path = output_dir / "stories_plan.json"
    plan_path.write_text(story_plan.model_dump_json(indent=2), encoding="utf-8")
    print(f"      Selected {len(story_plan.stories)} story angles -> {plan_path.name}")

    # Analyze audio energy + transcript to detect the strongest 3-5s hook for each story.
    energy_profile: Optional[AudioEnergyProfile] = None
    if config.enable_hook_detection:
        emit(0.47, "Analyzing audio energy & transcript for 3-5s opening hooks...")
        if media_info.has_audio:
            try:
                energy_profile = compute_audio_energy_profile(video_path)
            except Exception as exc:
                print(f"      Warning: Audio energy analysis skipped ({exc})")

        hooked_stories = []
        for story in story_plan.stories:
            hook = detect_story_hook(
                transcript=transcript,
                story=story,
                energy_profile=energy_profile,
                llm_provider=config.llm_provider,
                llm_model=config.llm_model,
                llm_base_url=config.llm_base_url,
            )
            hooked_stories.append(apply_hook_to_story(story, hook, max_duration=config.max_duration))
        story_plan = StoryPlan(stories=hooked_stories)
        plan_path.write_text(story_plan.model_dump_json(indent=2), encoding="utf-8")

    # Manual Google Flow AI B-roll workflow (free daily credits, ZERO automation):
    flow_manifest: Optional[FlowClipManifest] = None
    want_flow = config.use_flow_clips or (active_style is not None and active_style.needs_ai_broll)
    if want_flow:
        emit(0.50, "Checking /flow_clips for manual Google Flow AI B-roll clips...")
        style_hint = active_style.notes if active_style else ""
        flow_manifest = plan_flow_clips_for_stories(
            story_plan=story_plan,
            source_video=str(video_path),
            flow_dir=config.flow_clips_dir,
            aspect_ratio=render_aspect,
            style_hint=style_hint,
        )
        if not flow_manifest.all_ready and config.pause_for_missing_flow_clips:
            emit(
                0.50,
                f"Paused: wrote {len(flow_manifest.pending_requests)} Flow prompt(s) to "
                f"{flow_manifest.prompts_markdown_path}. Drop clips in {config.flow_clips_dir} & resume.",
            )
            raise FlowClipsPausedError(flow_manifest)

    next_step(
        f"Rendering {len(story_plan.stories)} 1080p high-bitrate H.264 reels via HyperFrames/FFmpeg "
        f"(bitrate={config.video_bitrate}, hook={'on' if config.enable_hook_detection else 'off'}, "
        f"auto-zoom={'on' if config.enable_auto_zoom else 'off'})...",
        0.52,
    )
    results: List[RenderedStoryResult] = []
    used_slugs: set[str] = set()
    render_span = 0.36 if should_upload else 0.45

    for idx, story in enumerate(story_plan.stories, start=1):
        base_slug = slugify(story.title)
        folder_name = f"{idx:02d}_{base_slug}"
        if folder_name in used_slugs:
            folder_name = f"{idx:02d}_{base_slug}_{idx}"
        used_slugs.add(folder_name)

        story_dir = output_dir / folder_name
        story_dir.mkdir(parents=True, exist_ok=True)

        hook_clip = story.hook_clip if config.enable_hook_detection else None
        hook_duration = hook_clip.duration if hook_clip is not None else 0.0
        hook_banner = hook_clip.bold_caption if hook_clip is not None else None
        is_cold_open = bool(hook_clip.is_cold_open) if hook_clip is not None else False

        remapped_words = extract_remapped_words(transcript, story.segments)
        caption_events = build_caption_events(remapped_words)

        srt_path = write_srt(caption_events, story_dir / "captions.srt")
        ass_path = write_ass(
            caption_events,
            story_dir / "captions.ass",
            font_name=caption_font_name,
            font_size=caption_font_size,
            highlight_active_word=caption_highlight,
            hook_caption=hook_banner,
            hook_duration=hook_duration,
            play_res_x=render_width,
            play_res_y=render_height,
            primary_color_hex=caption_primary_hex,
            highlight_color_hex=caption_highlight_hex,
            outline_color_hex=caption_outline_hex,
            position=caption_position,
            margin_v=caption_margin_v,
            bold=caption_bold,
            uppercase=caption_uppercase,
        )

        reel_path = story_dir / "reel.mp4"
        reel_pct = 0.52 + render_span * ((idx - 1) / max(1, len(story_plan.stories)))
        hook_note = f" | hook: '{hook_banner}' ({hook_duration:.1f}s)" if hook_banner else ""
        reel_msg = (
            f"Rendering reel {idx}/{len(story_plan.stories)}: '{story.title}' "
            f"({story.total_duration:.1f}s{hook_note})"
        )
        print(
            f"      ({idx}/{len(story_plan.stories)}) '{story.title}' "
            f"[{story.total_duration:.1f}s, {len(story.segments)} seg(s), "
            f"{len(caption_events)} caption cues{hook_note}] -> {folder_name}/reel.mp4"
        )
        # Collect any matched manual Google Flow AI B-roll clips for this story.
        story_flow_clips: List[tuple[Path, float, float]] = []
        if flow_manifest is not None:
            for req in flow_manifest.requests:
                if req.story_index == idx and req.matched_local_path and Path(req.matched_local_path).is_file():
                    story_flow_clips.append(
                        (Path(req.matched_local_path), req.insert_at_seconds, req.duration_seconds)
                    )

        enable_3d = (
            active_style.enable_3d_motion_graphics
            if active_style is not None
            else config.enable_3d_motion
        )

        emit(reel_pct, reel_msg)
        _, render_engine, comp_html = render_reel_with_hyperframes(
            source_video=video_path,
            story=story,
            output_path=reel_path,
            media_info=media_info,
            caption_events=caption_events,
            ass_path=ass_path,
            width=render_width,
            height=render_height,
            fps=render_fps,
            crop_mode=render_crop_mode,
            max_duration=config.max_duration,
            crf=config.crf,
            preset=config.preset,
            video_bitrate=config.video_bitrate,
            maxrate=config.maxrate,
            bufsize=config.bufsize,
            audio_bitrate=config.audio_bitrate,
            hook_caption=hook_banner,
            hook_duration=hook_duration,
            is_cold_open_hook=is_cold_open,
            enable_hook_zoom=hook_zoom,
            enable_hook_sfx=config.enable_hook_sfx,
            enable_auto_zoom=zoom_enabled,
            zoom_pattern=zoom_pattern,
            beat_interval_seconds=zoom_interval,
            min_zoom=zoom_min,
            max_zoom=zoom_max,
            transition_type=transition_type,
            transition_duration=transition_dur,
            bg_music_enabled=bg_music_on,
            bg_music_volume_db=bg_music_vol_db,
            bg_music_energy=bg_music_energy,
            bg_music_tempo_bpm=bg_music_tempo,
            bg_music_track_path=bg_music_track,
            flow_broll_clips=story_flow_clips,
            color_grade=config.color_grade,
            font_name=caption_font_name,
            font_size=caption_font_size,
            primary_color_hex=caption_primary_hex,
            highlight_color_hex=caption_highlight_hex,
            outline_color_hex=caption_outline_hex,
            caption_position=caption_position,
            caption_uppercase=caption_uppercase,
            enable_3d_motion=enable_3d,
            renderer_preference=config.renderer,
        )

        metadata = {
            "index": idx,
            "folder": folder_name,
            "title": story.title,
            "hook": story.hook,
            "summary": story.summary,
            "total_duration_seconds": round(story.total_duration, 3),
            "resolution": f"{render_width}x{render_height}",
            "aspect_ratio": render_aspect,
            "codec": "H.264 (High Profile)",
            "render_engine": render_engine,
            "hyperframes_composition": comp_html.name,
            "video_bitrate": config.video_bitrate,
            "audio_bitrate": config.audio_bitrate,
            "crop_mode": render_crop_mode,
            "color_grade": config.color_grade,
            "auto_zoom": zoom_enabled,
            "style_profile": active_style.name if active_style else None,
            "flow_clips_used": [str(p) for (p, _, _) in story_flow_clips],
            "hook_detection": hook_clip.model_dump() if hook_clip is not None else None,
            "caption_cues": len(caption_events),
            "source_video": str(video_path),
            "source_input": raw_source,
            "segments": [seg.model_dump() for seg in story.segments],
            "files": {
                "reel": reel_path.name,
                "srt": srt_path.name,
                "ass": ass_path.name,
            },
        }
        metadata_path = story_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        results.append(
            RenderedStoryResult(
                index=idx,
                title=story.title,
                folder=story_dir,
                video_path=reel_path,
                srt_path=srt_path,
                ass_path=ass_path,
                metadata_path=metadata_path,
                duration=story.total_duration,
                caption_count=len(caption_events),
            )
        )

    print(f"\nSaved {len(results)} vertical HD reels locally to: {output_dir}")

    if should_upload:
        next_step(
            f"Uploading {len(results)} finished reels to Google Drive folder "
            f"'{config.drive_folder_name}'...",
            0.90,
        )
        if drive_client is None:
            drive_client = GoogleDriveClient.from_oauth(
                credentials_path=config.drive_credentials_path,
                token_path=config.drive_token_path,
            )
        summary: DriveUploadSummary = drive_client.upload_reels(
            results=results,
            root_folder_name=config.drive_folder_name,
            make_public=config.drive_make_public,
        )
        by_index = {s.index: s for s in summary.stories}
        for res in results:
            uploaded = by_index.get(res.index)
            if uploaded:
                res.drive_reel_link = uploaded.reel_link
                res.drive_folder_link = uploaded.folder_link

        links_path = output_dir / "drive_links.json"
        links_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        print(f"      Saved Drive share links manifest -> {links_path.name}")
        print_share_links(summary)

    emit(1.0, f"Finished! Created {len(results)} vertical 9:16 HD reels.")
    return results
