"""CLI entrypoint for the Zero-Cost Concise Reel Maker (Whisper + Free AI + HyperFrames + rea-video + Flow + Drive)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from reel_maker.cost_guard import CostGuardError, assert_zero_cost_config
from reel_maker.doctor import run_doctor
from reel_maker.flow_clips import DEFAULT_FLOW_CLIPS_DIR, ensure_flow_clips_dir
from reel_maker.gdrive import DEFAULT_OUTPUT_FOLDER
from reel_maker.pipeline import FlowClipsPausedError, PipelineConfig, run_pipeline
from reel_maker.renderer import DEFAULT_VIDEO_BITRATE
from reel_maker.style_profile import (
    DEFAULT_STYLES_DIR,
    StyleProfileStore,
    analyze_reference_video,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reel-maker",
        description=(
            "100% Free / Zero-Cost AI Video Editor: local Whisper transcription, Free AI Brain "
            "(local Ollama or free-tier Gemini with usage guard), 3-5s viral hook detection, "
            "rea-video offline Style Copy, manual Google Flow B-roll (/flow_clips), "
            "HyperFrames (Apache 2.0) + Three.js + FFmpeg 1080p high-bitrate H.264 rendering, "
            "and free Google Drive API OAuth integration."
        ),
    )
    parser.add_argument(
        "video",
        nargs="*",
        default=[],
        help=(
            "One or more local video file paths OR Google Drive share links. "
            "Pass 1 video to extract 5-10 reels, or 2+ event clips to pick the best shots from each and form a cohesive reel."
        ),
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run the Zero-Cost Doctor / Health Check to verify every free tool and exit.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Root local output directory where one subfolder per story will be created (default: outputs).",
    )

    # Local Whisper options (100% free offline only)
    whisper_group = parser.add_argument_group("Local Whisper transcription (100% free, chunked for 1hr+ videos)")
    whisper_group.add_argument(
        "--whisper-model",
        default="base",
        help="Local Whisper model size (tiny, base, small, medium, large-v3; default: base).",
    )
    whisper_group.add_argument(
        "--whisper-backend",
        choices=["auto", "pywhispercpp", "faster-whisper", "openai-whisper"],
        default="auto",
        help="Local offline Whisper engine to use (default: auto; paid cloud APIs are blocked).",
    )
    whisper_group.add_argument(
        "--whisper-device",
        default="cpu",
        help="Inference device for local Whisper (cpu or cuda; default: cpu).",
    )
    whisper_group.add_argument(
        "--language",
        default=None,
        help="Optional ISO language code (e.g., en) to skip language auto-detection.",
    )
    whisper_group.add_argument(
        "--reuse-transcript",
        action="store_true",
        help="Reuse outputs/transcript.json if it already exists instead of re-transcribing.",
    )

    # Free AI Brain options (Cost Guard strictly refuses paid providers)
    llm_group = parser.add_argument_group("Free AI Brain (local Ollama -> free-tier Gemini -> offline local)")
    llm_group.add_argument(
        "--provider",
        default="auto",
        help=(
            "Free LLM provider: 'auto' prefers local Ollama if running, else free-tier Gemini "
            "(guarded by daily usage counter), else offline 'local' heuristics. Paid providers are blocked."
        ),
    )
    llm_group.add_argument(
        "--llm-model",
        default=None,
        help="Override model name (e.g. qwen2.5:1.5b for Ollama, gemini-4-hydrogen for free-tier Gemini).",
    )
    llm_group.add_argument(
        "--base-url",
        default=None,
        help="Optional localhost Ollama URL (e.g. http://127.0.0.1:11434; non-local endpoints are blocked).",
    )
    llm_group.add_argument(
        "--min-stories",
        type=int,
        default=5,
        help="Minimum number of distinct story angles to request (default: 5).",
    )
    llm_group.add_argument(
        "--max-stories",
        type=int,
        default=10,
        help="Maximum number of distinct story angles to generate (default: 10).",
    )
    llm_group.add_argument(
        "--max-duration",
        type=float,
        default=90.0,
        help="Hard maximum duration in seconds per reel (default: 90).",
    )

    # Rendering, Hooks, Motion Graphics & Captions
    render_group = parser.add_argument_group("HyperFrames (Apache 2.0) + Three.js + FFmpeg 1080p H.264 rendering")
    render_group.add_argument(
        "--renderer",
        choices=["auto", "hyperframes", "ffmpeg"],
        default="auto",
        help="Rendering engine: 'auto' uses HyperFrames + Three.js with clean FFmpeg fallback (default: auto).",
    )
    render_group.add_argument(
        "--crop-mode",
        choices=["center", "blur"],
        default="center",
        help="Framing mode: 'center' crops to fill; 'blur' keeps full frame over blurred backdrop.",
    )
    render_group.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Output frame rate (default: 30).",
    )
    render_group.add_argument(
        "--video-bitrate",
        default=DEFAULT_VIDEO_BITRATE,
        help=f"Target 1080p H.264 video bitrate (default: {DEFAULT_VIDEO_BITRATE}).",
    )
    render_group.add_argument(
        "--crf",
        type=int,
        default=None,
        help="Optional H.264 CRF quality override (only used when --video-bitrate is empty).",
    )
    render_group.add_argument(
        "--color-grade",
        default="none",
        help=(
            "Free FFmpeg color grading preset: none, cinematic_teal_orange, vibrant_social, "
            "warm_golden, moody_film, crisp_clean, bw_dramatic (default: none)."
        ),
    )
    render_group.add_argument(
        "--preset",
        default="medium",
        help="x264 encoding preset (ultrafast..veryslow; default: medium).",
    )
    render_group.add_argument(
        "--font",
        default="Arial",
        help="Font family name for captions (default: Arial).",
    )
    render_group.add_argument(
        "--font-size",
        type=int,
        default=74,
        help="Caption font size for 1080x1920 canvas (default: 74).",
    )
    render_group.add_argument(
        "--no-word-highlight",
        action="store_true",
        help="Disable active-word color highlighting in captions.",
    )
    render_group.add_argument(
        "--no-hook",
        action="store_true",
        help="Disable 3-5s transcript + audio-energy hook detection.",
    )
    render_group.add_argument(
        "--no-hook-sfx",
        action="store_true",
        help="Disable synthesized opening hook sound emphasis.",
    )
    render_group.add_argument(
        "--no-auto-zoom",
        action="store_true",
        help="Disable dynamic auto-zoom and cut framing changes every 3-5 seconds.",
    )

    # Style Copy (rea-video offline tools-only mode)
    style_group = parser.add_argument_group("Style Copy (rea-video offline tools-only -> reusable JSON profile)")
    style_group.add_argument(
        "--copy-style",
        default=None,
        help="Download & analyze a reference video URL/path via rea-video (offline) and save a style profile.",
    )
    style_group.add_argument(
        "--style-name",
        default="my-style",
        help="Name for the saved style profile when using --copy-style (e.g. 'my-youtube-style').",
    )
    style_group.add_argument(
        "--style",
        default=None,
        help="Apply a saved style profile by name (e.g. 'my-youtube-style') or path to JSON.",
    )
    style_group.add_argument(
        "--styles-dir",
        type=Path,
        default=DEFAULT_STYLES_DIR,
        help="Directory where reusable style profile JSON files are stored (default: styles).",
    )
    style_group.add_argument(
        "--list-styles",
        action="store_true",
        help="List all saved reusable style profiles and exit.",
    )

    # Manual Google Flow AI Clips (free daily credits, ZERO automation)
    flow_group = parser.add_argument_group("Manual Google Flow AI B-roll (/flow_clips — free daily credits, no automation)")
    flow_group.add_argument(
        "--flow-clips",
        action="store_true",
        help="Write ready-to-paste Google Flow prompts to /flow_clips/FLOW_PROMPTS.md, pause if missing, and splice dropped clips.",
    )
    flow_group.add_argument(
        "--flow-dir",
        type=Path,
        default=DEFAULT_FLOW_CLIPS_DIR,
        help="Directory for manual Google Flow prompts and downloaded clips (default: flow_clips).",
    )

    # Google Drive (Free Drive API v3 OAuth)
    drive_group = parser.add_argument_group("Google Drive integration (Free Drive API v3 + OAuth 2.0)")
    drive_group.add_argument(
        "--upload-drive",
        dest="upload_drive",
        action="store_true",
        default=None,
        help="Upload finished reels to Google Drive (enabled automatically when input is a Drive link).",
    )
    drive_group.add_argument(
        "--no-upload-drive",
        dest="upload_drive",
        action="store_false",
        help="Skip uploading finished reels to Google Drive even when input is a Drive link.",
    )
    drive_group.add_argument(
        "--drive-folder",
        default=DEFAULT_OUTPUT_FOLDER,
        help=f"Google Drive destination folder name (default: '{DEFAULT_OUTPUT_FOLDER}').",
    )
    drive_group.add_argument(
        "--gdrive-credentials",
        type=Path,
        default=None,
        help="Path to Google OAuth Desktop client secrets JSON (default: credentials.json).",
    )
    drive_group.add_argument(
        "--gdrive-token",
        type=Path,
        default=None,
        help="Path to cached Google OAuth token JSON (default: token.json).",
    )
    drive_group.add_argument(
        "--gdrive-private",
        action="store_true",
        help="Keep uploaded Drive files private instead of adding 'anyone with link' viewer access.",
    )
    drive_group.add_argument(
        "--download-dir",
        type=Path,
        default=Path("downloads"),
        help="Local folder where source videos downloaded from Google Drive are saved (default: downloads).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    ensure_flow_clips_dir(args.flow_dir)

    if args.doctor:
        report = run_doctor(Path(__file__).resolve().parent)
        print(report.format_text())
        return 0 if report.missing_count == 0 else 1

    # Startup Cost Guard check — refuses any paid service before doing any work.
    try:
        assert_zero_cost_config(
            llm_provider=args.provider,
            whisper_backend=args.whisper_backend,
            llm_base_url=args.base_url,
            renderer=args.renderer,
            rea_video_vlm=False,
        )
    except CostGuardError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1

    if args.list_styles:
        store = StyleProfileStore(args.styles_dir)
        profiles = store.list_profiles()
        if not profiles:
            print(f"No style profiles saved in {args.styles_dir}.")
        else:
            print(f"Saved style profiles in {args.styles_dir}:")
            for p in profiles:
                print(f"  - {p.describe()}")
        return 0

    if args.copy_style:
        try:
            print(f"Analyzing reference video style (offline tools-only): {args.copy_style} -> '{args.style_name}'...")
            profile, saved_path = analyze_reference_video(
                source=args.copy_style,
                profile_name=args.style_name,
                styles_dir=args.styles_dir,
                download_dir=args.download_dir / "references",
                llm_provider=args.provider,
                llm_model=args.llm_model,
                llm_base_url=args.base_url,
                drive_credentials_path=args.gdrive_credentials,
                drive_token_path=args.gdrive_token,
                save_profile=True,
            )
            print(f"Saved style profile: {saved_path}")
            print(f"  {profile.describe()}")
            if not args.video:
                return 0
            if not args.style:
                args.style = profile.name
        except Exception as exc:
            print(f"\nError analyzing reference style: {exc}", file=sys.stderr)
            return 1

    video_sources = [v.strip().strip('"').strip("'") for v in (args.video or []) if v.strip()]
    if not video_sources:
        try:
            raw_in = input("Paste local video file path(s) or Google Drive link(s): ").strip().strip('"').strip("'")
        except EOFError:
            raw_in = ""
        if not raw_in:
            parser.error("At least one local video path or Google Drive link is required.")
        video_sources = [raw_in]

    video_source = video_sources[0]

    if args.min_stories < 1 or args.max_stories < args.min_stories:
        parser.error("--min-stories must be >= 1 and <= --max-stories.")
    if args.max_duration <= 1.0:
        parser.error("--max-duration must be > 1.0 seconds.")

    config = PipelineConfig(
        video_path=video_source,
        video_paths=video_sources if len(video_sources) >= 2 else None,
        output_dir=args.output_dir,
        whisper_model=args.whisper_model,
        whisper_backend=args.whisper_backend,
        whisper_device=args.whisper_device,
        language=args.language,
        llm_provider=args.provider,
        llm_model=args.llm_model,
        llm_base_url=args.base_url,
        min_stories=args.min_stories,
        max_stories=args.max_stories,
        max_duration=args.max_duration,
        crop_mode=args.crop_mode,
        fps=args.fps,
        crf=args.crf,
        preset=args.preset,
        video_bitrate=args.video_bitrate,
        font_name=args.font,
        font_size=args.font_size,
        highlight_active_word=not args.no_word_highlight,
        enable_hook_detection=not args.no_hook,
        enable_hook_zoom=not args.no_hook,
        enable_hook_sfx=not args.no_hook_sfx,
        enable_auto_zoom=not args.no_auto_zoom,
        color_grade=args.color_grade,
        style_profile=args.style,
        styles_dir=args.styles_dir,
        renderer=args.renderer,
        use_flow_clips=args.flow_clips,
        flow_clips_dir=args.flow_dir,
        pause_for_missing_flow_clips=True,
        reuse_transcript=args.reuse_transcript,
        upload_to_drive=args.upload_drive,
        drive_folder_name=args.drive_folder,
        drive_credentials_path=args.gdrive_credentials,
        drive_token_path=args.gdrive_token,
        drive_make_public=not args.gdrive_private,
        download_dir=args.download_dir,
    )

    try:
        run_pipeline(config)
        return 0
    except FlowClipsPausedError as paused:
        print(f"\n[PAUSED FOR MANUAL GOOGLE FLOW CLIPS]\n{paused}")
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
