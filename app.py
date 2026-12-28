"""Streamlit web interface with typed + Whisper voice chat, live progress, and reel gallery."""

from __future__ import annotations

import gc
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st
from dotenv import load_dotenv

from reel_maker.agent import EditSettings, ReelEditorAgent, RunHistoryStore
from reel_maker.color_grade import COLOR_GRADE_KEYS, COLOR_GRADE_PRESETS
from reel_maker.cost_guard import FreeTierUsageTracker, assert_zero_cost_config
from reel_maker.doctor import run_doctor
from reel_maker.flow_clips import (
    DEFAULT_FLOW_CLIPS_DIR,
    ensure_flow_clips_dir,
    load_flow_manifest,
)
from reel_maker.gdrive import DEFAULT_OUTPUT_FOLDER, is_drive_folder_url, is_drive_url
from reel_maker.style_profile import analyze_reference_video, normalize_profile_name
from reel_maker.transcribe import transcribe_audio

load_dotenv()

# Mirror Streamlit Community Cloud secrets (st.secrets) into env vars safely when running in the cloud.
try:
    import os as _env_os

    for _sec_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_DRIVE_TOKEN_JSON", "GOOGLE_DRIVE_CREDENTIALS_JSON"):
        if _sec_key not in _env_os.environ and _sec_key in st.secrets:
            _env_os.environ[_sec_key] = str(st.secrets[_sec_key])
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = REPO_ROOT / "outputs"
PROJECTS_DIR = OUTPUTS_DIR / "projects"
UPLOADS_DIR = REPO_ROOT / "uploads"
DOWNLOADS_DIR = REPO_ROOT / "downloads"
SAMPLES_DIR = REPO_ROOT / "samples"
STYLES_DIR = REPO_ROOT / "styles"
FLOW_DIR = ensure_flow_clips_dir(REPO_ROOT / DEFAULT_FLOW_CLIPS_DIR)
MAX_EVENT_CLIPS = 20

st.set_page_config(
    page_title="Concise Reel Maker — AI Video Editor",
    page_icon="🎬",
    layout="wide",
)


def _new_project_id() -> str:
    return datetime.now().strftime("project_%Y%m%d_%H%M%S")


def _welcome_messages() -> List[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": (
                "Welcome to your **New Project**! Mark 1 or multiple videos above (or paste Google Drive links), "
                "pick a **Color Grading Look** if you want, then **type** or **record your voice**.\n\n"
                "Try:\n"
                "- *\"Combine best shots from these clips into a 45 second reel with cinematic teal and orange color grading\"*\n"
                "- *\"Make 5 reels from this video with warm golden hour look\"*\n"
                "- *\"Edit this video like the previous one\"*"
            ),
        }
    ]


def _list_saved_projects() -> List[tuple[str, Path]]:
    """Return saved project folders newest-first so users can revisit older reels anytime."""
    projects: List[tuple[str, Path]] = []
    if PROJECTS_DIR.is_dir():
        for p in sorted((d for d in PROJECTS_DIR.iterdir() if d.is_dir()), reverse=True):
            if any(p.glob("*/reel.mp4")):
                projects.append((p.name, p))
    if OUTPUTS_DIR.is_dir() and any(OUTPUTS_DIR.glob("*/reel.mp4")):
        projects.append(("legacy_outputs", OUTPUTS_DIR))
    return projects


def _start_new_project(clear_temp_uploads: bool = False) -> None:
    """Reset the workspace cleanly to a fresh empty project and reset all file upload widgets."""
    st.session_state.current_project_id = _new_project_id()
    st.session_state.current_project_dir = str(PROJECTS_DIR / st.session_state.current_project_id)
    st.session_state.active_videos = []
    st.session_state.active_video = ""
    st.session_state.latest_reels = []
    st.session_state.uploaded_batch_sig = ""
    st.session_state.pending_prompt = None
    st.session_state.uploader_nonce = int(st.session_state.get("uploader_nonce", 0)) + 1
    st.session_state.messages = _welcome_messages()
    if clear_temp_uploads and UPLOADS_DIR.is_dir():
        for f in UPLOADS_DIR.iterdir():
            if f.is_file():
                try:
                    f.unlink()
                except Exception:
                    pass


def _init_state() -> None:
    if "current_project_id" not in st.session_state:
        st.session_state.current_project_id = _new_project_id()
    if "current_project_dir" not in st.session_state:
        st.session_state.current_project_dir = str(PROJECTS_DIR / st.session_state.current_project_id)
    if "uploader_nonce" not in st.session_state:
        st.session_state.uploader_nonce = 0
    if "messages" not in st.session_state:
        st.session_state.messages = _welcome_messages()
    # Always start on a clean New Project when opening/refreshing so old clips never block new uploads.
    if "active_videos" not in st.session_state:
        st.session_state.active_videos = []
    if "active_video" not in st.session_state:
        st.session_state.active_video = ""
    if "processed_audio_hashes" not in st.session_state:
        st.session_state.processed_audio_hashes = set()
    if "uploaded_batch_sig" not in st.session_state:
        st.session_state.uploaded_batch_sig = ""
    if "latest_reels" not in st.session_state:
        st.session_state.latest_reels = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "color_grade" not in st.session_state:
        st.session_state.color_grade = "none"


def _discover_local_videos() -> List[Path]:
    exts = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    found: List[Path] = []
    for folder in (SAMPLES_DIR, UPLOADS_DIR, DOWNLOADS_DIR):
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    found.append(p)
    return found


def _load_existing_reels(output_dir: Path) -> List[dict[str, Any]]:
    """Load any previously rendered reels from outputs/ so the gallery stays populated."""
    if not output_dir.is_dir():
        return []
    reels: List[dict[str, Any]] = []
    for sub in sorted(p for p in output_dir.iterdir() if p.is_dir()):
        video_file = sub / "reel.mp4"
        if not video_file.is_file():
            continue
        meta_file = sub / "metadata.json"
        srt_file = sub / "captions.srt"
        meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        gdrive_info = meta.get("google_drive") or {}
        hook_info = meta.get("hook_detection") or {}
        reels.append(
            {
                "index": meta.get("index", len(reels) + 1),
                "title": meta.get("title", sub.name),
                "hook": meta.get("hook", ""),
                "hook_banner": hook_info.get("bold_caption", ""),
                "hook_energy": hook_info.get("audio_energy_score"),
                "summary": meta.get("summary", ""),
                "duration": meta.get("total_duration_seconds", meta.get("duration_seconds", 0.0)),
                "caption_cues": meta.get("caption_cues", 0),
                "crop_mode": meta.get("crop_mode", "center"),
                "color_grade": meta.get("color_grade", "none"),
                "video_bitrate": meta.get("video_bitrate", "12M"),
                "source_clips": meta.get("source_clips", []),
                "video_path": str(video_file),
                "srt_path": str(srt_file) if srt_file.is_file() else None,
                "drive_reel_link": gdrive_info.get("reel_link"),
                "drive_folder_link": gdrive_info.get("folder_link"),
            }
        )
    return reels


def _render_reel_gallery(reels: List[dict[str, Any]], key_prefix: str = "gallery") -> None:
    if not reels:
        return
    cols_per_row = 3
    for row_start in range(0, len(reels), cols_per_row):
        row = reels[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, reel in zip(cols, row):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{reel['index']:02d}. {reel['title']}**")
                    grade_key = reel.get("color_grade", "none") or "none"
                    grade_badge = (
                        f"  •  🎨 {COLOR_GRADE_PRESETS[grade_key].label}"
                        if grade_key in COLOR_GRADE_PRESETS and grade_key != "none"
                        else ""
                    )
                    st.caption(
                        f"{reel.get('duration', 0):.1f}s  •  1080p H.264 ({reel.get('video_bitrate', '12M')})  •  "
                        f"{reel.get('crop_mode', 'center')}  •  {reel.get('caption_cues', 0)} captions{grade_badge}"
                    )
                    if reel.get("hook_banner"):
                        energy = reel.get("hook_energy")
                        energy_txt = f" ({int(energy * 100)}% energy)" if isinstance(energy, (int, float)) else ""
                        st.markdown(f"⚡ **Hook:** `{reel['hook_banner']}`{energy_txt}")
                    video_path = Path(reel["video_path"])
                    if video_path.is_file():
                        st.video(str(video_path))
                    if reel.get("hook"):
                        st.caption(f"Hook: *{reel['hook']}*")
                    if reel.get("source_clips"):
                        with st.expander(f"🎞️ Best shots picked ({len(reel['source_clips'])} cuts)"):
                            for sc in reel["source_clips"]:
                                st.caption(
                                    f"• **{sc['clip_name']}** `{sc['start']:.1f}s–{sc['end']:.1f}s` "
                                    f"({sc.get('reason', 'best shot')})"
                                )
                    if reel.get("drive_reel_link"):
                        st.markdown(f"[Open Reel on Google Drive]({reel['drive_reel_link']})")
                    dl_col1, dl_col2 = st.columns(2)
                    if video_path.is_file():
                        with dl_col1:
                            st.download_button(
                                "Download MP4",
                                data=video_path.read_bytes(),
                                file_name=f"{video_path.parent.name}.mp4",
                                mime="video/mp4",
                                key=f"{key_prefix}_mp4_{reel['index']}_{video_path.parent.name}",
                                use_container_width=True,
                            )
                    srt_path_str = reel.get("srt_path")
                    if srt_path_str and Path(srt_path_str).is_file():
                        with dl_col2:
                            st.download_button(
                                "Captions .SRT",
                                data=Path(srt_path_str).read_bytes(),
                                file_name=f"{video_path.parent.name}.srt",
                                mime="text/plain",
                                key=f"{key_prefix}_srt_{reel['index']}_{video_path.parent.name}",
                                use_container_width=True,
                            )


def _project_clips_dir() -> Path:
    d = Path(st.session_state.current_project_dir) / "_clips"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_uploaded_video(uploaded_file, dest_dir: Optional[Path] = None) -> Path:
    """Stream-save an uploaded clip in 2 MB chunks directly to disk to prevent RAM spikes & mobile disconnects."""
    target_dir = dest_dir or _project_clips_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_name = Path(getattr(uploaded_file, "name", "clip.mp4") or "clip.mp4").name
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_name).strip(". ") or "clip.mp4"
    target = target_dir / safe_name
    # Avoid overwriting a different clip with the same filename
    if target.exists():
        stem, suf = target.stem, target.suffix or ".mp4"
        idx = 2
        while (target_dir / f"{stem}_{idx}{suf}").exists():
            idx += 1
        target = target_dir / f"{stem}_{idx}{suf}"

    uploaded_file.seek(0)
    with target.open("wb") as fh:
        while True:
            chunk = uploaded_file.read(2 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    return target


def _set_active_videos(paths: List[str]) -> None:
    cleaned = list(dict.fromkeys(str(p).strip() for p in paths if str(p).strip()))[:MAX_EVENT_CLIPS]
    st.session_state.active_videos = cleaned
    st.session_state.active_video = cleaned[0] if cleaned else ""


def _add_active_videos(paths: List[str]) -> int:
    existing = list(st.session_state.active_videos)
    # Replace default bundled sample clip once the user selects their own real videos.
    sample = str(SAMPLES_DIR / "sample_talk.mp4")
    if existing == [sample] and any(str(p) != sample for p in paths):
        existing = []
    before = len(existing)
    _set_active_videos(existing + [str(p) for p in paths])
    return len(st.session_state.active_videos) - before


def main() -> None:
    _init_state()
    assert_zero_cost_config(llm_provider="auto", whisper_backend="auto", renderer="auto")
    active_output_dir = Path(st.session_state.current_project_dir)
    agent = ReelEditorAgent(
        history_store=RunHistoryStore(OUTPUTS_DIR / "run_history.json"),
        output_root=active_output_dir,
        download_dir=DOWNLOADS_DIR,
        styles_dir=STYLES_DIR,
        flow_clips_dir=FLOW_DIR,
    )
    previous_run = agent.history.get_latest()
    saved_styles = agent.styles.list_names()
    latest_style = agent.styles.get_latest()
    usage_status = FreeTierUsageTracker().get_status()
    nonce = st.session_state.uploader_nonce

    # --- Sidebar: Projects, Video Source, Defaults & Previous Run Memory ---
    with st.sidebar:
        st.header("📁 Projects")
        if st.button("➕ Start New Project", use_container_width=True, type="primary", key="sb_new_project"):
            _start_new_project(clear_temp_uploads=True)
            st.rerun()

        saved_projects = _list_saved_projects()
        if saved_projects:
            with st.expander(f"📂 Open Previous Project ({len(saved_projects)})"):
                proj_names = [name for name, _ in saved_projects]
                chosen_proj = st.selectbox("Select saved project", options=proj_names, key="proj_selector")
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    if st.button("Open", use_container_width=True, key="open_proj_btn"):
                        proj_map = dict(saved_projects)
                        target_dir = proj_map[chosen_proj]
                        st.session_state.current_project_id = chosen_proj
                        st.session_state.current_project_dir = str(target_dir)
                        st.session_state.latest_reels = _load_existing_reels(target_dir)
                        st.rerun()
                with p_col2:
                    if st.button("🧹 Clean Old", use_container_width=True, key="clean_proj_btn"):
                        if PROJECTS_DIR.is_dir():
                            for d in PROJECTS_DIR.iterdir():
                                if d.is_dir() and str(d) != st.session_state.current_project_dir:
                                    shutil.rmtree(d, ignore_errors=True)
                        st.success("Cleaned old projects!")
                        st.rerun()

        st.divider()
        st.header("Video Source(s)")

        uploaded_sidebar = st.file_uploader(
            f"Add clips (up to {MAX_EVENT_CLIPS} total — auto-saved to queue)",
            type=["mp4", "mov", "mkv", "webm", "avi", "m4v"],
            accept_multiple_files=True,
            key=f"sidebar_video_uploader_{nonce}",
        )
        if uploaded_sidebar:
            remaining = max(0, MAX_EVENT_CLIPS - len(st.session_state.active_videos))
            if remaining > 0:
                saved_paths = [str(_save_uploaded_video(f)) for f in uploaded_sidebar[:remaining]]
                _add_active_videos(saved_paths)
            # Flush uploader widget immediately so Streamlit frees upload RAM (prevents mobile 'Connecting...' drops!)
            st.session_state.uploader_nonce = nonce + 1
            gc.collect()
            st.rerun()

        source_input = st.text_area(
            "Or paste Google Drive link(s) / local paths (one per line)",
            value="\n".join(st.session_state.active_videos),
            height=80,
            placeholder="https://drive.google.com/file/d/... (one per line for multi-clip event reels)",
        ).strip()
        if source_input:
            parsed_lines = [ln.strip().strip('"').strip("'") for ln in source_input.splitlines() if ln.strip()]
            if parsed_lines and parsed_lines != st.session_state.active_videos:
                _set_active_videos(parsed_lines)

        local_videos = _discover_local_videos()
        if local_videos:
            label_to_path = {str(p.relative_to(REPO_ROOT)): str(p.resolve()) for p in local_videos}
            picked_local = st.multiselect(
                "Quick-mark multiple local videos",
                options=list(label_to_path.keys()),
                default=[],
                help="Select 2 or more clips to pick the best shots from each and combine into a reel.",
            )
            if picked_local and st.button("Use Marked Local Videos", use_container_width=True):
                _set_active_videos([label_to_path[lbl] for lbl in picked_local])
                st.rerun()

        st.divider()
        st.header("Default Settings (100% Free)")

        st.success(
            f"🛡️ Cost Guard ON — Free Gemini quota: "
            f"{usage_status['gemini_requests_today']}/{usage_status['gemini_daily_limit']} today"
        )

        llm_provider = st.selectbox(
            "Free AI Brain",
            options=["auto", "ollama", "gemini", "local"],
            index=0,
            help="'auto' picks local Ollama if running, else free-tier Gemini (with quota guard), else offline local.",
        )
        renderer_choice = st.selectbox(
            "Renderer (Open Source)",
            options=["auto", "hyperframes", "ffmpeg"],
            index=0,
            help="HyperFrames (Apache 2.0) + Three.js 3D motion graphics with clean FFmpeg 1080p fallback.",
        )
        whisper_model = st.selectbox(
            "Local Whisper Model (Video & Voice)",
            options=["tiny", "base", "small", "medium"],
            index=0,
        )
        crop_mode = st.selectbox("Default Framing", options=["center", "blur"], index=0)
        max_duration = st.slider("Default Max Duration (sec)", 15, 90, 90, step=5)
        highlight_words = st.checkbox("Active-word yellow caption highlight", value=True)
        enable_hook = st.checkbox("3–5s Viral Hook Detection (Zoom + Bold Caption + SFX)", value=True)
        enable_auto_zoom = st.checkbox("Auto-Zoom / Cut Changes Every 3–5s", value=True)
        use_flow_clips = st.checkbox(
            "Manual Google Flow AI B-Roll (/flow_clips)",
            value=False,
            help="Writes ready-to-paste prompts to flow_clips/FLOW_PROMPTS.md and pauses until you drop clips in /flow_clips.",
        )
        video_bitrate = st.selectbox(
            "1080p H.264 Export Bitrate",
            options=["12M", "16M", "20M", "8M"],
            index=0,
        )
        upload_drive_default = st.checkbox(
            "Upload finished reels to Google Drive ('Reels Output')",
            value=False,
            help="Free Drive API v3 OAuth (automatically enabled when input is a Drive link).",
        )
        drive_folder_name = st.text_input("Drive Output Folder", value=DEFAULT_OUTPUT_FOLDER)

        with st.expander("🩺 Doctor / Free Tools Health Check"):
            if st.button("Run Doctor Check", use_container_width=True):
                doc = run_doctor(REPO_ROOT)
                st.code(doc.format_text(), language="text")

        with st.expander("📱 Phone Home-Screen Shortcut (QR)"):
            import os as _os
            import socket as _socket

            space_host = _os.environ.get("SPACE_HOST", "").strip()
            if space_host:
                phone_url = f"https://{space_host}"
                st.success("Running in Free Cloud (works with laptop OFF!)")
            else:
                try:
                    _s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
                    _s.connect(("8.8.8.8", 80))
                    _ip = _s.getsockname()[0]
                    _s.close()
                except Exception:
                    _ip = "localhost"
                phone_url = f"http://{_ip}:8501"
                st.info("Local Wi-Fi mode. Run `deploy_to_phone_cloud.bat` to use with laptop OFF.")
            st.code(phone_url, language="text")
            try:
                import io as _io
                import qrcode as _qrcode

                _buf = _io.BytesIO()
                _qrcode.make(phone_url).save(_buf, format="PNG")
                st.image(_buf.getvalue(), caption="Scan with Samsung Galaxy A56 camera -> Chrome -> Add to Home screen")
            except Exception:
                pass

        st.divider()
        st.header("🎨 Style Copy")
        selected_style_option = st.selectbox(
            "Active Style Profile",
            options=["(None — use default settings)"] + saved_styles,
            index=0,
            help="Pick a saved style profile to apply, or say 'edit this video like the previous one' in chat.",
        )
        selected_style_name = (
            None if selected_style_option == "(None — use default settings)" else selected_style_option
        )
        with st.expander("Copy Style From a Reference Video"):
            ref_link = st.text_input(
                "Reference video link or local path",
                placeholder="YouTube / TikTok / Drive / direct MP4 link",
                key="ref_style_link",
            ).strip()
            ref_name = st.text_input(
                "Save style profile as",
                value="my-youtube-style",
                key="ref_style_name",
            ).strip()
            if st.button("Analyze & Save Style", use_container_width=True):
                if not ref_link:
                    st.warning("Paste a reference video link or local path first.")
                else:
                    with st.spinner(f"Analyzing reference video style for '{ref_name}'..."):
                        try:
                            prof, saved_json = analyze_reference_video(
                                source=ref_link,
                                profile_name=normalize_profile_name(ref_name or "custom-style"),
                                styles_dir=STYLES_DIR,
                                download_dir=DOWNLOADS_DIR / "references",
                                llm_provider=llm_provider,
                                save_profile=True,
                            )
                            st.success(f"Saved `{prof.name}` -> `{saved_json.name if saved_json else ''}`")
                            st.caption(prof.describe())
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Style analysis failed: {exc}")

        st.divider()
        st.header("Previous Edit Memory")
        if latest_style is not None:
            st.info(f"Latest style profile: **`{latest_style.name}`**")
            st.caption(latest_style.describe())
        if previous_run is not None:
            st.success(f"Last edited: **{Path(previous_run.source_video).name}**")
            st.caption(previous_run.settings.describe())
            st.caption(f"Last instruction: *\"{previous_run.user_instruction}\"*")
        elif latest_style is None:
            st.info("No previous edit or style profile yet. Copy a style or run an edit to enable *\"edit like the previous one\"*.")

    # --- Main Area ---
    hdr_col, btn_col = st.columns([3.6, 1.4])
    with hdr_col:
        st.title("🎬 Concise Reel Maker")
    with btn_col:
        st.write("")
        if st.button("➕ New Project", use_container_width=True, type="primary", key="main_new_project"):
            _start_new_project(clear_temp_uploads=True)
            st.rerun()

    st.caption(f"Current workspace: `{st.session_state.current_project_id}`")

    # Mobile-friendly disk-backed 20-clip uploader (auto-flushes RAM after each batch so mobile uploads never crash!)
    queued_count = len(st.session_state.active_videos)
    slots_left = max(0, MAX_EVENT_CLIPS - queued_count)
    uploader_label = (
        f"📤 Add Videos to Clip Queue ({queued_count}/{MAX_EVENT_CLIPS} Ready — Tap to Add More)"
        if queued_count > 0
        else f"📤 Mark 1 to {MAX_EVENT_CLIPS} Event Videos (or Paste a Google Drive Folder Link)"
    )
    with st.expander(uploader_label, expanded=(queued_count < MAX_EVENT_CLIPS)):
        if slots_left > 0:
            st.caption(
                f"📱 **Phone Tip:** You can add up to **{MAX_EVENT_CLIPS} clips** cleanly! On mobile data/Wi-Fi, "
                "selecting **2–4 clips at a time** is fastest — each batch saves straight to your green clip queue "
                "and clears memory automatically so nothing cancels or gets lost."
            )
            main_uploaded = st.file_uploader(
                f"Tap Browse files to add clip(s) ({slots_left} slot(s) remaining)",
                type=["mp4", "mov", "mkv", "webm", "avi", "m4v"],
                accept_multiple_files=True,
                key=f"main_video_uploader_{nonce}",
                help="Each uploaded batch saves immediately to disk and frees memory so you can smoothly build a queue of up to 20 clips.",
            )
            if main_uploaded:
                with st.spinner(f"Saving {min(len(main_uploaded), slots_left)} clip(s) to project queue..."):
                    saved_paths = [str(_save_uploaded_video(f)) for f in main_uploaded[:slots_left]]
                    _add_active_videos(saved_paths)
                # Flush uploader RAM immediately & show GREEN ready queue!
                st.session_state.uploader_nonce = nonce + 1
                gc.collect()
                st.rerun()
        else:
            st.info(f"Maximum of {MAX_EVENT_CLIPS} clips reached for this project. Remove a clip below or tap **➕ New Project**.")

        main_links = st.text_area(
            "Or paste a Google Drive FOLDER link (loads up to 20 clips fast!) or video links (one per line)",
            value="",
            height=68,
            placeholder="https://drive.google.com/drive/folders/... OR https://drive.google.com/file/d/...",
            key=f"main_video_link_{nonce}",
        ).strip()
        if main_links and st.button("Add Pasted Drive Link(s)", use_container_width=True):
            lines = [ln.strip().strip('"').strip("'") for ln in main_links.splitlines() if ln.strip()]
            _add_active_videos(lines)
            st.session_state.uploader_nonce = nonce + 1
            st.rerun()

    # Color Grading selector right on the main screen (100% free FFmpeg cinematic looks)
    grade_col, desc_col = st.columns([2.2, 2.8])
    with grade_col:
        selected_color_grade = st.selectbox(
            "🎨 Color Grading Look",
            options=COLOR_GRADE_KEYS,
            index=COLOR_GRADE_KEYS.index(st.session_state.color_grade)
            if st.session_state.color_grade in COLOR_GRADE_KEYS
            else 0,
            format_func=lambda k: COLOR_GRADE_PRESETS[k].label,
            key="main_color_grade_select",
        )
        st.session_state.color_grade = selected_color_grade
    with desc_col:
        st.write("")
        st.caption(f"✨ {COLOR_GRADE_PRESETS[selected_color_grade].description}")

    active_videos: List[str] = list(st.session_state.active_videos)
    if active_videos:
        info_col, clr_col = st.columns([4.2, 1.0])
        has_folder = any(is_drive_folder_url(v) for v in active_videos)
        with info_col:
            if len(active_videos) >= 2 or has_folder:
                mode_title = (
                    f"✅ **Multi-Clip Event Mode Ready ({len(active_videos)}/{MAX_EVENT_CLIPS} clips queued)**"
                    if not has_folder
                    else "✅ **Google Drive Event Folder Ready (loads up to 20 clips automatically!)**"
                )
                st.success(
                    f"{mode_title}\n\n"
                    "Tap a quick button below, or type/speak your edit instruction (you can also keep adding more clips above up to 20)."
                )
            else:
                v0 = active_videos[0]
                badge = "Google Drive Link" if is_drive_url(v0) else Path(v0).name
                st.success(
                    f"✅ **1/{MAX_EVENT_CLIPS} clip ready:** `{badge}` — add more clips above to combine multiple scenes, or give your edit instruction below!"
                )
        with clr_col:
            if st.button("🗑️ Clear All", use_container_width=True):
                _set_active_videos([])
                st.session_state.uploaded_batch_sig = ""
                st.session_state.uploader_nonce = int(st.session_state.get("uploader_nonce", 0)) + 1
                st.rerun()

        # Compact queue list with per-clip size and individual remove button
        with st.expander(f"📋 View / Manage Queued Clips ({len(active_videos)}/{MAX_EVENT_CLIPS})", expanded=False):
            for idx_v, v_path in enumerate(active_videos):
                c1, c2 = st.columns([5.0, 1.0])
                with c1:
                    if is_drive_folder_url(v_path):
                        st.markdown(f"**{idx_v + 1}.** 📁 Google Drive Folder (`up to 20 clips`)")
                    elif is_drive_url(v_path):
                        st.markdown(f"**{idx_v + 1}.** ☁️ Google Drive Video")
                    else:
                        vp = Path(v_path)
                        mb = f" ({vp.stat().st_size / (1024 * 1024):.1f} MB)" if vp.is_file() else ""
                        st.markdown(f"**{idx_v + 1}.** 🎬 `{vp.name}`{mb}")
                with c2:
                    if st.button("❌", key=f"rm_clip_{idx_v}_{nonce}", help="Remove this clip"):
                        updated = [v for j, v in enumerate(active_videos) if j != idx_v]
                        _set_active_videos(updated)
                        st.rerun()
    else:
        st.warning(f"No clips queued yet — add 1 to {MAX_EVENT_CLIPS} videos above (or paste a Google Drive folder link).")
        # If mobile browser reconnected after saving clips to disk, offer 1-tap restore!
        if PROJECTS_DIR.is_dir():
            recent_clip_dirs = sorted(
                (d / "_clips" for d in PROJECTS_DIR.iterdir() if d.is_dir() and (d / "_clips").is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for cdir in recent_clip_dirs[:1]:
                saved_on_disk = sorted(
                    p for p in cdir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
                )
                if saved_on_disk:
                    if st.button(
                        f"♻️ Restore {len(saved_on_disk)} clip(s) from interrupted upload ({cdir.parent.name})",
                        use_container_width=True,
                        key="restore_interrupted_clips",
                    ):
                        st.session_state.current_project_id = cdir.parent.name
                        st.session_state.current_project_dir = str(cdir.parent)
                        _set_active_videos([str(p) for p in saved_on_disk])
                        st.rerun()

    # Manual Google Flow AI B-roll drop zone (free daily credits, ZERO automation)
    existing_flow = load_flow_manifest(FLOW_DIR)
    if existing_flow is not None and existing_flow.requests:
        pending_n = len(existing_flow.pending_requests)
        label = (
            f"🎞️ Google Flow AI B-Roll ({len(existing_flow.requests) - pending_n}/{len(existing_flow.requests)} clips ready in /flow_clips)"
        )
        with st.expander(label, expanded=(pending_n > 0)):
            st.caption(
                f"Generate clips manually in **Google Flow** (free daily credits) using the prompts in "
                f"`flow_clips/FLOW_PROMPTS.md`, then drop or upload the `.mp4` files below."
            )
            flow_uploads = st.file_uploader(
                "Drop downloaded Google Flow clips into /flow_clips",
                type=["mp4", "mov", "webm", "mkv"],
                accept_multiple_files=True,
                key="flow_clips_uploader",
            )
            if flow_uploads:
                for fu in flow_uploads:
                    (FLOW_DIR / fu.name).write_bytes(fu.getbuffer())
                st.success(f"Saved {len(flow_uploads)} clip(s) to `/flow_clips`!")
                st.rerun()
            for r in existing_flow.requests:
                status_icon = "✅" if r.matched_local_path else "⏳"
                st.markdown(
                    f"{status_icon} **`{r.expected_filename}`** ({r.duration_seconds:.0f}s, {r.aspect_ratio} @ {r.insert_at_seconds:.1f}s)"
                )
                st.code(r.flow_prompt, language="text")
            if pending_n == 0 and st.button("▶️ Resume Edit With Flow Clips", use_container_width=True):
                st.session_state.pending_prompt = "resume edit with flow clips"

    # Quick-start prompt chips (adapt dynamically when multiple event clips are marked!)
    quick_cols = st.columns(4)
    if len(active_videos) >= 2:
        quick_prompts = [
            f"Combine best shots from these {len(active_videos)} clips into 1 reel",
            "Make a 45 second highlight reel with blurred background",
            "Make 2 different event reels from these clips",
            "Edit these clips like the previous one",
        ]
    else:
        quick_prompts = [
            "Make 5 reels from this video",
            "Make 5 reels under 45s with blur background",
            "Edit this video like the previous one",
            "What settings did we use last time?",
        ]
    for col, q_text in zip(quick_cols, quick_prompts):
        with col:
            if st.button(q_text, use_container_width=True):
                st.session_state.pending_prompt = q_text

    # Chat history
    for msg_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("reels"):
                _render_reel_gallery(msg["reels"], key_prefix=f"msg_{msg_idx}")

    # Voice input + Text chat box
    voice_col, hint_col = st.columns([1.4, 2.6])
    with voice_col:
        recorded_audio = st.audio_input("🎤 Record voice instruction (transcribed with Whisper)")
    with hint_col:
        st.caption(
            "Speak naturally (e.g., *\"Make 5 reels from this video\"* or "
            "*\"Edit this video like the previous one\"*). Your voice is transcribed with "
            "Whisper and handled identically to typed chat messages."
        )

    typed_prompt = st.chat_input(
        "Type an instruction or paste a Google Drive link (e.g. 'Make 5 reels from this video')..."
    )

    instruction_text: Optional[str] = None
    input_source_label: Optional[str] = None

    if typed_prompt and typed_prompt.strip():
        instruction_text = typed_prompt.strip()
        input_source_label = "typed"
    elif st.session_state.pending_prompt:
        instruction_text = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        input_source_label = "typed"
    elif recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_hash = hashlib.sha256(audio_bytes).hexdigest()
        if audio_bytes and audio_hash not in st.session_state.processed_audio_hashes:
            st.session_state.processed_audio_hashes.add(audio_hash)
            with st.spinner("Transcribing your voice instruction with Whisper..."):
                try:
                    transcribed = transcribe_audio(
                        audio_bytes,
                        model_size=whisper_model,
                        filename_hint=getattr(recorded_audio, "name", "voice_note.wav") or "voice_note.wav",
                    )
                except Exception as exc:
                    st.error(f"Could not transcribe voice recording: {exc}")
                    transcribed = ""
            if transcribed:
                instruction_text = transcribed
                input_source_label = "voice"
            else:
                st.warning("No speech detected in the voice recording. Please try again.")

    if instruction_text:
        display_user_msg = (
            f"🎤 *(Voice transcribed)* {instruction_text}"
            if input_source_label == "voice"
            else instruction_text
        )
        st.session_state.messages.append({"role": "user", "content": display_user_msg})
        with st.chat_message("user"):
            st.markdown(display_user_msg)

        base_settings = EditSettings(
            min_stories=5,
            max_stories=10,
            max_duration=float(max_duration),
            crop_mode=crop_mode,
            highlight_active_word=highlight_words,
            enable_hook_detection=enable_hook,
            enable_hook_zoom=enable_hook,
            enable_hook_sfx=enable_hook,
            enable_auto_zoom=enable_auto_zoom,
            color_grade=selected_color_grade,
            renderer=renderer_choice,
            use_flow_clips=use_flow_clips,
            video_bitrate=video_bitrate,
            style_profile_name=selected_style_name,
            whisper_model=whisper_model,
            llm_provider=llm_provider,
            upload_to_drive=True if upload_drive_default else None,
            drive_folder_name=drive_folder_name.strip() or DEFAULT_OUTPUT_FOLDER,
        )

        with st.chat_message("assistant"):
            progress_bar = st.progress(0.0, text="Understanding your instruction...")
            status_box = st.status("Working on your request...", expanded=True)
            log_lines: List[str] = []

            def on_progress(pct: float, message: str) -> None:
                progress_bar.progress(pct, text=message)
                log_lines.append(message)
                status_box.write(message)

            try:
                response = agent.handle_instruction(
                    instruction=instruction_text,
                    active_video=st.session_state.active_video or None,
                    active_videos=st.session_state.active_videos or None,
                    base_settings=base_settings,
                    chat_history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ],
                    progress_callback=on_progress,
                )
                if response.ran_pipeline:
                    progress_bar.progress(1.0, text="All reels rendered!")
                    status_box.update(
                        label=f"Completed — {len(response.results)} reels ready!",
                        state="complete",
                        expanded=False,
                    )
                else:
                    progress_bar.empty()
                    status_box.update(label="Ready", state="complete", expanded=False)

                st.markdown(response.reply)

                rendered_cards: List[dict[str, Any]] = []
                if response.ran_pipeline:
                    # Update active video if user pasted a Drive link or path directly in chat.
                    if response.decision and response.decision.video_source:
                        st.session_state.active_video = response.decision.video_source

                    for item in response.results:
                        meta: dict[str, Any] = {}
                        if item.metadata_path.is_file():
                            try:
                                meta = json.loads(item.metadata_path.read_text(encoding="utf-8"))
                            except Exception:
                                meta = {}
                        hook_info = meta.get("hook_detection") or {}
                        rendered_cards.append(
                            {
                                "index": item.index,
                                "title": item.title,
                                "hook": meta.get("hook", ""),
                                "hook_banner": hook_info.get("bold_caption", ""),
                                "hook_energy": hook_info.get("audio_energy_score"),
                                "summary": meta.get("summary", ""),
                                "duration": item.duration,
                                "caption_cues": item.caption_count,
                                "crop_mode": meta.get("crop_mode", base_settings.crop_mode),
                                "color_grade": meta.get("color_grade", base_settings.color_grade),
                                "video_bitrate": meta.get("video_bitrate", base_settings.video_bitrate),
                                "source_clips": meta.get("source_clips", []),
                                "video_path": str(item.video_path),
                                "srt_path": str(item.srt_path),
                                "drive_reel_link": item.drive_reel_link,
                                "drive_folder_link": item.drive_folder_link,
                            }
                        )
                    st.session_state.latest_reels = rendered_cards
                    _render_reel_gallery(rendered_cards, key_prefix=f"run_{len(st.session_state.messages)}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.reply,
                        "reels": rendered_cards if rendered_cards else None,
                    }
                )
            except Exception as exc:
                progress_bar.empty()
                status_box.update(label="Error during editing", state="error", expanded=True)
                err_msg = f"Error: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})

    # Always show the latest finished reels gallery below the chat
    if st.session_state.latest_reels:
        st.divider()
        st.subheader(f"Finished Reels ({len(st.session_state.latest_reels)})")
        _render_reel_gallery(st.session_state.latest_reels, key_prefix="latest_gallery")


if __name__ == "__main__":
    main()
