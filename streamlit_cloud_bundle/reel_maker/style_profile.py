"""Style Copy: download a reference video, analyze its editing style, and save reusable JSON profiles."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Literal, Optional
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image
from pydantic import BaseModel, Field

from reel_maker.cost_guard import FreeTierUsageTracker, assert_zero_cost_config
from reel_maker.doctor import find_rea_video_bin
from reel_maker.ffmpeg_utils import build_ffmpeg_env, extract_audio_wav, get_ffmpeg_path, probe_media
from reel_maker.gdrive import GoogleDriveClient, is_drive_url
from reel_maker.story_finder import resolve_provider

DEFAULT_STYLES_DIR = Path("styles")
LAST_STYLE_MARKER = "_last_style.json"


class CaptionStyleProfile(BaseModel):
    """Detected caption typography, color palette, and placement."""

    font_name: str = "Arial"
    font_size: int = Field(default=74, ge=24, le=160)
    primary_color_hex: str = "#FFFFFF"
    highlight_color_hex: str = "#FFEA00"
    outline_color_hex: str = "#000000"
    position: Literal["top", "middle", "bottom"] = "bottom"
    margin_v: int = Field(default=290, ge=40, le=900)
    bold: bool = True
    uppercase: bool = True
    highlight_active_word: bool = True


class ZoomPatternProfile(BaseModel):
    """Detected camera zoom/punch-in cadence and magnitude."""

    enabled: bool = True
    pattern: Literal["static", "slow_push", "punch_cuts", "dynamic_mix"] = "dynamic_mix"
    interval_seconds: float = Field(default=4.0, ge=1.5, le=15.0)
    min_zoom: float = Field(default=1.00, ge=1.00, le=1.30)
    max_zoom: float = Field(default=1.18, ge=1.00, le=1.50)
    hook_zoom_in: bool = True


class TransitionProfile(BaseModel):
    """Detected primary transition style between cuts."""

    primary_type: Literal["hard_cut", "crossfade", "fade_black", "whip_zoom"] = "hard_cut"
    duration_seconds: float = Field(default=0.0, ge=0.0, le=1.5)


class BackgroundMusicProfile(BaseModel):
    """Detected background music presence, bed level, and tempo."""

    has_music: bool = False
    estimated_volume_db: float = Field(default=-20.0, ge=-40.0, le=-6.0)
    energy_level: Literal["none", "subtle", "moderate", "upbeat"] = "none"
    tempo_bpm: Optional[float] = Field(default=None, ge=50.0, le=200.0)
    music_track_path: Optional[str] = None


ShotType = Literal["live_footage", "ai_generated", "3d", "motion_graphics", "screen_recording"]


class ShotBreakdown(BaseModel):
    """One shot classified by rea-video (offline tools-only mode)."""

    index: int
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    shot_type: ShotType = "live_footage"
    notes: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class StyleProfile(BaseModel):
    """Reusable JSON editing style profile extracted from a reference video via rea-video (offline)."""

    name: str
    source_reference: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    analyzer_engine: str = "rea-video-offline"
    aspect_ratio: str = "9:16"
    width: int = 1080
    height: int = 1920
    fps: int = 30
    crop_mode: Literal["center", "blur"] = "center"
    average_cut_length_seconds: float = Field(default=4.0, ge=1.0, le=30.0)
    cut_count_detected: int = 0
    shots: List[ShotBreakdown] = Field(default_factory=list)
    shot_type_mix: dict[str, float] = Field(default_factory=dict)
    enable_3d_motion_graphics: bool = True
    needs_ai_broll: bool = False
    captions: CaptionStyleProfile = Field(default_factory=CaptionStyleProfile)
    zoom: ZoomPatternProfile = Field(default_factory=ZoomPatternProfile)
    transitions: TransitionProfile = Field(default_factory=TransitionProfile)
    background_music: BackgroundMusicProfile = Field(default_factory=BackgroundMusicProfile)
    notes: str = ""

    def describe(self) -> str:
        music_str = (
            f"{self.background_music.energy_level} music"
            + (f" (~{int(self.background_music.tempo_bpm)} BPM)" if self.background_music.tempo_bpm else "")
            if self.background_music.has_music
            else "no background music"
        )
        mix_str = ""
        if self.shot_type_mix:
            top_mix = ", ".join(f"{k}:{int(v * 100)}%" for k, v in sorted(self.shot_type_mix.items(), key=lambda kv: -kv[1]))
            mix_str = f", shots[{len(self.shots)}]: {top_mix}"
        return (
            f"`{self.name}` — {self.aspect_ratio} ({self.width}x{self.height}, {self.crop_mode}), "
            f"avg cut {self.average_cut_length_seconds:.1f}s{mix_str}, "
            f"captions: {self.captions.font_name} {self.captions.font_size}px {self.captions.primary_color_hex} ({self.captions.position}), "
            f"zoom: {self.zoom.pattern} ({self.zoom.min_zoom:.2f}x–{self.zoom.max_zoom:.2f}x every {self.zoom.interval_seconds:.1f}s), "
            f"transitions: {self.transitions.primary_type}, {music_str}"
        )


def normalize_profile_name(name: str) -> str:
    """Convert a profile name like 'My YouTube Style!' into a safe filename slug 'my-youtube-style'."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", (name or "").strip().lower()).strip("-_")
    return slug[:60] or "custom-style"


class StyleProfileStore:
    """JSON file store for named reusable style profiles under `styles/`."""

    def __init__(self, styles_dir: Path = DEFAULT_STYLES_DIR) -> None:
        self.styles_dir = Path(styles_dir)

    def _profile_path(self, name: str) -> Path:
        return self.styles_dir / f"{normalize_profile_name(name)}.json"

    def save(self, profile: StyleProfile, mark_as_latest: bool = True) -> Path:
        self.styles_dir.mkdir(parents=True, exist_ok=True)
        normalized = normalize_profile_name(profile.name)
        profile.name = normalized
        path = self._profile_path(normalized)
        path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        if mark_as_latest:
            self.set_latest(normalized)
        return path

    def load(self, name_or_path: str | Path) -> StyleProfile:
        candidate = Path(name_or_path)
        if candidate.is_file():
            return StyleProfile.model_validate_json(candidate.read_text(encoding="utf-8"))
        path = self._profile_path(str(name_or_path))
        if not path.is_file():
            available = ", ".join(self.list_names()) or "(none)"
            raise FileNotFoundError(
                f"Style profile '{name_or_path}' not found in {self.styles_dir}. "
                f"Available profiles: {available}"
            )
        return StyleProfile.model_validate_json(path.read_text(encoding="utf-8"))

    def exists(self, name: str) -> bool:
        return self._profile_path(name).is_file()

    def list_names(self) -> List[str]:
        if not self.styles_dir.is_dir():
            return []
        return sorted(
            p.stem
            for p in self.styles_dir.glob("*.json")
            if p.name != LAST_STYLE_MARKER and not p.name.startswith("_")
        )

    def list_profiles(self) -> List[StyleProfile]:
        profiles: List[StyleProfile] = []
        for name in self.list_names():
            try:
                profiles.append(self.load(name))
            except Exception:
                continue
        return profiles

    def set_latest(self, name: str) -> None:
        self.styles_dir.mkdir(parents=True, exist_ok=True)
        marker = self.styles_dir / LAST_STYLE_MARKER
        marker.write_text(
            json.dumps(
                {
                    "name": normalize_profile_name(name),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def get_latest(self) -> Optional[StyleProfile]:
        marker = self.styles_dir / LAST_STYLE_MARKER
        if marker.is_file():
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
                name = data.get("name")
                if name and self.exists(name):
                    return self.load(name)
            except Exception:
                pass
        profiles = self.list_profiles()
        if not profiles:
            return None
        profiles.sort(key=lambda p: p.created_at)
        return profiles[-1]


def download_reference_video(
    source: str,
    dest_dir: Path,
    drive_client: Optional[GoogleDriveClient] = None,
    drive_credentials_path: Optional[Path] = None,
    drive_token_path: Optional[Path] = None,
) -> Path:
    """Resolve a local path or download a reference video from Google Drive, direct URL, or YouTube/social link."""
    raw = source.strip().strip('"').strip("'")
    local_candidate = Path(raw)
    if local_candidate.is_file():
        return local_candidate.resolve()

    dest_dir = Path(dest_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Google Drive link
    if is_drive_url(raw):
        client = drive_client or GoogleDriveClient.from_oauth(
            credentials_path=drive_credentials_path,
            token_path=drive_token_path,
        )
        return client.download_video(raw, dest_dir)

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise FileNotFoundError(f"Reference video not found and not a valid URL: {raw}")

    # 2. Direct video file URL (e.g. https://.../sample.mp4)
    path_lower = parsed.path.lower()
    if any(path_lower.endswith(ext) for ext in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")):
        filename = Path(parsed.path).name or "reference_video.mp4"
        target = dest_dir / re.sub(r'[<>:"/\\|?*]', "_", filename)
        with requests.get(raw, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with target.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        return target

    # 3. Web/social video link (YouTube, Shorts, TikTok, Instagram, Vimeo, etc.) via yt-dlp
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "Downloading YouTube/social reference videos requires `yt-dlp`. "
            "Install it inside your virtual environment: `pip install yt-dlp`."
        ) from exc

    ffmpeg_path = get_ffmpeg_path()
    out_tmpl = str(dest_dir / "ref_%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": out_tmpl,
        "ffmpeg_location": str(Path(ffmpeg_path).parent),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(raw, download=True)
        downloaded_path = Path(ydl.prepare_filename(info))
        if not downloaded_path.is_file():
            mp4_alt = downloaded_path.with_suffix(".mp4")
            if mp4_alt.is_file():
                downloaded_path = mp4_alt
        if not downloaded_path.is_file():
            # Fallback to newest file in dest_dir
            candidates = sorted(dest_dir.glob("ref_*"), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                downloaded_path = candidates[0]
        if not downloaded_path.is_file():
            raise RuntimeError(f"yt-dlp finished but downloaded file could not be located in {dest_dir}")
        return downloaded_path.resolve()


def _classify_aspect_ratio(width: int, height: int) -> tuple[str, int, int]:
    """Map source dimensions to canonical aspect ratio and 1080p-class output dimensions."""
    if width <= 0 or height <= 0:
        return "9:16", 1080, 1920
    ratio = width / float(height)
    presets = [
        ("9:16", 9 / 16, 1080, 1920),
        ("4:5", 4 / 5, 1080, 1350),
        ("1:1", 1.0, 1080, 1080),
        ("16:9", 16 / 9, 1920, 1080),
    ]
    best = min(presets, key=lambda p: abs(ratio - p[1]))
    if abs(ratio - best[1]) <= 0.14:
        return best[0], best[2], best[3]
    # Custom aspect ratio scaled so shorter side is 1080 (even pixels).
    if ratio < 1.0:
        out_w = 1080
        out_h = int(round(1080 / ratio / 2.0)) * 2
    else:
        out_h = 1080
        out_w = int(round(1080 * ratio / 2.0)) * 2
    return f"{width}:{height}", max(2, out_w), max(2, out_h)


def _sample_rgb_frames(
    video_path: Path,
    fps: float,
    width: int,
    height: int,
    max_seconds: float = 120.0,
) -> np.ndarray:
    """Decode low-resolution RGB24 frames via FFmpeg pipe into shape (N, height, width, 3)."""
    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-t",
        f"{max_seconds:.2f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale={width}:{height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return np.zeros((0, height, width, 3), dtype=np.uint8)
    frame_size = width * height * 3
    n_frames = len(res.stdout) // frame_size
    if n_frames <= 0:
        return np.zeros((0, height, width, 3), dtype=np.uint8)
    arr = np.frombuffer(res.stdout[: n_frames * frame_size], dtype=np.uint8)
    return arr.reshape((n_frames, height, width, 3))


def _analyze_cuts_and_transitions(
    frames: np.ndarray,
    sample_fps: float,
    total_duration: float,
) -> tuple[float, int, TransitionProfile]:
    """Detect scene cuts, average cut length, and dominant transition style (hard_cut/crossfade/fade_black)."""
    n = len(frames)
    if n < 4:
        avg_len = round(min(6.0, max(2.5, total_duration)), 2)
        return avg_len, 0, TransitionProfile(primary_type="hard_cut", duration_seconds=0.0)

    f_float = frames.astype(np.float32) / 255.0
    # Frame-to-frame mean absolute difference + histogram difference.
    diffs = np.mean(np.abs(f_float[1:] - f_float[:-1]), axis=(1, 2, 3))
    luma = np.mean(f_float, axis=(1, 2, 3))

    median_diff = float(np.median(diffs))
    std_diff = float(np.std(diffs))
    threshold = max(0.14, median_diff + 2.5 * std_diff)

    cut_indices: List[int] = []
    min_gap_frames = max(2, int(round(sample_fps * 0.8)))
    for i, d in enumerate(diffs):
        if d >= threshold:
            if not cut_indices or (i - cut_indices[-1]) >= min_gap_frames:
                cut_indices.append(i)

    # Detect dip-to-black fades around cut points or low-luminance valleys.
    fade_black_hits = 0
    crossfade_hits = 0
    for idx in cut_indices:
        window_luma = luma[max(0, idx - 2) : min(n, idx + 3)]
        if len(window_luma) > 0 and float(np.min(window_luma)) < 0.06 and float(np.max(window_luma)) > 0.16:
            fade_black_hits += 1
            continue
        # Crossfade creates elevated diffs across 2-4 consecutive frames instead of a single sharp spike.
        nbr = diffs[max(0, idx - 1) : min(len(diffs), idx + 3)]
        if len(nbr) >= 3 and int(np.sum(nbr > max(0.05, threshold * 0.42))) >= 3:
            crossfade_hits += 1

    analyzed_dur = min(total_duration, n / sample_fps)
    cut_count = len(cut_indices)
    if cut_count > 0:
        avg_cut = analyzed_dur / float(cut_count + 1)
    else:
        # No hard cuts detected — pick a snappy editorial cadence bounded by clip length.
        avg_cut = min(5.0, max(3.0, analyzed_dur / 3.0))
    avg_cut = round(max(1.5, min(15.0, avg_cut)), 2)

    if cut_count > 0 and fade_black_hits >= max(1, int(cut_count * 0.35)):
        transition = TransitionProfile(primary_type="fade_black", duration_seconds=0.35)
    elif cut_count > 0 and crossfade_hits >= max(1, int(cut_count * 0.35)):
        transition = TransitionProfile(primary_type="crossfade", duration_seconds=0.30)
    else:
        transition = TransitionProfile(primary_type="hard_cut", duration_seconds=0.0)

    return avg_cut, cut_count, transition


def _analyze_zoom_pattern(
    frames: np.ndarray,
    sample_fps: float,
    avg_cut_length: float,
) -> ZoomPatternProfile:
    """Estimate zoom motion (static, slow_push, punch_cuts, dynamic_mix) via multi-scale template matching."""
    n = len(frames)
    if n < 4:
        return ZoomPatternProfile(
            enabled=True,
            pattern="dynamic_mix",
            interval_seconds=round(max(2.5, min(6.0, avg_cut_length)), 2),
        )

    gray = np.mean(frames.astype(np.float32), axis=3)  # (N, H, W)
    h, w = gray.shape[1], gray.shape[2]

    def _zoom_crop_resize(img: np.ndarray, scale: float) -> np.ndarray:
        if scale <= 1.001:
            return img
        cw = max(8, int(round(w / scale)))
        ch = max(8, int(round(h / scale)))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        cropped = img[y0 : y0 + ch, x0 : x0 + cw]
        pil_img = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize(
            (w, h), Image.Resampling.BILINEAR
        )
        return np.asarray(pil_img, dtype=np.float32)

    step = max(1, int(round(sample_fps * 0.5)))  # Compare every ~0.5s
    smooth_zoom_hits = 0
    punch_zoom_hits = 0
    compared = 0
    observed_max_zoom = 1.0

    for i in range(0, n - step, step):
        f0 = gray[i]
        f1 = gray[i + step]
        base_err = float(np.mean(np.abs(f1 - f0)))
        if base_err < 1.5 or base_err > 55.0:
            # Skip static identical frames or completely unrelated scene cuts.
            continue
        compared += 1
        err_104 = float(np.mean(np.abs(f1 - _zoom_crop_resize(f0, 1.04))))
        err_112 = float(np.mean(np.abs(f1 - _zoom_crop_resize(f0, 1.12))))
        if err_112 < base_err * 0.88 and err_112 < err_104:
            punch_zoom_hits += 1
            observed_max_zoom = max(observed_max_zoom, 1.18)
        elif err_104 < base_err * 0.92:
            smooth_zoom_hits += 1
            observed_max_zoom = max(observed_max_zoom, 1.12)

    interval = round(max(2.5, min(6.0, avg_cut_length)), 2)
    if compared == 0:
        return ZoomPatternProfile(
            enabled=False,
            pattern="static",
            interval_seconds=interval,
            min_zoom=1.0,
            max_zoom=1.0,
            hook_zoom_in=True,
        )

    smooth_ratio = smooth_zoom_hits / float(compared)
    punch_ratio = punch_zoom_hits / float(compared)

    if smooth_ratio >= 0.12 and punch_ratio >= 0.08:
        pattern: Literal["static", "slow_push", "punch_cuts", "dynamic_mix"] = "dynamic_mix"
        max_z = max(1.16, observed_max_zoom)
    elif punch_ratio >= 0.10:
        pattern = "punch_cuts"
        max_z = max(1.16, observed_max_zoom)
    elif smooth_ratio >= 0.15:
        pattern = "slow_push"
        max_z = max(1.10, observed_max_zoom)
    else:
        pattern = "static"
        max_z = 1.0

    return ZoomPatternProfile(
        enabled=(pattern != "static"),
        pattern=pattern,
        interval_seconds=interval,
        min_zoom=1.00,
        max_zoom=round(max_z, 2),
        hook_zoom_in=True,
    )


def _detect_crop_mode_from_frames(frames: np.ndarray) -> Literal["center", "blur"]:
    """Detect whether a vertical video uses a blurred letterbox/pillarbox backdrop vs full-bleed framing."""
    if len(frames) == 0:
        return "center"
    sample = frames[len(frames) // 2].astype(np.float32)
    h, w, _ = sample.shape
    if h <= w:
        return "center"
    # Compare high-frequency edge energy in top/bottom 18% bars vs middle 40% band.
    gray = np.mean(sample, axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    top_e = float(np.mean(gx[: max(2, int(h * 0.18)), :]))
    bot_e = float(np.mean(gx[min(h - 2, int(h * 0.82)) :, :]))
    mid_e = float(np.mean(gx[int(h * 0.30) : int(h * 0.70), :]))
    edge_e = 0.5 * (top_e + bot_e)
    if mid_e > 3.0 and edge_e < mid_e * 0.28:
        return "blur"
    return "center"


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _extract_fullres_sample_jpegs(
    video_path: Path,
    duration: float,
    dest_dir: Path,
    count: int = 4,
) -> List[Path]:
    """Extract representative full-resolution JPEG frames for caption style inspection."""
    ffmpeg = get_ffmpeg_path()
    dest_dir.mkdir(parents=True, exist_ok=True)
    fractions = [0.18, 0.38, 0.60, 0.82][:count]
    paths: List[Path] = []
    for idx, frac in enumerate(fractions):
        ts = max(0.2, min(max(0.2, duration - 0.2), duration * frac))
        out_jpg = dest_dir / f"frame_{idx}.jpg"
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_jpg),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and out_jpg.is_file():
            paths.append(out_jpg)
    return paths


def _analyze_captions_cv(frame_paths: List[Path], canvas_height: int = 1920) -> CaptionStyleProfile:
    """Heuristic computer-vision caption position, color, and size estimation on sampled frames."""
    if not frame_paths:
        return CaptionStyleProfile()

    band_scores = {"top": 0.0, "middle": 0.0, "bottom": 0.0}
    bright_pixels: List[np.ndarray] = []
    accent_pixels: List[np.ndarray] = []
    band_y_ratios: List[float] = []

    for fp in frame_paths:
        img = Image.open(fp).convert("RGB")
        # Resize to manageable height while preserving aspect ratio.
        scale = 480.0 / max(1, img.height)
        small = img.resize((max(16, int(img.width * scale)), 480), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32)  # (480, W, 3)
        gray = np.mean(arr, axis=2)

        # Crisp text has very high local luminance transitions (bright fill next to dark stroke).
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        grad = gx + gy
        # Candidate text strokes: bright pixels (luma > 185) near strong edges (grad > 65).
        bright_mask = gray > 185.0
        strong_edge = grad > 65.0
        # Dilate edge slightly horizontally/vertically via simple neighbor max.
        edge_near = (
            strong_edge
            | np.roll(strong_edge, 1, axis=1)
            | np.roll(strong_edge, -1, axis=1)
            | np.roll(strong_edge, 1, axis=0)
            | np.roll(strong_edge, -1, axis=0)
        )
        text_mask = bright_mask & edge_near

        # Restrict to central 85% horizontally (where captions sit).
        w = arr.shape[1]
        text_mask[:, : int(w * 0.08)] = False
        text_mask[:, int(w * 0.92) :] = False

        slices = {
            "top": (int(480 * 0.06), int(480 * 0.30)),
            "middle": (int(480 * 0.36), int(480 * 0.64)),
            "bottom": (int(480 * 0.66), int(480 * 0.94)),
        }
        best_band = "bottom"
        best_count = 0.0
        for name, (y0, y1) in slices.items():
            cnt = float(np.sum(text_mask[y0:y1]))
            band_scores[name] += cnt
            if cnt > best_count:
                best_count = cnt
                best_band = name

        if best_count >= 25:
            y0, y1 = slices[best_band]
            sub_mask = text_mask[y0:y1]
            sub_rgb = arr[y0:y1][sub_mask]
            ys = np.where(sub_mask)[0] + y0
            band_y_ratios.append(float(np.mean(ys)) / 480.0)

            # Separate near-white pixels from saturated accent/highlight colors (e.g. yellow/cyan/green).
            sat = np.max(sub_rgb, axis=1) - np.min(sub_rgb, axis=1)
            whites = sub_rgb[sat < 55]
            colored = sub_rgb[sat >= 70]
            if len(whites) > 0:
                bright_pixels.append(whites)
            if len(colored) > 0:
                accent_pixels.append(colored)

    position: Literal["top", "middle", "bottom"] = max(band_scores, key=lambda k: band_scores[k])  # type: ignore[assignment]
    if max(band_scores.values()) < 40:
        position = "bottom"

    primary_hex = "#FFFFFF"
    highlight_hex = "#FFEA00"
    has_highlight = True

    if bright_pixels and accent_pixels:
        all_w = np.concatenate(bright_pixels, axis=0)
        all_c = np.concatenate(accent_pixels, axis=0)
        if len(all_c) > len(all_w) * 1.8:
            # Predominantly colored captions (e.g., all-yellow captions)
            med_c = tuple(int(v) for v in np.median(all_c, axis=0))
            primary_hex = _rgb_to_hex(med_c)
            highlight_hex = "#FFFFFF"
            has_highlight = False
        else:
            med_w = tuple(int(v) for v in np.median(all_w, axis=0))
            med_c = tuple(int(v) for v in np.median(all_c, axis=0))
            primary_hex = _rgb_to_hex(med_w)
            highlight_hex = _rgb_to_hex(med_c)
            has_highlight = True
    elif accent_pixels and not bright_pixels:
        all_c = np.concatenate(accent_pixels, axis=0)
        med_c = tuple(int(v) for v in np.median(all_c, axis=0))
        primary_hex = _rgb_to_hex(med_c)
        highlight_hex = "#FFFFFF"
        has_highlight = False
    elif bright_pixels:
        all_w = np.concatenate(bright_pixels, axis=0)
        med_w = tuple(int(v) for v in np.median(all_w, axis=0))
        primary_hex = _rgb_to_hex(med_w)
        has_highlight = False

    if position == "bottom":
        avg_y = float(np.mean(band_y_ratios)) if band_y_ratios else 0.84
        margin_v = int(max(120, min(520, round((1.0 - avg_y) * canvas_height))))
    elif position == "top":
        avg_y = float(np.mean(band_y_ratios)) if band_y_ratios else 0.16
        margin_v = int(max(120, min(520, round(avg_y * canvas_height))))
    else:
        margin_v = 120

    return CaptionStyleProfile(
        font_name="Arial",
        font_size=74,
        primary_color_hex=primary_hex,
        highlight_color_hex=highlight_hex,
        outline_color_hex="#000000",
        position=position,
        margin_v=margin_v,
        bold=True,
        uppercase=True,
        highlight_active_word=has_highlight,
    )


class _VisionCaptionAssessment(BaseModel):
    captions_visible: bool = Field(description="True if burned-in captions/subtitles appear in the frames.")
    font_name: str = Field(default="Arial", description="Closest standard font family (Arial, Impact, Montserrat, Verdana, Trebuchet MS, Georgia).")
    font_size: int = Field(default=74, ge=36, le=130, description="Estimated ASS font size on a 1080x1920 canvas.")
    primary_color_hex: str = Field(default="#FFFFFF", description="Primary caption fill color in #RRGGBB hex.")
    highlight_color_hex: str = Field(default="#FFEA00", description="Active/accent word color in #RRGGBB hex.")
    outline_color_hex: str = Field(default="#000000", description="Caption outline color in #RRGGBB hex.")
    position: Literal["top", "middle", "bottom"] = "bottom"
    bold: bool = True
    uppercase: bool = True
    highlight_active_word: bool = True
    style_notes: str = Field(default="", description="1-sentence summary of the reference video's visual & caption style.")


def _map_rea_shot_type(raw_label: str) -> ShotType:
    low = (raw_label or "").lower()
    if any(k in low for k in ("ai_video", "avatar", "ai", "aigc", "gen", "synth", "sora", "runway", "flow", "veo")):
        return "ai_generated"
    if any(k in low for k in ("cg_3d", "3d", "cgi", "blender", "three", "webgl")):
        return "3d"
    if any(k in low for k in ("code_render", "anim_2d", "stop_motion", "motion", "graphic", "2d", "remotion", "template", "text", "title")):
        return "motion_graphics"
    if any(k in low for k in ("screen_capture", "screen", "ui", "tutorial", "browser")):
        return "screen_recording"
    return "live_footage"


def _run_rea_video_offline(
    video_path: Path,
    work_dir: Path,
) -> tuple[List[ShotBreakdown], str]:
    """Run `rea-video decompose` in strictly offline tools-only mode (ZERO paid VLMs)."""
    assert_zero_cost_config(rea_video_vlm=False)
    repo_root = Path(__file__).resolve().parent.parent
    rea_bin = find_rea_video_bin(repo_root)
    if rea_bin is None:
        return [], "offline-cv-fallback"

    out_dir = work_dir / "rea_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_ffmpeg_env(shim_dir=work_dir / "bin")

    # Strictly offline tools-only mode: --no-vlm and skip heavy external downloads!
    cmd = [
        str(rea_bin),
        "decompose",
        str(video_path),
        "-o",
        str(out_dir),
        "--no-vlm",
        "--no-ocr",
        "--no-asr",
        "--no-speakers",
        "--no-stems",
        "--no-moments",
        "--no-packaging",
        "--lang",
        "en",
    ]
    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    except Exception:
        return [], "offline-cv-fallback"

    if res.returncode != 0:
        return [], "offline-cv-fallback"

    # Parse breakdown.json (or any shots JSON emitted by rea-video)
    json_candidates = [out_dir / "breakdown.json"] + sorted(out_dir.rglob("*.json"))
    for jp in json_candidates:
        if not jp.is_file():
            continue
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_shots = payload.get("shots") or payload.get("scenes") or payload.get("segments")
        if isinstance(raw_shots, list) and raw_shots:
            parsed: List[ShotBreakdown] = []
            for idx, item in enumerate(raw_shots, start=1):
                if not isinstance(item, dict):
                    continue
                s = float(item.get("start", item.get("start_time", 0.0)) or 0.0)
                e = float(item.get("end", item.get("end_time", s + 3.0)) or (s + 3.0))
                base_info = item.get("base") if isinstance(item.get("base"), dict) else {}
                raw_type = str(
                    base_info.get("label")
                    or item.get("type")
                    or item.get("shot_type")
                    or item.get("category")
                    or item.get("source_type")
                    or "live_footage"
                )
                conf = base_info.get("confidence")
                verdict = str(item.get("verdict") or item.get("description") or item.get("reason") or "").strip()
                note = f"{verdict} (conf={conf:.0%})" if isinstance(conf, (int, float)) and verdict else verdict
                if e > s:
                    parsed.append(
                        ShotBreakdown(
                            index=idx,
                            start=round(s, 3),
                            end=round(e, 3),
                            shot_type=_map_rea_shot_type(raw_type),
                            notes=note[:160],
                        )
                    )
            if parsed:
                return parsed, "rea-video-offline"

    return [], "offline-cv-fallback"


def _classify_shots_offline_fallback(
    frames: np.ndarray,
    sample_fps: float,
    total_duration: float,
    avg_cut: float,
) -> List[ShotBreakdown]:
    """Offline tools-only shot-by-shot classifier (live_footage, motion_graphics, 3d, ai_generated)."""
    n = len(frames)
    if n < 2:
        return [
            ShotBreakdown(
                index=1,
                start=0.0,
                end=round(max(1.0, total_duration), 3),
                shot_type="live_footage",
                notes="Single continuous shot.",
            )
        ]

    f_float = frames.astype(np.float32) / 255.0
    diffs = np.mean(np.abs(f_float[1:] - f_float[:-1]), axis=(1, 2, 3))
    threshold = max(0.14, float(np.median(diffs)) + 2.5 * float(np.std(diffs)))
    min_gap = max(2, int(round(sample_fps * 0.8)))

    boundaries = [0]
    for i, d in enumerate(diffs):
        if d >= threshold and (i + 1 - boundaries[-1]) >= min_gap:
            boundaries.append(i + 1)
    if boundaries[-1] < n:
        boundaries.append(n)

    shots: List[ShotBreakdown] = []
    for idx in range(len(boundaries) - 1):
        b0, b1 = boundaries[idx], boundaries[idx + 1]
        seg_frames = f_float[b0:b1]
        if len(seg_frames) == 0:
            continue
        mid = seg_frames[len(seg_frames) // 2]
        gray = np.mean(mid, axis=2)
        gx = np.abs(np.diff(gray, axis=1))  # (H, W-1)
        gy = np.abs(np.diff(gray, axis=0))  # (H-1, W)
        flat_ratio = float(np.mean((gx[:-1, :] < 0.008) & (gy[:, :-1] < 0.008)))
        sat = float(np.mean(np.max(mid, axis=2) - np.min(mid, axis=2)))
        motion = float(np.mean(np.abs(seg_frames[1:] - seg_frames[:-1]))) if len(seg_frames) > 1 else 0.0

        # Heuristic offline visual signature classification:
        if flat_ratio > 0.72:
            s_type: ShotType = "motion_graphics"
            note = f"High flat-color uniformity ({int(flat_ratio * 100)}%) typical of motion graphics/titles."
        elif sat > 0.38 and flat_ratio > 0.42:
            s_type = "3d"
            note = "Smooth high-saturation gradients typical of 3D/CGI renders."
        elif motion > 0.045 and sat > 0.30 and flat_ratio < 0.35:
            s_type = "ai_generated"
            note = "High micro-motion & stylized color density typical of AI-generated footage."
        else:
            s_type = "live_footage"
            note = "Natural texture variance typical of filmed live footage."

        t_start = round(b0 / sample_fps, 3)
        t_end = round(min(total_duration, b1 / sample_fps), 3)
        if t_end <= t_start:
            t_end = round(min(total_duration, t_start + avg_cut), 3)
        shots.append(ShotBreakdown(index=idx + 1, start=t_start, end=t_end, shot_type=s_type, notes=note))

    return shots


def _enhance_captions_with_vision_llm(
    frame_paths: List[Path],
    fallback: CaptionStyleProfile,
    llm_provider: str,
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
) -> tuple[CaptionStyleProfile, str]:
    """Optionally refine caption style using free-tier Gemini only (guarded by Cost Guard & usage counter)."""
    if not frame_paths or llm_provider in {"local", "ollama"}:
        return fallback, ""

    assert_zero_cost_config(llm_provider=llm_provider, llm_base_url=llm_base_url)
    try:
        resolved = resolve_provider(llm_provider, base_url=llm_base_url)
    except Exception:
        return fallback, ""

    if resolved != "gemini":
        return fallback, ""

    tracker = FreeTierUsageTracker()
    try:
        warn = tracker.check_before_call("gemini")
        if warn:
            print(f"[Free Tier Warning] {warn}")
    except Exception:
        return fallback, ""

    prompt = (
        "Inspect these frames from a reference video. Identify any burned-in captions/subtitles: "
        "closest standard system font name, font size (for a 1080x1920 vertical canvas), "
        "primary text hex color, active-word highlight hex color, outline hex color, vertical position "
        "(top/middle/bottom), bold, uppercase, and whether active words are highlighted. "
        "Return strict JSON matching the schema."
    )

    try:
        from google import genai

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)
        content_parts: List[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for fp in frame_paths[:3]:
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            content_parts.append({"type": "image", "data": b64, "mime_type": "image/jpeg"})

        interaction = client.interactions.create(
            model=llm_model or os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            input=content_parts,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _VisionCaptionAssessment.model_json_schema(),
            },
        )
        tracker.record_call("gemini", operation="style_caption_vision", estimated_tokens=1500)
        vis = _VisionCaptionAssessment.model_validate_json((interaction.output_text or "").strip())

        if not vis.captions_visible:
            return fallback, vis.style_notes

        def _clean_hex(val: str, default: str) -> str:
            return val.upper() if re.fullmatch(r"#[0-9A-Fa-f]{6}", val.strip()) else default

        margin_map = {"top": 220, "middle": 120, "bottom": 290}
        return (
            CaptionStyleProfile(
                font_name=vis.font_name.strip() or fallback.font_name,
                font_size=vis.font_size,
                primary_color_hex=_clean_hex(vis.primary_color_hex, fallback.primary_color_hex),
                highlight_color_hex=_clean_hex(vis.highlight_color_hex, fallback.highlight_color_hex),
                outline_color_hex=_clean_hex(vis.outline_color_hex, fallback.outline_color_hex),
                position=vis.position,
                margin_v=margin_map.get(vis.position, fallback.margin_v),
                bold=vis.bold,
                uppercase=vis.uppercase,
                highlight_active_word=vis.highlight_active_word,
            ),
            vis.style_notes,
        )
    except Exception:
        return fallback, ""


def _analyze_background_music(video_path: Path, has_audio: bool) -> BackgroundMusicProfile:
    """Analyze audio floor & beat periodicity to detect background music presence, bed level, and tempo."""
    if not has_audio:
        return BackgroundMusicProfile(has_music=False, energy_level="none")

    with tempfile.TemporaryDirectory(prefix="reel_maker_music_") as tmpdir:
        wav_path = extract_audio_wav(video_path, Path(tmpdir) / "ref_16k.wav")
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())

    if not raw:
        return BackgroundMusicProfile(has_music=False, energy_level="none")

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    # Analyze up to first 60s for speed.
    pcm = pcm[: sr * 60]
    hop = int(sr * 0.1)  # 100ms frames
    n_frames = len(pcm) // hop
    if n_frames < 10:
        return BackgroundMusicProfile(has_music=False, energy_level="none")

    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p15 = float(np.percentile(rms, 15))
    p90 = float(np.percentile(rms, 90))
    if p90 <= 1e-4:
        return BackgroundMusicProfile(has_music=False, energy_level="none")

    floor_ratio = p15 / p90  # Clean dry speech pauses drop near 0; music beds keep p15 elevated.
    # Also inspect low-frequency (60-250 Hz) continuous harmonic energy.
    spectrum = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(hop, d=1.0 / sr)
    bass_mask = (freqs >= 55) & (freqs <= 240)
    bass_energy = np.mean(spectrum[:, bass_mask], axis=1)
    bass_floor_ratio = float(np.percentile(bass_energy, 20) / (np.percentile(bass_energy, 90) + 1e-8))

    music_score = 0.60 * floor_ratio + 0.40 * bass_floor_ratio
    if music_score < 0.08 or p15 < 0.004:
        return BackgroundMusicProfile(has_music=False, energy_level="none")

    # Estimate tempo via envelope autocorrelation in [65, 165] BPM.
    env = rms - np.mean(rms)
    tempo_bpm: Optional[float] = None
    if np.std(env) > 1e-5 and len(env) >= 40:
        ac = np.correlate(env, env, mode="full")[len(env) - 1 :]
        # Lags corresponding to 65..165 BPM at 10 Hz frame rate -> lag 3.6..9.2 frames
        min_lag, max_lag = 4, min(len(ac) - 1, 10)
        if max_lag > min_lag:
            best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
            tempo_bpm = round(60.0 / (best_lag * 0.1), 1)

    if music_score >= 0.34:
        level: Literal["none", "subtle", "moderate", "upbeat"] = "upbeat"
        vol_db = -15.0
    elif music_score >= 0.20:
        level = "moderate"
        vol_db = -18.5
    else:
        level = "subtle"
        vol_db = -23.0

    return BackgroundMusicProfile(
        has_music=True,
        estimated_volume_db=vol_db,
        energy_level=level,
        tempo_bpm=tempo_bpm,
    )


def analyze_reference_video(
    source: str,
    profile_name: str,
    styles_dir: Path = DEFAULT_STYLES_DIR,
    download_dir: Path = Path("downloads") / "references",
    llm_provider: str = "auto",
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    drive_client: Optional[GoogleDriveClient] = None,
    drive_credentials_path: Optional[Path] = None,
    drive_token_path: Optional[Path] = None,
    save_profile: bool = True,
) -> tuple[StyleProfile, Optional[Path]]:
    """Download a reference video, break it down shot-by-shot via rea-video (offline tools-only), and save JSON."""
    assert_zero_cost_config(llm_provider=llm_provider, llm_base_url=llm_base_url, rea_video_vlm=False)
    video_path = download_reference_video(
        source=source,
        dest_dir=download_dir,
        drive_client=drive_client,
        drive_credentials_path=drive_credentials_path,
        drive_token_path=drive_token_path,
    )
    media = probe_media(video_path)
    aspect_ratio, out_w, out_h = _classify_aspect_ratio(media.width, media.height)

    # Low-res frames for fast cut, transition, crop-mode, and zoom-pattern analysis.
    sample_fps = 4.0
    low_w = 160 if out_w >= out_h else 90
    low_h = 90 if out_w >= out_h else 160
    low_frames = _sample_rgb_frames(video_path, fps=sample_fps, width=low_w, height=low_h, max_seconds=120.0)

    avg_cut, cut_count, transitions = _analyze_cuts_and_transitions(low_frames, sample_fps, media.duration)
    zoom = _analyze_zoom_pattern(low_frames, sample_fps, avg_cut)
    crop_mode = _detect_crop_mode_from_frames(low_frames)

    with tempfile.TemporaryDirectory(prefix="reel_maker_style_work_") as tmpdir:
        tmp = Path(tmpdir)
        shots, analyzer_engine = _run_rea_video_offline(video_path, tmp)
        if not shots:
            shots = _classify_shots_offline_fallback(low_frames, sample_fps, media.duration, avg_cut)

        jpgs = _extract_fullres_sample_jpegs(video_path, media.duration, tmp / "frames", count=4)
        cv_captions = _analyze_captions_cv(jpgs, canvas_height=out_h)
        captions, vision_notes = _enhance_captions_with_vision_llm(
            frame_paths=jpgs,
            fallback=cv_captions,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )

    # Compute shot-type breakdown percentages across live_footage / ai_generated / 3d / motion_graphics.
    total_shot_dur = sum(s.duration for s in shots) or 1.0
    mix_acc: dict[str, float] = {}
    for s in shots:
        mix_acc[s.shot_type] = mix_acc.get(s.shot_type, 0.0) + s.duration
    shot_type_mix = {k: round(v / total_shot_dur, 3) for k, v in mix_acc.items()}

    if len(shots) > 1:
        cut_count = max(cut_count, len(shots) - 1)
        avg_cut = round(max(1.5, min(15.0, total_shot_dur / len(shots))), 2)

    enable_3d = bool(
        shot_type_mix.get("3d", 0.0) > 0.05 or shot_type_mix.get("motion_graphics", 0.0) > 0.10
    )
    needs_ai_broll = bool(shot_type_mix.get("ai_generated", 0.0) >= 0.15)

    bg_music = _analyze_background_music(video_path, media.has_audio)

    notes = vision_notes or (
        f"Shot-by-shot analysis via {analyzer_engine} from {video_path.name} "
        f"({media.width}x{media.height}, {media.duration:.1f}s, {len(shots)} shot(s))."
    )
    profile = StyleProfile(
        name=normalize_profile_name(profile_name),
        source_reference=str(source),
        analyzer_engine=analyzer_engine,
        aspect_ratio=aspect_ratio,
        width=out_w,
        height=out_h,
        fps=max(24, min(60, int(round(media.fps or 30)))),
        crop_mode=crop_mode,
        average_cut_length_seconds=avg_cut,
        cut_count_detected=cut_count,
        shots=shots,
        shot_type_mix=shot_type_mix,
        enable_3d_motion_graphics=enable_3d,
        needs_ai_broll=needs_ai_broll,
        captions=captions,
        zoom=zoom,
        transitions=transitions,
        background_music=bg_music,
        notes=notes,
    )

    saved_path: Optional[Path] = None
    if save_profile:
        store = StyleProfileStore(styles_dir)
        saved_path = store.save(profile, mark_as_latest=True)
    return profile, saved_path
