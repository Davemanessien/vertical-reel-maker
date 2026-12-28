"""FFmpeg and FFprobe discovery, media inspection, and audio extraction helpers."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class MediaInfo:
    """Basic metadata about a local video file."""

    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool


def _local_windows_binary(name: str) -> Optional[Path]:
    """Check app-local FFmpeg bin and Windows WinGet Links directory for FFmpeg/FFprobe."""
    if os.name != "nt":
        return None
    local_app = os.environ.get("LOCALAPPDATA")
    if not local_app:
        return None
    candidates = (
        Path(local_app) / "CBNVideoEditor" / "ffmpeg" / "bin" / name,
        Path(local_app) / "Microsoft" / "WinGet" / "Links" / name,
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def get_ffmpeg_path() -> str:
    """Locate an FFmpeg executable on PATH, app-local bin, WinGet Links, or via imageio-ffmpeg fallback."""
    env_bin = os.environ.get("FFMPEG_BINARY")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    local_ffmpeg = _local_windows_binary("ffmpeg.exe")
    if local_ffmpeg:
        return str(local_ffmpeg)

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except ImportError:
        pass

    raise RuntimeError(
        "FFmpeg was not found. Install FFmpeg (e.g. `winget install Gyan.FFmpeg.Essentials` "
        "on Windows, `brew install ffmpeg` on macOS, or `sudo apt install ffmpeg` "
        "on Ubuntu/Debian) or install `imageio-ffmpeg` in your Python environment."
    )


def get_ffprobe_path() -> Optional[str]:
    """Locate an FFprobe executable on PATH, app-local bin, WinGet Links, or next to FFmpeg, if available."""
    env_bin = os.environ.get("FFPROBE_BINARY")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    system_ffprobe = shutil.which("ffprobe")
    if system_ffprobe:
        return system_ffprobe

    local_ffprobe = _local_windows_binary("ffprobe.exe")
    if local_ffprobe:
        return str(local_ffprobe)

    # Check bundled free @ffprobe-installer package inside node_modules/
    repo_root = Path(__file__).resolve().parent.parent
    npm_ffprobe_candidates = (
        repo_root / "node_modules" / "@ffprobe-installer" / "win32-x64" / "ffprobe.exe",
        repo_root / "node_modules" / "@ffprobe-installer" / "win32-ia32" / "ffprobe.exe",
        repo_root / "node_modules" / "@ffprobe-installer" / "darwin-arm64" / "ffprobe",
        repo_root / "node_modules" / "@ffprobe-installer" / "darwin-x64" / "ffprobe",
        repo_root / "node_modules" / "@ffprobe-installer" / "linux-x64" / "ffprobe",
    )
    for cand in npm_ffprobe_candidates:
        if cand.is_file():
            return str(cand)

    try:
        ffmpeg_path = Path(get_ffmpeg_path())
        candidate_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        sibling = ffmpeg_path.with_name(candidate_name)
        if sibling.is_file():
            return str(sibling)
    except RuntimeError:
        pass

    return None


def build_ffmpeg_env(shim_dir: Optional[Path] = None) -> dict[str, str]:
    """Return an environment dict with FFmpeg and FFprobe discoverable on PATH and HyperFrames env vars."""
    env = os.environ.copy()
    path_entries: list[str] = []

    ffmpeg_exe = Path(get_ffmpeg_path())
    env["HYPERFRAMES_FFMPEG_PATH"] = str(ffmpeg_exe)
    env["HYPERFRAMES_NO_TELEMETRY"] = "1"
    ffprobe_str = get_ffprobe_path()
    if ffprobe_str:
        ffprobe_exe = Path(ffprobe_str)
        env["HYPERFRAMES_FFPROBE_PATH"] = str(ffprobe_exe)
        path_entries.append(str(ffprobe_exe.parent))

    if ffmpeg_exe.name.lower() in {"ffmpeg", "ffmpeg.exe"}:
        path_entries.append(str(ffmpeg_exe.parent))
    elif shim_dir is not None:
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        shim_target = shim_dir / shim_name
        if not shim_target.exists():
            shutil.copy2(ffmpeg_exe, shim_target)
        path_entries.append(str(shim_dir))

    if path_entries:
        deduped = list(dict.fromkeys(path_entries))
        env["PATH"] = os.pathsep.join(deduped) + os.pathsep + env.get("PATH", "")
    return env


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def probe_media(video_path: Path) -> MediaInfo:
    """Inspect duration, resolution, frame rate, and audio stream presence."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffprobe = get_ffprobe_path()
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        payload = json.loads(result.stdout)
        streams = payload.get("streams", [])
        fmt = payload.get("format", {})

        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        if not video_stream:
            raise RuntimeError(f"No video stream found in: {video_path}")

        duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
        width = int(video_stream.get("width") or 1920)
        height = int(video_stream.get("height") or 1080)
        fps = _parse_fps(
            video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
        )
        return MediaInfo(
            duration=duration,
            width=width,
            height=height,
            fps=fps,
            has_audio=has_audio,
        )

    # Fallback when ffprobe is unavailable (e.g. imageio-ffmpeg-only installs).
    ffmpeg = get_ffmpeg_path()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = result.stderr

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if not dur_match:
        raise RuntimeError(f"Could not determine duration for video: {video_path}\n{stderr}")
    hours, minutes, seconds = (
        int(dur_match.group(1)),
        int(dur_match.group(2)),
        float(dur_match.group(3)),
    )
    duration = hours * 3600 + minutes * 60 + seconds

    res_match = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr)
    width = int(res_match.group(1)) if res_match else 1920
    height = int(res_match.group(2)) if res_match else 1080

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
    fps = float(fps_match.group(1)) if fps_match else 30.0

    has_audio = "Audio:" in stderr
    return MediaInfo(
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        has_audio=has_audio,
    )


def extract_audio_wav(
    video_path: Path,
    wav_path: Path,
    start_seconds: Optional[float] = None,
    duration_seconds: Optional[float] = None,
) -> Path:
    """Extract 16kHz mono WAV audio (full or chunked range) suitable for local Whisper."""
    ffmpeg = get_ffmpeg_path()
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-v", "error"]
    if start_seconds is not None and start_seconds > 0.0:
        cmd.extend(["-ss", f"{start_seconds:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if duration_seconds is not None and duration_seconds > 0.0:
        cmd.extend(["-t", f"{duration_seconds:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(wav_path),
        ]
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg audio extraction failed (code {result.returncode}): {result.stderr}"
        )
    return wav_path


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path for FFmpeg libavfilter options (especially on Windows)."""
    posix_str = path.resolve().as_posix()
    # Escape backslashes, colons (Windows drive letters), and single quotes.
    escaped = (
        posix_str.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    return escaped
