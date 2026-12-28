"""Doctor / health check verifying every free tool and confirming ZERO paid services are active."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from reel_maker.ai_brain import detect_hardware_and_ollama
from reel_maker.cost_guard import FreeTierUsageTracker, audit_zero_cost_config
from reel_maker.ffmpeg_utils import get_ffmpeg_path, get_ffprobe_path
from reel_maker.flow_clips import DEFAULT_FLOW_CLIPS_DIR
from reel_maker.renderer import ffmpeg_supports_filter


@dataclass
class ToolCheck:
    name: str
    status: str  # "OK", "WARN", "MISSING"
    details: str
    fix_hint: str = ""


@dataclass
class DoctorReport:
    checks: List[ToolCheck] = field(default_factory=list)

    @property
    def ok_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "OK")

    @property
    def warn_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "WARN")

    @property
    def missing_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "MISSING")

    def format_text(self) -> str:
        lines = [
            "=" * 74,
            "  VERTICAL REEL MAKER — ZERO-COST DOCTOR / HEALTH CHECK",
            "=" * 74,
        ]
        for c in self.checks:
            tag = f"[{c.status:<7}]"
            lines.append(f"  {tag} {c.name}: {c.details}")
            if c.fix_hint and c.status != "OK":
                lines.append(f"            -> Fix: {c.fix_hint}")
        lines.append("-" * 74)
        lines.append(
            f"  Summary: {self.ok_count} OK | {self.warn_count} WARN | {self.missing_count} MISSING"
        )
        lines.append("=" * 74)
        return "\n".join(lines)


def find_hyperframes_bin(project_root: Path) -> Optional[Path]:
    """Locate local or global HyperFrames CLI binary (Apache 2.0)."""
    bin_name = "hyperframes.cmd" if os.name == "nt" else "hyperframes"
    local_bin = project_root / "node_modules" / ".bin" / bin_name
    if local_bin.is_file():
        return local_bin
    global_bin = shutil.which("hyperframes") or shutil.which(bin_name)
    return Path(global_bin) if global_bin else None


def find_rea_video_bin(project_root: Path) -> Optional[Path]:
    """Locate local `.venv` or global `rea-video` CLI binary."""
    venv_dir = project_root / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    for name in ("rea-video.exe", "rea-video"):
        cand = venv_dir / name
        if cand.is_file():
            return cand
    found = shutil.which("rea-video")
    return Path(found) if found else None


def find_browser_executable() -> Optional[Path]:
    """Locate a local Chromium/Chrome/Edge browser for headless HyperFrames rendering."""
    for name in ("chrome", "chromium", "chromium-browser", "google-chrome", "msedge"):
        p = shutil.which(name)
        if p:
            return Path(p)
    env_browser = os.environ.get("HYPERFRAMES_BROWSER_PATH")
    if env_browser and Path(env_browser).is_file():
        return Path(env_browser)
    platform_candidates = (
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/usr/bin/google-chrome"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    )
    for cand in platform_candidates:
        if cand.is_file():
            return cand
    return None


def run_doctor(project_root: Optional[Path] = None) -> DoctorReport:
    """Inspect all required free open-source tools and report status + free install hints."""
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    checks: List[ToolCheck] = []

    # 1. Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(ToolCheck("Python", "OK", f"Python {py_ver} ({sys.executable})"))

    # 2. Node.js (>= 22 required for HyperFrames)
    node_bin = shutil.which("node")
    if node_bin:
        try:
            ver_out = subprocess.check_output([node_bin, "--version"], text=True, timeout=5).strip()
            major = int(ver_out.lstrip("v").split(".")[0])
            if major >= 22:
                checks.append(ToolCheck("Node.js", "OK", f"{ver_out} ({node_bin})"))
            else:
                checks.append(
                    ToolCheck(
                        "Node.js",
                        "WARN",
                        f"{ver_out} found, but HyperFrames recommends Node.js >= 22.",
                        "Upgrade Node.js free at https://nodejs.org/",
                    )
                )
        except Exception as exc:
            checks.append(ToolCheck("Node.js", "WARN", f"Found at {node_bin} but version check failed: {exc}"))
    else:
        checks.append(
            ToolCheck(
                "Node.js",
                "MISSING",
                "Node.js is not installed on PATH.",
                "Install free Node.js >= 22 from https://nodejs.org/ or `winget install OpenJS.NodeJS`",
            )
        )

    # 3. FFmpeg + FFprobe + libass
    try:
        ff = get_ffmpeg_path()
        ffprobe = get_ffprobe_path()
        has_ass = ffmpeg_supports_filter("ass")
        if has_ass and ffprobe:
            checks.append(ToolCheck("FFmpeg + FFprobe", "OK", f"{ff} + ffprobe (libass/ass captions: enabled)"))
        elif has_ass:
            checks.append(
                ToolCheck(
                    "FFmpeg + FFprobe",
                    "WARN",
                    f"{ff} found (libass enabled), but `ffprobe` is missing (needed by HyperFrames & rea-video).",
                    "Install free FFmpeg (`winget install --id Gyan.FFmpeg.Essentials -e`).",
                )
            )
        else:
            checks.append(
                ToolCheck(
                    "FFmpeg + FFprobe",
                    "WARN",
                    f"{ff} found, but missing `ass` subtitle filter.",
                    "Install full free FFmpeg (`winget install --id Gyan.FFmpeg.Essentials -e` / `brew install ffmpeg`).",
                )
            )
    except Exception as exc:
        checks.append(
            ToolCheck(
                "FFmpeg + FFprobe",
                "MISSING",
                str(exc),
                "Install free FFmpeg (`winget install --id Gyan.FFmpeg.Essentials -e`) or `pip install imageio-ffmpeg`.",
            )
        )

    # 4. yt-dlp
    try:
        import yt_dlp  # noqa: F401

        checks.append(ToolCheck("yt-dlp", "OK", "Installed in Python environment (free reference downloader)"))
    except ImportError:
        checks.append(
            ToolCheck(
                "yt-dlp",
                "MISSING",
                "Not installed in .venv.",
                "Run `.venv/Scripts/pip.exe install yt-dlp`",
            )
        )

    # 5. Local Whisper (strictly offline, zero paid API)
    whisper_found = []
    for pkg, label in (
        ("pywhispercpp", "pywhispercpp (whisper.cpp)"),
        ("faster_whisper", "faster-whisper"),
        ("whisper", "openai-whisper (local)"),
    ):
        try:
            __import__(pkg)
            whisper_found.append(label)
        except ImportError:
            pass
    if whisper_found:
        checks.append(ToolCheck("Local Whisper", "OK", f"Installed: {', '.join(whisper_found)} (100% offline/free)"))
    else:
        checks.append(
            ToolCheck(
                "Local Whisper",
                "MISSING",
                "No local Whisper backend installed.",
                "Run `.venv/Scripts/pip.exe install pywhispercpp`",
            )
        )

    # 6. HyperFrames (Apache 2.0) + Three.js + Browser
    hf_bin = find_hyperframes_bin(root)
    three_dir = root / "node_modules" / "three"
    browser = find_browser_executable()
    if hf_bin and three_dir.is_dir() and browser:
        checks.append(
            ToolCheck(
                "HyperFrames + Three.js",
                "OK",
                f"HyperFrames CLI ({hf_bin.name}), Three.js installed, browser={browser.name} (Apache 2.0 / MIT)",
            )
        )
    elif hf_bin:
        missing_parts = []
        if not three_dir.is_dir():
            missing_parts.append("three (`npm.cmd install three`)")
        if not browser:
            missing_parts.append("Chrome/Edge for headless rendering")
        checks.append(
            ToolCheck(
                "HyperFrames + Three.js",
                "WARN",
                f"HyperFrames installed, missing: {', '.join(missing_parts)}.",
                "Run `npm.cmd install hyperframes three`",
            )
        )
    else:
        checks.append(
            ToolCheck(
                "HyperFrames + Three.js",
                "MISSING",
                "HyperFrames npm package is not installed.",
                "Run `npm.cmd install hyperframes three`",
            )
        )

    # 7. rea-video (open source, offline tools-only mode)
    rea_bin = find_rea_video_bin(root)
    rea_pkg = False
    try:
        import rea_video  # noqa: F401

        rea_pkg = True
    except ImportError:
        pass
    if rea_bin or rea_pkg:
        checks.append(
            ToolCheck(
                "rea-video (offline tools-only)",
                "OK",
                f"Installed ({rea_bin or 'Python package'}) — configured strictly in offline tools-only mode.",
            )
        )
    else:
        checks.append(
            ToolCheck(
                "rea-video (offline tools-only)",
                "WARN",
                "CLI package not installed on this Python version; using built-in offline shot-by-shot analyzer fallback.",
                "Optional on Python 3.10-3.14: `pip install git+https://github.com/JuneYaooo/rea-video`",
            )
        )

    # 8. Free AI Brain (Ollama / Free-Tier Gemini / Offline Local)
    hw = detect_hardware_and_ollama()
    tracker = FreeTierUsageTracker()
    usage = tracker.get_status()
    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if hw.can_run_ollama:
        checks.append(
            ToolCheck(
                "Free AI Brain",
                "OK",
                f"Local Ollama ready ({hw.ollama_models[0]} on {hw.total_ram_gb} GB RAM) — 100% free & unlimited.",
            )
        )
    elif has_gemini:
        checks.append(
            ToolCheck(
                "Free AI Brain",
                "OK",
                f"Free-tier Gemini API key detected ({usage['gemini_requests_today']}/{usage['gemini_daily_limit']} calls today). "
                f"Hardware: {hw.total_ram_gb} GB RAM ({hw.available_ram_gb} GB free).",
            )
        )
    else:
        checks.append(
            ToolCheck(
                "Free AI Brain",
                "WARN",
                f"Running in 100% free offline heuristic mode ({hw.reason})",
                "Optional free upgrade: add a free GEMINI_API_KEY to `.env` (aistudio.google.com/apikey, no card needed) "
                "or install free Ollama + `ollama pull qwen2.5:1.5b`.",
            )
        )

    # 9. Google Drive (Free Drive v3 OAuth)
    cred_file = Path(os.environ.get("GOOGLE_DRIVE_CREDENTIALS") or (root / "credentials.json"))
    tok_file = Path(os.environ.get("GOOGLE_DRIVE_TOKEN") or (root / "token.json"))
    if cred_file.is_file():
        tok_state = "signed in (token.json cached)" if tok_file.is_file() else "ready for first browser OAuth sign-in"
        checks.append(ToolCheck("Google Drive (Free API)", "OK", f"credentials.json found — {tok_state}"))
    else:
        checks.append(
            ToolCheck(
                "Google Drive (Free API)",
                "WARN",
                "credentials.json not added yet (optional — only needed for Drive link download/upload).",
                "Download free Desktop OAuth JSON from Google Cloud Console and save as `credentials.json`.",
            )
        )

    # 10. Manual Google Flow clips folder
    flow_dir = root / DEFAULT_FLOW_CLIPS_DIR
    if flow_dir.is_dir():
        clip_count = sum(1 for p in flow_dir.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"})
        checks.append(
            ToolCheck(
                "Google Flow Clips (/flow_clips)",
                "OK",
                f"Folder ready ({flow_dir}) — {clip_count} manual clip(s) currently present.",
            )
        )
    else:
        checks.append(
            ToolCheck(
                "Google Flow Clips (/flow_clips)",
                "WARN",
                "Folder not initialized yet (created automatically on first run).",
                "Will auto-create `flow_clips/` on startup.",
            )
        )

    # 11. Cost Guard self-test
    cg = audit_zero_cost_config(llm_provider="auto", whisper_backend="auto")
    if cg.passed:
        checks.append(
            ToolCheck(
                "Cost Guard (Zero Paid Services)",
                "OK",
                f"Active & passing ({len(cg.checked_services)} free services verified; paid APIs strictly blocked).",
            )
        )
    else:
        checks.append(
            ToolCheck(
                "Cost Guard (Zero Paid Services)",
                "MISSING",
                "; ".join(cg.violations),
                "Remove paid provider settings and use only free tools.",
            )
        )

    return DoctorReport(checks=checks)
