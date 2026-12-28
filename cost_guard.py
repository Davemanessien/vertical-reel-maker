"""Zero-Cost Guard & Free-Tier Usage Counter.

HARD RULE: Never allow any paid API, paid service, or paid plan.
Runs at startup and before every job to confirm every configured service is 100% free.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

DEFAULT_USAGE_FILE = Path("outputs") / "free_usage_counter.json"

# Conservative free-tier safety caps (well below Gemini AI Studio free limits so you are never charged).
DEFAULT_GEMINI_FREE_DAILY_LIMIT = 200
DEFAULT_GEMINI_FREE_RPM_LIMIT = 10
DEFAULT_WARNING_RATIO = 0.80

ALLOWED_FREE_LLM_PROVIDERS = frozenset({"auto", "ollama", "gemini", "local"})
ALLOWED_FREE_WHISPER_BACKENDS = frozenset(
    {"auto", "pywhispercpp", "faster-whisper", "openai-whisper"}
)
ALLOWED_FREE_RENDERERS = frozenset({"auto", "hyperframes", "ffmpeg"})

BLOCKED_PAID_PROVIDERS = frozenset(
    {
        "openai",
        "openai-api",
        "anthropic",
        "claude",
        "cohere",
        "mistral",
        "replicate",
        "runway",
        "elevenlabs",
        "heygen-api",
        "pika",
        "kling",
        "sora",
    }
)

LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


class CostGuardError(RuntimeError):
    """Raised when a paid service or over-quota API call is blocked by Cost Guard."""


@dataclass
class CostGuardReport:
    """Result of a startup or pre-job zero-cost audit."""

    passed: bool
    checked_services: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)


class FreeTierUsageTracker:
    """Tracks daily and per-minute free-tier API calls and stops before limits are exceeded."""

    def __init__(
        self,
        usage_file: Path = DEFAULT_USAGE_FILE,
        daily_limit: Optional[int] = None,
        rpm_limit: Optional[int] = None,
        warning_ratio: float = DEFAULT_WARNING_RATIO,
    ) -> None:
        self.usage_file = Path(usage_file)
        self.daily_limit = int(
            daily_limit
            if daily_limit is not None
            else os.environ.get("FREE_GEMINI_DAILY_LIMIT", DEFAULT_GEMINI_FREE_DAILY_LIMIT)
        )
        self.rpm_limit = int(
            rpm_limit
            if rpm_limit is not None
            else os.environ.get("FREE_GEMINI_RPM_LIMIT", DEFAULT_GEMINI_FREE_RPM_LIMIT)
        )
        self.warning_ratio = warning_ratio

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load(self) -> Dict[str, Any]:
        today = self._today_utc()
        if self.usage_file.is_file():
            try:
                data = json.loads(self.usage_file.read_text(encoding="utf-8"))
                if data.get("date") == today:
                    return data
            except Exception:
                pass
        return {
            "date": today,
            "gemini_requests": 0,
            "gemini_estimated_tokens": 0,
            "recent_timestamps": [],
            "operations": [],
        }

    def _save(self, data: Dict[str, Any]) -> None:
        self.usage_file.parent.mkdir(parents=True, exist_ok=True)
        self.usage_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get_status(self) -> Dict[str, Any]:
        data = self._load()
        used = int(data.get("gemini_requests", 0))
        remaining = max(0, self.daily_limit - used)
        now = time.time()
        recent = [ts for ts in data.get("recent_timestamps", []) if now - float(ts) < 60.0]
        return {
            "date": data["date"],
            "gemini_requests_today": used,
            "gemini_daily_limit": self.daily_limit,
            "gemini_remaining_today": remaining,
            "gemini_requests_last_minute": len(recent),
            "gemini_rpm_limit": self.rpm_limit,
            "gemini_estimated_tokens_today": int(data.get("gemini_estimated_tokens", 0)),
        }

    def check_before_call(self, service: str = "gemini") -> Optional[str]:
        """Raise CostGuardError if calling `service` would exceed free-tier safety caps; return warning if near cap."""
        if service != "gemini":
            return None

        data = self._load()
        used = int(data.get("gemini_requests", 0))
        if used >= self.daily_limit:
            raise CostGuardError(
                f"FREE-TIER SAFETY STOP: Today's Gemini free-tier request cap "
                f"({used}/{self.daily_limit} calls) has been reached. "
                "Stopping so you are never charged. Switch to local Ollama or offline `local` mode, "
                "or wait until tomorrow (UTC midnight)."
            )

        now = time.time()
        recent = [ts for ts in data.get("recent_timestamps", []) if now - float(ts) < 60.0]
        if len(recent) >= self.rpm_limit:
            raise CostGuardError(
                f"FREE-TIER RATE LIMIT GUARD: {len(recent)}/{self.rpm_limit} Gemini calls "
                "in the last 60 seconds. Wait 1 minute before retrying so you stay inside the free tier."
            )

        if used >= int(self.daily_limit * self.warning_ratio):
            remaining = self.daily_limit - used
            return (
                f"Free-tier usage warning: {used}/{self.daily_limit} Gemini calls used today "
                f"({remaining} remaining before automatic safety stop)."
            )
        return None

    def record_call(self, service: str, operation: str, estimated_tokens: int = 0) -> None:
        """Record a completed free-tier call after verifying quota."""
        if service != "gemini":
            return
        data = self._load()
        now = time.time()
        recent = [ts for ts in data.get("recent_timestamps", []) if now - float(ts) < 60.0]
        recent.append(now)
        data["gemini_requests"] = int(data.get("gemini_requests", 0)) + 1
        data["gemini_estimated_tokens"] = int(data.get("gemini_estimated_tokens", 0)) + max(0, int(estimated_tokens))
        data["recent_timestamps"] = recent
        ops = list(data.get("operations", []))
        ops.append(
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "operation": operation,
                "estimated_tokens": estimated_tokens,
            }
        )
        data["operations"] = ops[-100:]
        self._save(data)


def _is_localhost_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    return host in LOCALHOST_HOSTS


def audit_zero_cost_config(
    llm_provider: str = "auto",
    whisper_backend: str = "auto",
    llm_base_url: Optional[str] = None,
    renderer: str = "auto",
    rea_video_vlm: bool = False,
    usage_tracker: Optional[FreeTierUsageTracker] = None,
) -> CostGuardReport:
    """Verify every configured service is strictly on the free-only allowlist."""
    report = CostGuardReport(passed=True)

    # 1. LLM Provider check
    prov = (llm_provider or "auto").strip().lower()
    if prov in BLOCKED_PAID_PROVIDERS or prov not in ALLOWED_FREE_LLM_PROVIDERS:
        report.violations.append(
            f"Blocked paid/unapproved LLM provider '{llm_provider}'. "
            f"Free-only allowed providers: {sorted(ALLOWED_FREE_LLM_PROVIDERS)}."
        )
    else:
        report.checked_services.append(f"llm:{prov} (free)")

    # 2. Custom base URL check (must be localhost Ollama only — never a paid cloud proxy!)
    effective_base_url = llm_base_url or os.environ.get("OLLAMA_HOST")
    if llm_base_url and not _is_localhost_url(llm_base_url):
        report.violations.append(
            f"Blocked non-local LLM endpoint '{llm_base_url}'. "
            "Only localhost endpoints (e.g., http://localhost:11434 for Ollama) are permitted."
        )
    elif effective_base_url and _is_localhost_url(effective_base_url):
        report.checked_services.append(f"ollama-local:{effective_base_url} (free)")

    # 3. Whisper backend check (local only — cloud OpenAI Whisper API is paid & blocked!)
    wb = (whisper_backend or "auto").strip().lower()
    if wb in BLOCKED_PAID_PROVIDERS or wb not in ALLOWED_FREE_WHISPER_BACKENDS:
        report.violations.append(
            f"Blocked paid/unapproved Whisper backend '{whisper_backend}'. "
            "Only local offline Whisper backends (pywhispercpp, faster-whisper, openai-whisper) are allowed."
        )
    else:
        report.checked_services.append(f"whisper:{wb} (local free)")

    # 4. Renderer check
    rend = (renderer or "auto").strip().lower()
    if rend not in ALLOWED_FREE_RENDERERS:
        report.violations.append(
            f"Blocked unapproved renderer '{renderer}'. Allowed free renderers: {sorted(ALLOWED_FREE_RENDERERS)}."
        )
    else:
        report.checked_services.append(f"renderer:{rend} (HyperFrames Apache 2.0 / FFmpeg)")

    # 5. rea-video offline tools-only check
    if rea_video_vlm:
        report.violations.append(
            "Blocked paid VLM mode for rea-video. rea-video MUST run in offline tools-only mode."
        )
    else:
        report.checked_services.append("rea-video:offline-tools-only (free)")

    # 6. Warn if user accidentally has a paid OPENAI_API_KEY in env (never used!)
    if os.environ.get("OPENAI_API_KEY"):
        report.warnings.append(
            "OPENAI_API_KEY is present in your environment, but Cost Guard strictly ignores/blocks "
            "paid OpenAI calls. Only Ollama (local), Gemini free tier, or offline local mode will run."
        )

    # 7. Check Gemini free-tier quota if Gemini is selected or active
    tracker = usage_tracker or FreeTierUsageTracker()
    if prov == "gemini" or (prov == "auto" and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))):
        try:
            warn = tracker.check_before_call("gemini")
            if warn:
                report.warnings.append(warn)
            status = tracker.get_status()
            report.checked_services.append(
                f"gemini-free-tier:{status['gemini_requests_today']}/{status['gemini_daily_limit']} today"
            )
        except CostGuardError as exc:
            if prov == "gemini":
                report.violations.append(str(exc))
            else:
                report.warnings.append(str(exc) + " Falling back to free local mode.")

    # 8. Always-free core tools
    report.checked_services.extend(
        [
            "ffmpeg (open source)",
            "yt-dlp (open source)",
            "google-drive-v3-api (free personal OAuth)",
            "google-flow (manual free daily credits only — no automation)",
        ]
    )

    report.passed = len(report.violations) == 0
    return report


def assert_zero_cost_config(
    llm_provider: str = "auto",
    whisper_backend: str = "auto",
    llm_base_url: Optional[str] = None,
    renderer: str = "auto",
    rea_video_vlm: bool = False,
    usage_tracker: Optional[FreeTierUsageTracker] = None,
) -> CostGuardReport:
    """Run zero-cost audit and raise CostGuardError immediately if any paid service is configured."""
    report = audit_zero_cost_config(
        llm_provider=llm_provider,
        whisper_backend=whisper_backend,
        llm_base_url=llm_base_url,
        renderer=renderer,
        rea_video_vlm=rea_video_vlm,
        usage_tracker=usage_tracker,
    )
    for w in report.warnings:
        print(f"[Cost Guard Warning] {w}")
    if not report.passed:
        reasons = "\n  - ".join(report.violations)
        raise CostGuardError(
            f"COST GUARD BLOCKED EXECUTION (ZERO PAID SERVICES RULE):\n  - {reasons}"
        )
    return report
