"""Swappable Free AI Brain: local Ollama (preferred when PC can run it) -> free-tier Gemini -> offline local."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
from dataclasses import dataclass
from typing import Any, List, Optional, Type, TypeVar

import requests
from pydantic import BaseModel

from reel_maker.cost_guard import (
    CostGuardError,
    FreeTierUsageTracker,
    assert_zero_cost_config,
)

T = TypeVar("T", bound=BaseModel)

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_FREE_GEMINI_MODEL = "gemini-4-hydrogen"


@dataclass(frozen=True)
class HardwareProfile:
    """System RAM and CPU capabilities used to decide whether local Ollama can run comfortably."""

    total_ram_gb: float
    available_ram_gb: float
    cpu_count: int
    ollama_installed: bool
    ollama_running: bool
    ollama_models: List[str]
    can_run_ollama: bool
    recommended_ollama_model: Optional[str]
    reason: str


def detect_hardware_and_ollama(ollama_host: Optional[str] = None) -> HardwareProfile:
    """Inspect system RAM/CPU and local Ollama server to determine if local LLM inference is viable."""
    total_gb = 0.0
    avail_gb = 0.0
    try:
        if os.name == "nt":
            class _MEM(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = _MEM()
            m.dwLength = ctypes.sizeof(_MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            total_gb = m.ullTotalPhys / (1024**3)
            avail_gb = m.ullAvailPhys / (1024**3)
        else:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_gb = (os.sysconf("SC_PHYS_PAGES") * page_size) / (1024**3)
            avail_gb = (os.sysconf("SC_AVPHYS_PAGES") * page_size) / (1024**3)
    except Exception:
        total_gb = 8.0
        avail_gb = 2.0

    cpus = os.cpu_count() or 2
    ollama_bin = shutil.which("ollama") is not None
    host = (ollama_host or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).rstrip("/")

    running = False
    models: List[str] = []
    try:
        resp = requests.get(f"{host}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            running = True
            payload = resp.json()
            models = [str(m.get("name", "")).strip() for m in payload.get("models", []) if m.get("name")]
    except Exception:
        running = False

    if total_gb >= 15.0:
        rec_model = "llama3.1:8b"
    elif total_gb >= 7.5:
        rec_model = "qwen2.5:1.5b"
    else:
        rec_model = None

    if running and models:
        can_run = True
        reason = f"Ollama is running locally with {len(models)} model(s) ({models[0]})."
    elif not ollama_bin:
        can_run = False
        reason = (
            f"Ollama is not installed ({total_gb:.1f} GB RAM, {avail_gb:.1f} GB free). "
            + (
                f"You can optionally install free Ollama + `{rec_model}`, or use a free-tier Gemini API key."
                if rec_model
                else "RAM is tight for local LLMs — use a free-tier Gemini API key or offline local mode."
            )
        )
    elif not running:
        can_run = False
        reason = "Ollama is installed but the local server is not running (start with `ollama serve`)."
    else:
        can_run = False
        reason = f"Ollama is running but no models are pulled yet (run `ollama pull {rec_model or 'qwen2.5:1.5b'}`)."

    return HardwareProfile(
        total_ram_gb=round(total_gb, 1),
        available_ram_gb=round(avail_gb, 1),
        cpu_count=cpus,
        ollama_installed=ollama_bin,
        ollama_running=running,
        ollama_models=models,
        can_run_ollama=can_run,
        recommended_ollama_model=rec_model,
        reason=reason,
    )


def _extract_json_block(raw: str) -> str:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        return cleaned[first : last + 1]
    return cleaned


class FreeAIBrain:
    """Swappable zero-cost LLM layer supporting local Ollama, free-tier Gemini (with quota guard), and offline local."""

    def __init__(
        self,
        provider: str = "auto",
        model: Optional[str] = None,
        ollama_host: Optional[str] = None,
        usage_tracker: Optional[FreeTierUsageTracker] = None,
    ) -> None:
        self.requested_provider = (provider or "auto").strip().lower()
        self.requested_model = model
        self.ollama_host = (ollama_host or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).rstrip("/")
        self.usage_tracker = usage_tracker or FreeTierUsageTracker()

        assert_zero_cost_config(
            llm_provider=self.requested_provider,
            llm_base_url=ollama_host,
            usage_tracker=self.usage_tracker,
        )

    def resolve_provider(self) -> tuple[str, str]:
        """Return `(active_provider, active_model)` using only free providers."""
        prov = self.requested_provider
        hw = detect_hardware_and_ollama(self.ollama_host)

        if prov == "ollama":
            if not hw.ollama_running:
                raise RuntimeError(
                    f"Ollama requested but not reachable at {self.ollama_host}. "
                    "Install free Ollama from https://ollama.com and run `ollama serve`."
                )
            chosen_model = self.requested_model or (hw.ollama_models[0] if hw.ollama_models else "qwen2.5:1.5b")
            return "ollama", chosen_model

        if prov == "gemini":
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise RuntimeError(
                    "GEMINI_API_KEY is not set in `.env`. Get a free API key at https://aistudio.google.com/apikey "
                    "(no credit card required), or use `--provider local` / Ollama."
                )
            self.usage_tracker.check_before_call("gemini")
            return "gemini", self.requested_model or os.environ.get("GEMINI_MODEL", DEFAULT_FREE_GEMINI_MODEL)

        if prov == "local":
            return "local", "offline-heuristic"

        # Auto selection: 1) Local Ollama if running & ready -> 2) Free-tier Gemini -> 3) Offline local
        if hw.can_run_ollama and hw.ollama_models:
            return "ollama", self.requested_model or hw.ollama_models[0]

        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            try:
                self.usage_tracker.check_before_call("gemini")
                return "gemini", self.requested_model or os.environ.get("GEMINI_MODEL", DEFAULT_FREE_GEMINI_MODEL)
            except CostGuardError as exc:
                print(f"[Free AI Brain] {exc} Falling back to offline local mode.")
                return "local", "offline-heuristic"

        return "local", "offline-heuristic"

    def generate_structured_json(
        self,
        system_instruction: str,
        user_prompt: str,
        schema_model: Type[T],
        operation: str = "structured_generation",
    ) -> T:
        """Call the active free LLM (Ollama or free-tier Gemini) and validate JSON against `schema_model`."""
        provider, model = self.resolve_provider()

        if provider == "ollama":
            schema_json = json.dumps(schema_model.model_json_schema(), indent=2)
            resp = requests.post(
                f"{self.ollama_host}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {
                            "role": "user",
                            "content": f"{user_prompt}\n\nReturn ONLY valid JSON matching this schema:\n{schema_json}",
                        },
                    ],
                },
                timeout=180,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            return schema_model.model_validate_json(_extract_json_block(content))

        if provider == "gemini":
            warn = self.usage_tracker.check_before_call("gemini")
            if warn:
                print(f"[Free Tier Warning] {warn}")

            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            client = genai.Client(api_key=api_key)
            interaction = client.interactions.create(
                model=model,
                system_instruction=system_instruction,
                input=user_prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema_model.model_json_schema(),
                },
            )
            est_tokens = (len(system_instruction) + len(user_prompt) + len(interaction.output_text or "")) // 4
            self.usage_tracker.record_call("gemini", operation=operation, estimated_tokens=est_tokens)
            return schema_model.model_validate_json(_extract_json_block(interaction.output_text or ""))

        raise RuntimeError("Offline 'local' mode uses deterministic heuristics rather than generate_structured_json.")
