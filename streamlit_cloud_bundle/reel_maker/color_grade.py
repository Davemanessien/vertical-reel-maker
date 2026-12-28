"""100% Free FFmpeg Color Grading Presets (cinematic looks using built-in eq, colorbalance, hue, unsharp, vignette)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ColorGradePreset:
    key: str
    label: str
    description: str
    ffmpeg_filter: str  # Empty string for 'none'


COLOR_GRADE_PRESETS: Dict[str, ColorGradePreset] = {
    "none": ColorGradePreset(
        key="none",
        label="Original (No Grade)",
        description="Keep the camera's original colors untouched.",
        ffmpeg_filter="",
    ),
    "cinematic_teal_orange": ColorGradePreset(
        key="cinematic_teal_orange",
        label="Cinematic Teal & Orange",
        description="Warm golden skin tones/highlights with cool cinematic shadows and crisp contrast.",
        ffmpeg_filter=(
            "eq=contrast=1.10:brightness=0.01:saturation=1.16:gamma=0.98,"
            "colorbalance=rs=-0.06:gs=0.02:bs=0.08:rm=0.03:gm=0.00:bm=-0.03:rh=0.07:gh=0.02:bh=-0.06,"
            "unsharp=5:5:0.45:5:5:0.0"
        ),
    ),
    "vibrant_social": ColorGradePreset(
        key="vibrant_social",
        label="Vibrant Social Pop",
        description="Bright, punchy colors and clean sharpness optimized for Instagram Reels, TikTok, and Shorts.",
        ffmpeg_filter="eq=contrast=1.12:brightness=0.02:saturation=1.26:gamma=1.02,unsharp=5:5:0.55:5:5:0.0",
    ),
    "warm_golden": ColorGradePreset(
        key="warm_golden",
        label="Warm Golden Hour",
        description="Cozy golden sunlight glow with soft warm highlights for events and outdoor scenes.",
        ffmpeg_filter=(
            "eq=contrast=1.07:brightness=0.02:saturation=1.15:gamma=1.02,"
            "colorbalance=rs=0.04:gs=0.01:bs=-0.05:rm=0.06:gm=0.02:bm=-0.05:rh=0.09:gh=0.04:bh=-0.07"
        ),
    ),
    "moody_film": ColorGradePreset(
        key="moody_film",
        label="Moody Film / Dark Luxury",
        description="Deep dramatic contrast, subtle cool matte shadows, and gentle film vignette.",
        ffmpeg_filter=(
            "eq=contrast=1.16:brightness=-0.03:saturation=0.84:gamma=0.94,"
            "colorbalance=rs=-0.03:gs=0.00:bs=0.05:rh=0.03:gh=0.01:bh=-0.03,"
            "vignette=PI/5"
        ),
    ),
    "crisp_clean": ColorGradePreset(
        key="crisp_clean",
        label="Crisp Studio Clean",
        description="Balanced exposure, subtle contrast boost, and crisp clarity for talking-head & event videos.",
        ffmpeg_filter="eq=contrast=1.07:brightness=0.025:saturation=1.08:gamma=1.01,unsharp=5:5:0.50:5:5:0.0",
    ),
    "bw_dramatic": ColorGradePreset(
        key="bw_dramatic",
        label="Dramatic Black & White",
        description="High-contrast monochrome cinema look with subtle vignette.",
        ffmpeg_filter="hue=s=0,eq=contrast=1.22:brightness=0.01:gamma=0.95,vignette=PI/5",
    ),
}

COLOR_GRADE_KEYS: List[str] = list(COLOR_GRADE_PRESETS.keys())


def normalize_color_grade(name: Optional[str]) -> str:
    """Normalize any preset key or friendly alias to a valid preset key (default 'none')."""
    if not name:
        return "none"
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if cleaned in COLOR_GRADE_PRESETS:
        return cleaned
    aliases = {
        "original": "none",
        "off": "none",
        "default": "none",
        "cinematic": "cinematic_teal_orange",
        "teal_orange": "cinematic_teal_orange",
        "teal_and_orange": "cinematic_teal_orange",
        "movie": "cinematic_teal_orange",
        "vibrant": "vibrant_social",
        "pop": "vibrant_social",
        "bright": "vibrant_social",
        "social": "vibrant_social",
        "warm": "warm_golden",
        "golden": "warm_golden",
        "golden_hour": "warm_golden",
        "sunset": "warm_golden",
        "moody": "moody_film",
        "film": "moody_film",
        "dark": "moody_film",
        "luxury": "moody_film",
        "crisp": "crisp_clean",
        "clean": "crisp_clean",
        "studio": "crisp_clean",
        "bw": "bw_dramatic",
        "b_w": "bw_dramatic",
        "black_and_white": "bw_dramatic",
        "black_white": "bw_dramatic",
        "monochrome": "bw_dramatic",
    }
    return aliases.get(cleaned, "none")


def get_color_grade_filter(name: Optional[str]) -> str:
    """Return the FFmpeg video filter chain for `name`, or empty string for 'none'."""
    key = normalize_color_grade(name)
    return COLOR_GRADE_PRESETS[key].ffmpeg_filter


def parse_color_grade_from_text(text: str) -> Optional[str]:
    """Infer a color grading preset from a natural typed or voice instruction, if mentioned."""
    low = (text or "").lower()
    if re.search(r"\b(no|without|remove|disable|turn\s+off)\s+(color\s*grad(?:e|ing)|filter|lut)\b", low):
        return "none"
    if re.search(r"\b(black\s+and\s+white|black\s*&\s*white|b&w|monochrome)\b", low):
        return "bw_dramatic"
    if re.search(r"\b(teal\s*(?:and|&)?\s*orange|cinematic\s+(?:color|grade|grading|look)|blockbuster)\b", low):
        return "cinematic_teal_orange"
    if re.search(r"\b(warm\s+golden|golden\s+hour|warm\s+(?:color|grade|grading|tone|look)|sunset\s+look)\b", low):
        return "warm_golden"
    if re.search(r"\b(moody|dark\s+luxury|film\s+(?:look|grade|grading)|dramatic\s+dark)\b", low):
        return "moody_film"
    if re.search(r"\b(vibrant|punchy\s+color|social\s+pop|colorful|pop\s+color)\b", low):
        return "vibrant_social"
    if re.search(r"\b(crisp\s+studio|clean\s+(?:color|grade|grading|look)|studio\s+look)\b", low):
        return "crisp_clean"
    if re.search(r"\b(color\s*grad(?:e|ing)|add\s+color|grade\s+(?:the\s+)?video|cinematic)\b", low):
        return "cinematic_teal_orange"
    return None
