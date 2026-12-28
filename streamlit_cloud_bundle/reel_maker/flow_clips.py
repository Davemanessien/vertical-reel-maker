"""Free manual Google Flow AI B-roll workflow.

STRICT RULE: Never automate Google Flow or use any unofficial API/scraper.
When a scene needs realistic AI B-roll footage, this module writes ready-to-paste
Google Flow prompts (with duration, aspect ratio, and target filename) into
/flow_clips/FLOW_PROMPTS.md + /flow_clips/flow_manifest.json and pauses.
Once the user drops the downloaded clips into /flow_clips, this module detects
them and maps them cleanly into the edit timeline.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from reel_maker.models import StoryAngle, StoryPlan

DEFAULT_FLOW_CLIPS_DIR = Path("flow_clips")
FLOW_PROMPTS_FILENAME = "FLOW_PROMPTS.md"
FLOW_MANIFEST_FILENAME = "flow_manifest.json"
SUPPORTED_CLIP_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".m4v")

# Visual/cinematic keywords that signal great B-roll opportunities in a transcript.
_VISUAL_CUE_KEYWORDS = (
    "phone", "scrolling", "desk", "morning", "microphone", "camera", "studio",
    "tripod", "lighting", "room", "screen", "followers", "audience", "creator",
    "work", "habit", "focus", "energy", "attention", "city", "ocean", "future",
    "money", "brain", "clock", "time", "computer", "laptop", "coffee",
)


class FlowClipRequest(BaseModel):
    """One AI B-roll clip requested for manual generation in Google Flow (free daily credits)."""

    clip_id: str
    story_index: int
    story_title: str
    expected_filename: str
    insert_at_seconds: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=2.0, le=8.0)
    aspect_ratio: str = "9:16"
    scene_context: str
    flow_prompt: str
    matched_local_path: Optional[str] = None


class FlowClipManifest(BaseModel):
    """Manifest of all requested Flow clips for a job and whether they are ready in /flow_clips."""

    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_video: str
    aspect_ratio: str = "9:16"
    flow_clips_dir: str
    prompts_markdown_path: str
    requests: List[FlowClipRequest] = Field(default_factory=list)

    @property
    def pending_requests(self) -> List[FlowClipRequest]:
        return [r for r in self.requests if not r.matched_local_path]

    @property
    def all_ready(self) -> bool:
        return len(self.pending_requests) == 0


def ensure_flow_clips_dir(flow_dir: Path = DEFAULT_FLOW_CLIPS_DIR) -> Path:
    """Create `/flow_clips` directory with a quick README hint if missing."""
    flow_dir = Path(flow_dir)
    flow_dir.mkdir(parents=True, exist_ok=True)
    readme = flow_dir / "README.txt"
    if not readme.exists():
        readme.write_text(
            "Drop your manually downloaded Google Flow AI video clips (.mp4 / .mov) into this folder.\n"
            "When the agent pauses for AI B-roll, open FLOW_PROMPTS.md, paste each prompt into\n"
            "Google Flow (https://labs.google/fx/tools/flow) using your free daily credits,\n"
            "download the clip with the filename listed in FLOW_PROMPTS.md, and resume the edit.\n",
            encoding="utf-8",
        )
    return flow_dir


def _build_cinematic_flow_prompt(
    story_title: str,
    scene_text: str,
    aspect_ratio: str,
    duration_seconds: float,
    style_hint: str = "",
) -> str:
    """Create a rich, ready-to-paste Google Flow video prompt grounded in the scene transcript."""
    cleaned = re.sub(r"\s+", " ", scene_text).strip()
    snippet = cleaned[:180].rstrip(" ,;:")
    framing = (
        "Vertical 9:16 framing, centered subject with clean headroom for captions"
        if aspect_ratio == "9:16"
        else f"{aspect_ratio} framing"
    )
    style_clause = f" Visual style: {style_hint}." if style_hint else ""
    return (
        f"Cinematic photorealistic B-roll shot illustrating: \"{snippet}\" (theme: {story_title}). "
        f"{framing}. Smooth natural camera push-in, shallow depth of field, soft dramatic rim lighting, "
        f"4K crisp textures, no text or watermarks in frame, {duration_seconds:.0f} seconds duration.{style_clause}"
    )


def plan_flow_clips_for_stories(
    story_plan: StoryPlan,
    source_video: str,
    flow_dir: Path = DEFAULT_FLOW_CLIPS_DIR,
    aspect_ratio: str = "9:16",
    style_hint: str = "",
    clips_per_story: int = 1,
    default_duration: float = 4.0,
) -> FlowClipManifest:
    """Decide which scenes need AI B-roll clips and generate ready-to-paste Google Flow prompts."""
    flow_dir = ensure_flow_clips_dir(flow_dir).resolve()
    requests: List[FlowClipRequest] = []

    for idx, story in enumerate(story_plan.stories, start=1):
        story_dur = max(4.0, story.total_duration)
        hook_end = story.hook_clip.duration if story.hook_clip is not None else 0.0
        # Place AI B-roll cleanly right after the opening hook (or ~30% into the story) for retention!
        for slot in range(max(1, clips_per_story)):
            if slot == 0:
                insert_at = round(min(max(2.5, hook_end + 0.5), max(1.0, story_dur - default_duration - 0.5)), 2)
            else:
                insert_at = round(min(story_dur * 0.65, max(1.0, story_dur - default_duration - 0.5)), 2)

            clip_dur = round(min(default_duration, max(2.5, story_dur - insert_at - 0.3)), 1)
            if clip_dur < 2.0:
                continue

            scene_ctx = story.summary or story.hook or story.title
            safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", story.title.lower()).strip("_")[:24] or f"story{idx}"
            expected_name = f"flow_{idx:02d}_{slot + 1:02d}_{safe_slug}.mp4"
            clip_id = f"story_{idx:02d}_clip_{slot + 1:02d}"

            prompt = _build_cinematic_flow_prompt(
                story_title=story.title,
                scene_text=scene_ctx,
                aspect_ratio=aspect_ratio,
                duration_seconds=clip_dur,
                style_hint=style_hint,
            )
            requests.append(
                FlowClipRequest(
                    clip_id=clip_id,
                    story_index=idx,
                    story_title=story.title,
                    expected_filename=expected_name,
                    insert_at_seconds=insert_at,
                    duration_seconds=clip_dur,
                    aspect_ratio=aspect_ratio,
                    scene_context=scene_ctx[:200],
                    flow_prompt=prompt,
                )
            )

    prompts_md_path = flow_dir / FLOW_PROMPTS_FILENAME
    manifest = FlowClipManifest(
        source_video=str(source_video),
        aspect_ratio=aspect_ratio,
        flow_clips_dir=str(flow_dir),
        prompts_markdown_path=str(prompts_md_path),
        requests=requests,
    )
    match_existing_flow_clips(manifest, flow_dir)
    save_flow_prompts_and_manifest(manifest, flow_dir)
    return manifest


def match_existing_flow_clips(
    manifest: FlowClipManifest,
    flow_dir: Path = DEFAULT_FLOW_CLIPS_DIR,
) -> FlowClipManifest:
    """Match any user-dropped video clips in `/flow_clips` to pending FlowClipRequests."""
    flow_dir = Path(flow_dir).resolve()
    if not flow_dir.is_dir():
        return manifest

    available_files = sorted(
        p for p in flow_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_CLIP_EXTS
    )
    by_lower_name = {p.name.lower(): p for p in available_files}
    by_stem = {p.stem.lower(): p for p in available_files}
    used_paths: set[Path] = set()

    # Pass 1: exact filename / stem / story-prefix match
    for req in manifest.requests:
        if req.matched_local_path and Path(req.matched_local_path).is_file():
            used_paths.add(Path(req.matched_local_path).resolve())
            continue
        req.matched_local_path = None
        exact = by_lower_name.get(req.expected_filename.lower())
        if exact and exact.resolve() not in used_paths:
            req.matched_local_path = str(exact.resolve())
            used_paths.add(exact.resolve())
            continue
        prefix = f"flow_{req.story_index:02d}"
        for p in available_files:
            if p.resolve() not in used_paths and p.stem.lower().startswith(prefix):
                req.matched_local_path = str(p.resolve())
                used_paths.add(p.resolve())
                break
        if req.matched_local_path:
            continue
        # Match by clip_id stem if user named it story_01_clip_01.mp4
        by_id = by_stem.get(req.clip_id.lower())
        if by_id and by_id.resolve() not in used_paths:
            req.matched_local_path = str(by_id.resolve())
            used_paths.add(by_id.resolve())

    # Pass 2: assign remaining unmatched clips dropped into /flow_clips in alphabetical order
    remaining_files = [p for p in available_files if p.resolve() not in used_paths]
    for req in manifest.requests:
        if not req.matched_local_path and remaining_files:
            chosen = remaining_files.pop(0)
            req.matched_local_path = str(chosen.resolve())
            used_paths.add(chosen.resolve())

    return manifest


def save_flow_prompts_and_manifest(
    manifest: FlowClipManifest,
    flow_dir: Path = DEFAULT_FLOW_CLIPS_DIR,
) -> tuple[Path, Path]:
    """Write ready-to-paste `FLOW_PROMPTS.md` and `flow_manifest.json` into `/flow_clips`."""
    flow_dir = ensure_flow_clips_dir(flow_dir).resolve()
    md_path = flow_dir / FLOW_PROMPTS_FILENAME
    json_path = flow_dir / FLOW_MANIFEST_FILENAME

    lines = [
        "# Google Flow AI B-Roll Prompts (Free Daily Credits — Manual)",
        "",
        "Generate each clip manually in **Google Flow** using your free daily credits, download the `.mp4`,",
        f"and drop the files into `{flow_dir}` with the filenames below, then resume your edit.",
        "",
        f"- **Source video:** `{manifest.source_video}`",
        f"- **Aspect ratio:** `{manifest.aspect_ratio}`",
        f"- **Status:** {len(manifest.requests) - len(manifest.pending_requests)}/{len(manifest.requests)} clips found in `/flow_clips`",
        "",
        "---",
        "",
    ]

    for idx, req in enumerate(manifest.requests, start=1):
        status = f"READY (`{Path(req.matched_local_path).name}`)" if req.matched_local_path else "PENDING — drop clip in `/flow_clips`"
        lines.extend(
            [
                f"## Clip {idx}: Story {req.story_index:02d} — {req.story_title}",
                "",
                f"- **Status:** {status}",
                f"- **Save downloaded file as:** `{req.expected_filename}`",
                f"- **Aspect Ratio:** `{req.aspect_ratio}`",
                f"- **Target Duration:** `{req.duration_seconds:.1f}s` (inserted at `{req.insert_at_seconds:.1f}s`)",
                "",
                "**Ready-to-paste Google Flow Prompt:**",
                "```text",
                req.flow_prompt,
                "```",
                "",
            ]
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path


def load_flow_manifest(flow_dir: Path = DEFAULT_FLOW_CLIPS_DIR) -> Optional[FlowClipManifest]:
    """Load an existing `flow_manifest.json` and refresh matches against `/flow_clips`."""
    flow_dir = Path(flow_dir).resolve()
    json_path = flow_dir / FLOW_MANIFEST_FILENAME
    if not json_path.is_file():
        return None
    manifest = FlowClipManifest.model_validate_json(json_path.read_text(encoding="utf-8"))
    match_existing_flow_clips(manifest, flow_dir)
    save_flow_prompts_and_manifest(manifest, flow_dir)
    return manifest
