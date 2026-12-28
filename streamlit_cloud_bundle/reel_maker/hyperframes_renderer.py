"""HyperFrames (Apache 2.0) + Three.js deterministic HTML5/WebGL reel renderer.

Authors a declarative HyperFrames HTML composition containing:
- Trimmed & stitched source footage (plus any manually dropped /flow_clips B-roll)
- Deterministic Three.js 3D motion-graphics overlay (floating 3D wireframe accents & kinetic particles)
- Styled opening hook banner + active-word kinetic captions driven by StyleProfile
- Renders via the open-source HyperFrames CLI when available, with automatic temp cleanup
  and clean fallback to FFmpeg high-bitrate H.264 if headless Chrome is unavailable.
"""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional

from reel_maker.doctor import find_browser_executable, find_hyperframes_bin
from reel_maker.ffmpeg_utils import MediaInfo, build_ffmpeg_env, get_ffmpeg_path, get_ffprobe_path
from reel_maker.models import CaptionEvent, StoryAngle
from reel_maker.renderer import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_BUFSIZE,
    DEFAULT_MAXRATE,
    DEFAULT_VIDEO_BITRATE,
    render_vertical_reel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def generate_hyperframes_composition(
    output_html_path: Path,
    base_video_relpath: str,
    duration: float,
    width: int,
    height: int,
    fps: int,
    caption_events: List[CaptionEvent],
    hook_caption: Optional[str] = None,
    hook_duration: float = 0.0,
    font_name: str = "Arial",
    font_size: int = 74,
    primary_color_hex: str = "#FFFFFF",
    highlight_color_hex: str = "#FFEA00",
    outline_color_hex: str = "#000000",
    position: str = "bottom",
    uppercase: bool = True,
    enable_3d_motion: bool = True,
    three_js_src: Optional[str] = None,
    composition_id: str = "reel-composition",
) -> Path:
    """Write a deterministic HyperFrames (Apache 2.0) HTML composition with Three.js 3D motion graphics."""
    output_html_path = Path(output_html_path)
    output_html_path.parent.mkdir(parents=True, exist_ok=True)

    cues_payload: List[dict[str, Any]] = []
    for ev in caption_events:
        cues_payload.append(
            {
                "start": round(ev.start, 3),
                "end": round(ev.end, 3),
                "text": ev.text.upper() if uppercase else ev.text,
                "words": [
                    {
                        "word": w.word.upper() if uppercase else w.word,
                        "start": round(w.start, 3),
                        "end": round(w.end, 3),
                    }
                    for w in ev.words
                ],
            }
        )

    pos_css = {
        "top": "top: 10%; bottom: auto;",
        "middle": "top: 50%; transform: translateY(-50%);",
        "bottom": "bottom: 14%; top: auto;",
    }.get(position.lower().strip(), "bottom: 14%; top: auto;")
    hook_pos_css = "bottom: 16%;" if position.lower().strip() == "top" else "top: 11%;"

    if three_js_src and three_js_src.endswith(".module.js"):
        three_tag = (
            '<script type="module">\n'
            f'    import * as THREE from {json.dumps(three_js_src)};\n'
            '    window.THREE = THREE;\n'
            '    if (typeof window.__INIT_THREE_SCENE__ === "function") window.__INIT_THREE_SCENE__();\n'
            "  </script>"
        )
    elif three_js_src:
        three_tag = f'<script src="{html.escape(three_js_src)}"></script>'
    else:
        three_tag = ""

    escaped_hook = html.escape((hook_caption or "").strip().upper())
    cues_json = json.dumps(cues_payload)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>HyperFrames Reel — {html.escape(composition_id)}</title>
  {three_tag}
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: {width}px;
      height: {height}px;
      overflow: hidden;
      background: #000;
      font-family: "{html.escape(font_name)}", Arial, sans-serif;
    }}
    #root {{
      position: relative;
      width: {width}px;
      height: {height}px;
      overflow: hidden;
    }}
    #bg-video {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
    }}
    #three-layer {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      opacity: 0.72;
    }}
    #hook-banner {{
      position: absolute;
      left: 60px;
      right: 60px;
      {hook_pos_css}
      text-align: center;
      font-size: {max(68, int(font_size * 1.15))}px;
      font-weight: 900;
      line-height: 1.1;
      color: {html.escape(highlight_color_hex)};
      background: rgba(0, 0, 0, 0.78);
      border: 4px solid {html.escape(highlight_color_hex)};
      border-radius: 22px;
      padding: 20px 28px;
      text-shadow: 0 4px 14px rgba(0, 0, 0, 0.9);
      display: none;
    }}
    #caption-bar {{
      position: absolute;
      left: 60px;
      right: 60px;
      {pos_css}
      text-align: center;
      font-size: {font_size}px;
      font-weight: 900;
      line-height: 1.15;
      color: {html.escape(primary_color_hex)};
      -webkit-text-stroke: 3px {html.escape(outline_color_hex)};
      paint-order: stroke fill;
      text-shadow: 0 5px 14px rgba(0, 0, 0, 0.85);
    }}
    .word-active {{
      color: {html.escape(highlight_color_hex)};
      display: inline-block;
      transform: scale(1.06);
    }}
  </style>
</head>
<body>
  <div id="root"
       data-composition-id="{html.escape(composition_id)}"
       data-width="{width}"
       data-height="{height}"
       data-duration="{duration:.3f}"
       data-fps="{fps}">
    <video id="bg-video" src="{html.escape(base_video_relpath)}" data-start="0" data-duration="{duration:.3f}" muted playsinline></video>
    <canvas id="three-layer" width="{width}" height="{height}"></canvas>
    <div id="hook-banner">{escaped_hook}</div>
    <div id="caption-bar"></div>
  </div>
  <script>
    const CUES = {cues_json};
    const HOOK_TEXT = {json.dumps((hook_caption or "").strip().upper())};
    const HOOK_DURATION = {hook_duration:.3f};
    const ENABLE_3D = {"true" if enable_3d_motion else "false"};
    const WIDTH = {width};
    const HEIGHT = {height};

    // Deterministic Three.js 3D motion-graphics overlay (subtle rotating 3D torus accent + particles).
    let renderer = null, scene = null, camera = null, ringMesh = null, particles = null;
    function initThreeScene() {{
      if (renderer || !ENABLE_3D || typeof window.THREE === "undefined") return;
      try {{
        const canvas = document.getElementById("three-layer");
        renderer = new THREE.WebGLRenderer({{ canvas, alpha: true, antialias: true }});
        renderer.setSize(WIDTH, HEIGHT, false);
        scene = new THREE.Scene();
        camera = new THREE.PerspectiveCamera(45, WIDTH / HEIGHT, 0.1, 100);
        camera.position.z = 8;

        const geo = new THREE.TorusGeometry(2.3, 0.04, 16, 80);
        const mat = new THREE.MeshBasicMaterial({{
          color: "{html.escape(highlight_color_hex)}",
          transparent: true,
          opacity: 0.35,
          wireframe: true
        }});
        ringMesh = new THREE.Mesh(geo, mat);
        ringMesh.position.set(0, 2.2, 0);
        scene.add(ringMesh);

        const pCount = 60;
        const pos = new Float32Array(pCount * 3);
        for (let i = 0; i < pCount; i++) {{
          pos[i * 3] = ((i * 73) % 100) / 10 - 5;
          pos[i * 3 + 1] = ((i * 41) % 100) / 10 - 5;
          pos[i * 3 + 2] = -2 - ((i * 19) % 40) / 10;
        }}
        const pGeo = new THREE.BufferGeometry();
        pGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        const pMat = new THREE.PointsMaterial({{
          color: "{html.escape(primary_color_hex)}",
          size: 0.09,
          transparent: true,
          opacity: 0.45
        }});
        particles = new THREE.Points(pGeo, pMat);
        scene.add(particles);
      }} catch (err) {{
        renderer = null;
      }}
    }}
    window.__INIT_THREE_SCENE__ = initThreeScene;
    initThreeScene();

    function renderAtTime(t) {{
      initThreeScene();
      const hookEl = document.getElementById("hook-banner");
      if (HOOK_TEXT && HOOK_DURATION > 0.2 && t <= HOOK_DURATION) {{
        hookEl.style.display = "block";
        const pop = t < 0.25 ? (0.85 + 0.18 * (t / 0.25)) : 1.0;
        hookEl.style.transform = `scale(${{pop.toFixed(3)}})`;
      }} else {{
        hookEl.style.display = "none";
      }}

      const capEl = document.getElementById("caption-bar");
      const activeCue = CUES.find(c => t >= c.start && t <= c.end);
      if (!activeCue) {{
        capEl.innerHTML = "";
      }} else if (activeCue.words && activeCue.words.length > 0) {{
        capEl.innerHTML = activeCue.words.map(w => {{
          const isCurrent = t >= w.start && t <= w.end;
          return isCurrent ? `<span class="word-active">${{w.word}}</span>` : w.word;
        }}).join(" ");
      }} else {{
        capEl.textContent = activeCue.text;
      }}

      if (renderer && scene && camera) {{
        if (ringMesh) {{
          ringMesh.rotation.x = t * 0.65;
          ringMesh.rotation.y = t * 0.95;
          const pulse = t < HOOK_DURATION ? 1.15 : 0.95 + 0.08 * Math.sin(t * 2.0);
          ringMesh.scale.set(pulse, pulse, pulse);
        }}
        if (particles) {{
          particles.rotation.y = t * 0.15;
          particles.position.y = Math.sin(t * 0.8) * 0.25;
        }}
        renderer.render(scene, camera);
      }}
    }}

    // Hook into HyperFrames deterministic timeline clock and video seek/playback events.
    window.__HYPERFRAMES_RENDER_FRAME__ = renderAtTime;
    const vid = document.getElementById("bg-video");
    vid.addEventListener("timeupdate", () => renderAtTime(vid.currentTime || 0));
    vid.addEventListener("seeked", () => renderAtTime(vid.currentTime || 0));
    renderAtTime(0);
  </script>
</body>
</html>
"""
    output_html_path.write_text(doc, encoding="utf-8")
    return output_html_path


def render_reel_with_hyperframes(
    source_video: Path,
    story: StoryAngle,
    output_path: Path,
    media_info: MediaInfo,
    caption_events: List[CaptionEvent],
    ass_path: Optional[Path] = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crop_mode: str = "center",
    max_duration: float = 90.0,
    crf: Optional[int] = None,
    preset: str = "medium",
    video_bitrate: str = DEFAULT_VIDEO_BITRATE,
    maxrate: str = DEFAULT_MAXRATE,
    bufsize: str = DEFAULT_BUFSIZE,
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE,
    hook_caption: Optional[str] = None,
    hook_duration: float = 0.0,
    is_cold_open_hook: bool = False,
    enable_hook_zoom: bool = True,
    enable_hook_sfx: bool = True,
    enable_auto_zoom: bool = True,
    zoom_pattern: str = "dynamic_mix",
    beat_interval_seconds: Optional[float] = None,
    min_zoom: float = 1.00,
    max_zoom: float = 1.20,
    transition_type: str = "hard_cut",
    transition_duration: float = 0.0,
    bg_music_enabled: bool = False,
    bg_music_volume_db: float = -20.0,
    bg_music_energy: str = "subtle",
    bg_music_tempo_bpm: Optional[float] = None,
    bg_music_track_path: Optional[Path] = None,
    flow_broll_clips: Optional[List[tuple[Path, float, float]]] = None,
    color_grade: str = "none",
    font_name: str = "Arial",
    font_size: int = 74,
    primary_color_hex: str = "#FFFFFF",
    highlight_color_hex: str = "#FFEA00",
    outline_color_hex: str = "#000000",
    caption_position: str = "bottom",
    caption_uppercase: bool = True,
    enable_3d_motion: bool = True,
    renderer_preference: str = "auto",
    project_root: Path = REPO_ROOT,
) -> tuple[Path, str, Path]:
    """Render reel using HyperFrames (Apache 2.0) + Three.js, saving composition.html and cleaning up temp files.

    Returns `(output_mp4_path, engine_used, composition_html_path)`.
    """
    output_path = Path(output_path)
    story_dir = output_path.parent
    story_dir.mkdir(parents=True, exist_ok=True)
    comp_html_path = story_dir / "composition.html"

    expected_duration = min(max_duration, story.total_duration)
    three_build = project_root / "node_modules" / "three" / "build"
    three_esm = three_build / "three.module.js"
    three_core = three_build / "three.core.js"
    three_umd = three_build / "three.min.js"

    # Always author the deterministic HyperFrames + Three.js composition in the story folder.
    generate_hyperframes_composition(
        output_html_path=comp_html_path,
        base_video_relpath="reel.mp4",
        duration=expected_duration,
        width=width,
        height=height,
        fps=fps,
        caption_events=caption_events,
        hook_caption=hook_caption,
        hook_duration=hook_duration,
        font_name=font_name,
        font_size=font_size,
        primary_color_hex=primary_color_hex,
        highlight_color_hex=highlight_color_hex,
        outline_color_hex=outline_color_hex,
        position=caption_position,
        uppercase=caption_uppercase,
        enable_3d_motion=enable_3d_motion,
        three_js_src=three_esm.as_uri() if three_esm.is_file() else (three_umd.as_uri() if three_umd.is_file() else None),
        composition_id=story_dir.name,
    )

    hf_bin = find_hyperframes_bin(project_root)
    browser = find_browser_executable()
    has_ffprobe = get_ffprobe_path() is not None
    try_hyperframes = (
        renderer_preference in {"auto", "hyperframes"}
        and hf_bin is not None
        and browser is not None
        and has_ffprobe
    )

    if try_hyperframes and hf_bin is not None:
        with tempfile.TemporaryDirectory(prefix="reel_maker_hf_") as tmpdir:
            tmp = Path(tmpdir)
            base_clip = tmp / "base_clip.mp4"
            # Step 1: Prepare clean stitched + Flow-spliced + zoomed base clip + mixed audio via FFmpeg.
            render_vertical_reel(
                source_video=source_video,
                story=story,
                output_path=base_clip,
                media_info=media_info,
                ass_path=None,  # HyperFrames renders styled captions + Three.js 3D motion graphics!
                width=width,
                height=height,
                fps=fps,
                crop_mode=crop_mode,
                max_duration=max_duration,
                crf=crf,
                preset="fast",
                video_bitrate=video_bitrate,
                maxrate=maxrate,
                bufsize=bufsize,
                audio_bitrate=audio_bitrate,
                hook_duration=hook_duration,
                is_cold_open_hook=is_cold_open_hook,
                enable_hook_zoom=enable_hook_zoom,
                enable_hook_sfx=enable_hook_sfx,
                enable_auto_zoom=enable_auto_zoom,
                zoom_pattern=zoom_pattern,
                beat_interval_seconds=beat_interval_seconds,
                min_zoom=min_zoom,
                max_zoom=max_zoom,
                transition_type=transition_type,
                transition_duration=transition_duration,
                bg_music_enabled=bg_music_enabled,
                bg_music_volume_db=bg_music_volume_db,
                bg_music_energy=bg_music_energy,
                bg_music_tempo_bpm=bg_music_tempo_bpm,
                bg_music_track_path=bg_music_track_path,
                flow_broll_clips=flow_broll_clips,
                color_grade=color_grade,
            )

            tmp_html = tmp / "index.html"
            if three_esm.is_file():
                shutil.copy2(three_esm, tmp / "three.module.js")
                if three_core.is_file():
                    shutil.copy2(three_core, tmp / "three.core.js")
                local_three = "./three.module.js"
            elif three_umd.is_file():
                shutil.copy2(three_umd, tmp / "three.min.js")
                local_three = "three.min.js"
            else:
                local_three = None

            generate_hyperframes_composition(
                output_html_path=tmp_html,
                base_video_relpath="base_clip.mp4",
                duration=expected_duration,
                width=width,
                height=height,
                fps=fps,
                caption_events=caption_events,
                hook_caption=hook_caption,
                hook_duration=hook_duration,
                font_name=font_name,
                font_size=font_size,
                primary_color_hex=primary_color_hex,
                highlight_color_hex=highlight_color_hex,
                outline_color_hex=outline_color_hex,
                position=caption_position,
                uppercase=caption_uppercase,
                enable_3d_motion=enable_3d_motion,
                three_js_src=local_three,
                composition_id=story_dir.name,
            )

            hf_raw_out = tmp / "hf_rendered.mp4"
            ffmpeg_exe = Path(get_ffmpeg_path())
            env = build_ffmpeg_env(shim_dir=tmp / "bin")
            env["HYPERFRAMES_RENDER_LOCK"] = "off"
            if browser is not None:
                env["HYPERFRAMES_BROWSER_PATH"] = str(browser)
                env["CHROME_PATH"] = str(browser)
                env["PUPPETEER_EXECUTABLE_PATH"] = str(browser)

            hf_cmd = [
                str(hf_bin),
                "render",
                str(tmp),
                "-o",
                str(hf_raw_out),
                "--fps",
                str(fps),
                "--video-bitrate",
                video_bitrate,
                "--low-memory-mode",
                "--frames-cache-dir",
                "off",
                "--no-wait",
                "--quiet",
            ]
            hf_res = subprocess.run(
                hf_cmd,
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if hf_res.returncode == 0 and hf_raw_out.is_file() and hf_raw_out.stat().st_size > 10_000:
                # Mux HyperFrames video with the pristine high-bitrate audio mix from base_clip.mp4.
                mux_cmd = [
                    str(ffmpeg_exe),
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(hf_raw_out),
                    "-i",
                    str(base_clip),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "libx264",
                    "-profile:v",
                    "high",
                    "-level:v",
                    "4.2",
                    "-preset",
                    preset,
                    "-b:v",
                    video_bitrate,
                    "-maxrate",
                    maxrate,
                    "-bufsize",
                    bufsize,
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-c:a",
                    "aac",
                    "-b:a",
                    audio_bitrate,
                    "-shortest",
                    str(output_path),
                ]
                mux_res = subprocess.run(mux_cmd, capture_output=True, text=True)
                if mux_res.returncode == 0 and output_path.is_file():
                    return output_path, "hyperframes+three.js", comp_html_path

            # If explicit hyperframes failed, log concise note and fall through cleanly to FFmpeg.
            err_tail = (hf_res.stderr or hf_res.stdout or "").strip().splitlines()[-3:]
            print(
                f"      Note: HyperFrames CLI render skipped ({' | '.join(err_tail) or 'non-zero exit'}); "
                "using 1080p high-bitrate FFmpeg renderer (composition.html saved)."
            )

    # Reliable 1080p high-bitrate H.264 FFmpeg render (still includes Flow B-roll, hook zoom/SFX, auto-zoom, captions, music).
    render_vertical_reel(
        source_video=source_video,
        story=story,
        output_path=output_path,
        media_info=media_info,
        ass_path=ass_path,
        width=width,
        height=height,
        fps=fps,
        crop_mode=crop_mode,
        max_duration=max_duration,
        crf=crf,
        preset=preset,
        video_bitrate=video_bitrate,
        maxrate=maxrate,
        bufsize=bufsize,
        audio_bitrate=audio_bitrate,
        hook_duration=hook_duration,
        is_cold_open_hook=is_cold_open_hook,
        enable_hook_zoom=enable_hook_zoom,
        enable_hook_sfx=enable_hook_sfx,
        enable_auto_zoom=enable_auto_zoom,
        zoom_pattern=zoom_pattern,
        beat_interval_seconds=beat_interval_seconds,
        min_zoom=min_zoom,
        max_zoom=max_zoom,
        transition_type=transition_type,
        transition_duration=transition_duration,
        bg_music_enabled=bg_music_enabled,
        bg_music_volume_db=bg_music_volume_db,
        bg_music_energy=bg_music_energy,
        bg_music_tempo_bpm=bg_music_tempo_bpm,
        bg_music_track_path=bg_music_track_path,
        flow_broll_clips=flow_broll_clips,
        color_grade=color_grade,
    )
    return output_path, "ffmpeg-1080p+hyperframes-project", comp_html_path
