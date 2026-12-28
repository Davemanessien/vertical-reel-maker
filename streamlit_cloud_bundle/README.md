# Vertical Reel Maker — 100% Free Zero-Cost AI Video Agent

Turn long videos (up to 1+ hour, processed in memory-safe chunks) or Google Drive links into punchy **1080p high-bitrate H.264 reels** with **ZERO paid APIs, ZERO paid plans, and ZERO credit-card signups**.

A built-in **Cost Guard** checks every tool at startup and before every job — if anything paid is ever requested, execution is blocked immediately.

---

## 1. How to Start the Agent

### Option A — One-Click Launch (Recommended on Windows)
1. Double-click **[`start_app.bat`](start_app.bat)** (runs the Doctor health check, prints your PC and phone URLs, and opens the web app).
2. *(Optional)* Create a Windows Desktop shortcut once:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\create_desktop_shortcut.ps1
   ```
   Then launch anytime from the **Vertical Reel Maker** icon on your Desktop!

### Option B — Command Line
```powershell
# Run the free-tools health check
.\.venv\Scripts\python.exe main.py --doctor

# Open the web interface (text + Whisper voice chat)
.\.venv\Scripts\streamlit.exe run app.py
```

### Option C — Use From Your Phone Even When Your Laptop Is OFF ($0 Free Cloud)
1. Double-click **[`deploy_to_phone_cloud.bat`](deploy_to_phone_cloud.bat)** (or run `.\.venv\Scripts\python.exe deploy_huggingface.py`).
2. Paste a free Hugging Face Write token from `https://huggingface.co/settings/tokens/new?tokenType=write` (no credit card required — runs on the free 16 GB RAM Docker tier).
3. Scan the QR code it prints with your **Samsung Galaxy A56** camera -> open in **Chrome** -> tap **`⋮`** -> **Add to Home screen** -> **Add**. Tap the icon anytime to upload videos, speak voice commands, and download reels even while your laptop is shut off!

### Optional Free Setup
- **Free AI Brain (pick one — or run 100% offline with neither):**
  1. **Local Ollama (100% offline & unlimited):** Install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:1.5b` (for 8 GB RAM PCs) or `ollama pull llama3.1:8b` (16+ GB RAM). Auto-detected first!
  2. **Free-Tier Gemini API Key (no credit card):** Copy `.env.example` to `.env` and add a free key from [Google AI Studio](https://aistudio.google.com/apikey). Protected automatically by `outputs/free_usage_counter.json` (warns at 80% and stops before any limit is reached).
- **Free Google Drive Integration:** Save your free Google Cloud Desktop OAuth `credentials.json` in the project folder. Paste any Drive link to auto-download the video and auto-upload finished reels to **`Reels Output`** with printed share links.

---

## 2. How to Use Each of the 3 Features

### Feature 1: Make Reels With Hooks, Auto-Zoom & Burned-In Captions
- **Web App / Phone:** Upload a video (or paste a Google Drive link), then type or record your voice:
  - *"Make 3 reels from this video"*
  - *"Make 5 reels under 60 seconds with blurred background"*
- **CLI:**
  ```powershell
  .\.venv\Scripts\python.exe main.py path\to\video.mp4 --min-stories 3 --max-stories 5
  ```
- **What happens:** Local Whisper transcribes in 5-minute memory-safe chunks -> Free AI Brain picks distinct story angles (`<= 90s`) -> Audio energy + transcript finds the strongest **3–5s hook** -> Places the hook at the start with a bold animated banner, quick zoom-in, and synthesized sound emphasis -> Adds eye-catching **3–5s auto-zoom / cut changes** -> Renders 1080p high-bitrate (`12M`) H.264 reels with HyperFrames + Three.js + FFmpeg into `outputs/<story>/`.

### Feature 2: Copy the Style of a Reference Video (`rea-video` + HyperFrames)
- **Web App / Phone:** Say or type in chat (or use **🎨 Style Copy** in the sidebar):
  1. *"Copy style from `https://youtube.com/...` and save as `my-youtube-style`"*
  2. Attach your new video and say: *"Edit this video like the previous one"* (or *"Edit this video using `my-youtube-style`"*)
- **CLI:**
  ```powershell
  # Analyze reference video offline shot-by-shot & save reusable JSON profile
  .\.venv\Scripts\python.exe main.py --copy-style "https://youtube.com/..." --style-name my-youtube-style

  # Apply saved profile to any new video
  .\.venv\Scripts\python.exe main.py path\to\new_video.mp4 --style my-youtube-style
  ```
- **What gets saved in `styles/<name>.json`:** Shot-by-shot breakdown (`live_footage`, `ai_generated`, `3d`, `motion_graphics`), average cut length, caption font/size/color/position, zoom patterns, transitions (`hard_cut` / `crossfade` / `fade_black`), background music level & BPM, and aspect ratio.

### Feature 3: Manual Google Flow AI B-Roll Clips (`/flow_clips`, Free Daily Credits)
> *100% manual — never automates Google Flow or uses unofficial tools.*
- **Web App / Phone:** Check **Manual Google Flow AI B-Roll (`/flow_clips`)** in the sidebar (or say *"make 3 reels with Flow AI clips"*).
- **CLI:**
  ```powershell
  .\.venv\Scripts\python.exe main.py path\to\video.mp4 --min-stories 3 --max-stories 3 --flow-clips
  ```
- **How it works:**
  1. The agent writes ready-to-paste prompts (with duration, aspect ratio, and expected filename) to **`flow_clips/FLOW_PROMPTS.md`** and **pauses**.
  2. Generate the clips yourself in **Google Flow** using your free daily credits and drop the downloaded `.mp4` files into **`/flow_clips`** (or upload them in the web app's Flow panel).
  3. Click **▶️ Resume Edit With Flow Clips** (or re-run the CLI command) — the agent automatically picks them up and splices them into your reels while preserving the original voice audio underneath.

---

## 3. Every Free Tool Used (Zero Paid Services)

| Tool / Library | License / Tier | Role |
| :--- | :--- | :--- |
| **Python 3 + `.venv`** | Open Source (PSF) | Core orchestration, CLI, and data pipeline |
| **Node.js** | Open Source (MIT) | Runtime for HyperFrames & Three.js |
| **FFmpeg + FFprobe** (`imageio-ffmpeg` + `@ffprobe-installer/ffprobe`) | Open Source (LGPL/GPL) | Chunked audio extraction, media probing, 1080p high-bitrate H.264 encoding, zoom/transitions, synthesized hook SFX & music bed |
| **Local Whisper** (`pywhispercpp`) | Open Source (MIT) | 100% offline speech transcription with word timestamps (video + voice chat) |
| **HyperFrames** (`heygen-com/hyperframes`) | Open Source (**Apache 2.0**) | Deterministic HTML/CSS/JS video composition & rendering |
| **Three.js** (`three`) | Open Source (MIT) | Deterministic 3D motion-graphics & particle overlays inside HyperFrames |
| **rea-video** (`JuneYaooo/rea-video`) | Open Source (Offline tools-only) | Shot-by-shot reference video breakdown (zero paid VLM calls) |
| **yt-dlp** | Open Source (Unlicense) | Free reference video downloader (YouTube, TikTok, Reels, etc.) |
| **Streamlit** | Open Source (Apache 2.0) | Local web & mobile-shortcut chat + microphone voice interface |
| **Ollama** *(optional local LLM)* | Open Source (MIT) | 100% free local AI brain when hardware supports it |
| **Gemini API Free Tier** *(optional)* | Free Tier (no card) | Free cloud AI brain guarded by daily/RPM usage counter |
| **Google Drive API v3 (OAuth)** | Free Personal API | Free Drive video download & `Reels Output` folder upload + share links |
| **Google Flow** *(manual)* | Free Daily Credits | Manual user-generated AI B-roll clips dropped into `/flow_clips` |
