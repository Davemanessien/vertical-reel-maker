"""Whisper transcription module with word-level and segment-level timestamps.

Supports:
- Local `pywhispercpp` (whisper.cpp C++ bindings — fast, lightweight, Python 3.10–3.15)
- Local `faster-whisper` (CTranslate2 Whisper with word timestamps)
- Local `openai-whisper` (PyTorch Whisper)
- Cloud OpenAI Whisper API (`whisper-1`) when `--whisper-backend openai-api` is selected
"""

from __future__ import annotations

import os
import tempfile
import wave
from pathlib import Path
from typing import List, Optional

from reel_maker.cost_guard import assert_zero_cost_config
from reel_maker.ffmpeg_utils import extract_audio_wav, probe_media
from reel_maker.models import Transcript, TranscriptSegment, WordTimestamp

# Process long videos (e.g. 1-hour talks) in 5-minute memory-safe audio chunks.
DEFAULT_CHUNK_SECONDS = 300.0


def _load_wav_float32(wav_path: Path):
    """Load a 16kHz mono PCM s16le WAV file into a normalized float32 numpy array."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _transcribe_pywhispercpp(
    wav_path: Path,
    model_size: str,
    language: Optional[str],
) -> tuple[List[TranscriptSegment], Optional[str]]:
    import _pywhispercpp as pw
    from pywhispercpp.model import Model

    audio = _load_wav_float32(wav_path)
    model = Model(
        model_size,
        redirect_whispercpp_logs_to=None,
        print_progress=False,
        print_realtime=False,
        print_timestamps=False,
        token_timestamps=True,
    )

    kwargs = {}
    if language:
        kwargs["language"] = language
    else:
        kwargs["language"] = ""

    raw_segments = model.transcribe(audio, **kwargs)

    # Attempt to extract true token-level word timestamps from whisper.cpp context.
    ctx = getattr(model, "_ctx", None)
    segments: List[TranscriptSegment] = []
    for idx, seg in enumerate(raw_segments):
        s_start = max(0.0, float(seg.t0) / 100.0)
        s_end = max(s_start, float(seg.t1) / 100.0)
        text = (seg.text or "").strip()
        if not text:
            continue

        words: List[WordTimestamp] = []
        if ctx is not None:
            try:
                n_tokens = pw.whisper_full_n_tokens(ctx, idx)
                cur_word = ""
                cur_start: Optional[float] = None
                cur_end: float = s_start
                for j in range(n_tokens):
                    tok_text = pw.whisper_full_get_token_text(ctx, idx, j)
                    if isinstance(tok_text, bytes):
                        tok_text = tok_text.decode("utf-8", errors="replace")
                    # Skip special whisper tokens like [_BEG_], [_TT_123], etc.
                    if tok_text.startswith("[_") and tok_text.endswith("]"):
                        continue
                    tok_data = pw.whisper_full_get_token_data(ctx, idx, j)
                    t0 = max(s_start, float(getattr(tok_data, "t0", seg.t0)) / 100.0)
                    t1 = max(t0, float(getattr(tok_data, "t1", seg.t1)) / 100.0)

                    if tok_text.startswith(" ") and cur_word.strip():
                        words.append(
                            WordTimestamp(
                                word=cur_word.strip(),
                                start=cur_start if cur_start is not None else s_start,
                                end=max(cur_start or s_start, cur_end),
                            )
                        )
                        cur_word = tok_text
                        cur_start = t0
                        cur_end = t1
                    else:
                        if cur_start is None:
                            cur_start = t0
                        cur_word += tok_text
                        cur_end = max(cur_end, t1)

                if cur_word.strip():
                    words.append(
                        WordTimestamp(
                            word=cur_word.strip(),
                            start=cur_start if cur_start is not None else s_start,
                            end=max(cur_start or s_start, cur_end),
                        )
                    )
            except Exception:
                words = []

        segments.append(
            TranscriptSegment(
                id=idx,
                start=s_start,
                end=s_end,
                text=text,
                words=words,
            )
        )

    detected_lang = language or "en"
    return segments, detected_lang


def _transcribe_faster_whisper(
    wav_path: Path,
    model_size: str,
    language: Optional[str],
    device: str,
    compute_type: str,
) -> tuple[List[TranscriptSegment], Optional[str]]:
    from faster_whisper import WhisperModel

    resolved_compute = compute_type
    if resolved_compute == "auto":
        resolved_compute = "float16" if device == "cuda" else "int8"

    model = WhisperModel(model_size, device=device, compute_type=resolved_compute)
    raw_segments, info = model.transcribe(
        str(wav_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )

    segments: List[TranscriptSegment] = []
    for idx, seg in enumerate(raw_segments):
        words: List[WordTimestamp] = []
        if seg.words:
            for w in seg.words:
                cleaned = (w.word or "").strip()
                if cleaned:
                    words.append(
                        WordTimestamp(
                            word=cleaned,
                            start=max(0.0, float(w.start)),
                            end=max(float(w.start), float(w.end)),
                        )
                    )
        text = (seg.text or "").strip()
        if text:
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=max(0.0, float(seg.start)),
                    end=max(float(seg.start), float(seg.end)),
                    text=text,
                    words=words,
                )
            )
    detected_lang = getattr(info, "language", language)
    return segments, detected_lang


def _transcribe_openai_whisper_local(
    wav_path: Path,
    model_size: str,
    language: Optional[str],
    device: str,
) -> tuple[List[TranscriptSegment], Optional[str]]:
    import whisper

    target_device = None if device == "auto" else device
    model = whisper.load_model(model_size, device=target_device)
    result = model.transcribe(
        str(wav_path),
        language=language,
        word_timestamps=True,
        fp16=(target_device == "cuda"),
    )

    segments: List[TranscriptSegment] = []
    for idx, seg in enumerate(result.get("segments", [])):
        words: List[WordTimestamp] = []
        for w in seg.get("words", []) or []:
            cleaned = str(w.get("word", "")).strip()
            if cleaned:
                w_start = max(0.0, float(w.get("start", seg["start"])))
                w_end = max(w_start, float(w.get("end", seg["end"])))
                words.append(WordTimestamp(word=cleaned, start=w_start, end=w_end))
        text = str(seg.get("text", "")).strip()
        if text:
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=max(0.0, float(seg["start"])),
                    end=max(float(seg["start"]), float(seg["end"])),
                    text=text,
                    words=words,
                )
            )
    return segments, result.get("language", language)


def transcribe_video(
    video_path: Path,
    model_size: str = "base",
    backend: str = "auto",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "auto",
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
) -> Transcript:
    """Extract audio from `video_path` in memory-safe chunks and transcribe locally with Whisper (100% free)."""
    assert_zero_cost_config(whisper_backend=backend)
    video_path = Path(video_path).resolve()
    media_info = probe_media(video_path)
    if not media_info.has_audio:
        raise RuntimeError(f"Video has no audio track to transcribe: {video_path}")

    resolved_backend = backend.lower().strip()
    if resolved_backend == "auto":
        for pkg, name in (
            ("pywhispercpp", "pywhispercpp"),
            ("faster_whisper", "faster-whisper"),
            ("whisper", "openai-whisper"),
        ):
            try:
                __import__(pkg)
                resolved_backend = name
                break
            except ImportError:
                continue
        else:
            raise RuntimeError(
                "No local Whisper backend is installed. Install free local `pywhispercpp` "
                "(recommended), `faster-whisper`, or `openai-whisper` inside `.venv`. "
                "(Paid cloud Whisper APIs are blocked by Cost Guard.)"
            )

    def _run_chunk(wav_file: Path) -> tuple[List[TranscriptSegment], Optional[str], str]:
        if resolved_backend == "pywhispercpp":
            segs, lang = _transcribe_pywhispercpp(
                wav_path=wav_file,
                model_size=model_size,
                language=language,
            )
            return segs, lang, f"pywhispercpp:{model_size}"
        if resolved_backend == "faster-whisper":
            segs, lang = _transcribe_faster_whisper(
                wav_path=wav_file,
                model_size=model_size,
                language=language,
                device=device,
                compute_type=compute_type,
            )
            return segs, lang, f"faster-whisper:{model_size}"
        if resolved_backend == "openai-whisper":
            segs, lang = _transcribe_openai_whisper_local(
                wav_path=wav_file,
                model_size=model_size,
                language=language,
                device=device,
            )
            return segs, lang, f"openai-whisper:{model_size}"
        raise ValueError(
            f"Unsupported local Whisper backend '{backend}'. "
            "Supported free backends: auto, pywhispercpp, faster-whisper, openai-whisper."
        )

    total_dur = max(0.0, float(media_info.duration))
    chunk_len = max(30.0, float(chunk_seconds))
    all_segments: List[TranscriptSegment] = []
    detected_lang = language
    model_label = f"{resolved_backend}:{model_size}"

    # Process in memory-safe sequential chunks so 1-hour+ videos never run out of RAM.
    chunk_starts: List[float] = []
    cursor = 0.0
    if total_dur <= chunk_len + 5.0:
        chunk_starts = [0.0]
    else:
        while cursor < total_dur - 0.5:
            chunk_starts.append(cursor)
            cursor += chunk_len

    next_seg_id = 0
    with tempfile.TemporaryDirectory(prefix="reel_maker_audio_") as tmpdir:
        tmp = Path(tmpdir)
        for chunk_idx, c_start in enumerate(chunk_starts, start=1):
            c_dur = None if len(chunk_starts) == 1 else min(chunk_len, total_dur - c_start)
            if len(chunk_starts) > 1:
                print(
                    f"      Transcribing chunk {chunk_idx}/{len(chunk_starts)} "
                    f"[{c_start:.0f}s - {min(total_dur, c_start + (c_dur or 0)):.0f}s]..."
                )
            wav_path = tmp / f"chunk_{chunk_idx:03d}.wav"
            extract_audio_wav(
                video_path,
                wav_path,
                start_seconds=c_start if c_start > 0.0 else None,
                duration_seconds=c_dur,
            )
            chunk_segs, chunk_lang, model_label = _run_chunk(wav_path)
            if detected_lang is None and chunk_lang:
                detected_lang = chunk_lang

            for seg in chunk_segs:
                shifted_words = [
                    WordTimestamp(
                        word=w.word,
                        start=round(w.start + c_start, 3),
                        end=round(w.end + c_start, 3),
                    )
                    for w in seg.words
                ]
                all_segments.append(
                    TranscriptSegment(
                        id=next_seg_id,
                        start=round(seg.start + c_start, 3),
                        end=round(seg.end + c_start, 3),
                        text=seg.text,
                        words=shifted_words,
                    )
                )
                next_seg_id += 1

            # Immediately remove chunk WAV to keep disk & RAM usage flat.
            if wav_path.exists():
                wav_path.unlink()

    return Transcript(
        source_video=str(video_path),
        duration=media_info.duration,
        language=detected_lang,
        model=model_label,
        segments=all_segments,
    )


def transcribe_audio(
    audio_input: Path | bytes,
    model_size: str = "tiny",
    backend: str = "auto",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "auto",
    filename_hint: str = "voice_note.wav",
) -> str:
    """Transcribe a voice recording (raw bytes or audio file path) locally with Whisper (100% free)."""
    assert_zero_cost_config(whisper_backend=backend)
    resolved_backend = backend.lower().strip()
    if resolved_backend == "auto":
        for pkg, name in (
            ("pywhispercpp", "pywhispercpp"),
            ("faster_whisper", "faster-whisper"),
            ("whisper", "openai-whisper"),
        ):
            try:
                __import__(pkg)
                resolved_backend = name
                break
            except ImportError:
                continue
        else:
            raise RuntimeError(
                "No local Whisper backend is installed to transcribe voice input. "
                "Install free `pywhispercpp` inside `.venv`."
            )

    with tempfile.TemporaryDirectory(prefix="reel_maker_voice_") as tmpdir:
        tmp = Path(tmpdir)
        if isinstance(audio_input, (bytes, bytearray)):
            ext = Path(filename_hint).suffix or ".wav"
            raw_path = tmp / f"input{ext}"
            raw_path.write_bytes(bytes(audio_input))
        else:
            raw_path = Path(audio_input).resolve()
            if not raw_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {raw_path}")

        wav_path = extract_audio_wav(raw_path, tmp / "voice_16k.wav")

        if resolved_backend == "pywhispercpp":
            segments, _ = _transcribe_pywhispercpp(
                wav_path=wav_path,
                model_size=model_size,
                language=language,
            )
        elif resolved_backend == "faster-whisper":
            segments, _ = _transcribe_faster_whisper(
                wav_path=wav_path,
                model_size=model_size,
                language=language,
                device=device,
                compute_type=compute_type,
            )
        elif resolved_backend == "openai-whisper":
            segments, _ = _transcribe_openai_whisper_local(
                wav_path=wav_path,
                model_size=model_size,
                language=language,
                device=device,
            )
        elif resolved_backend == "openai-api":
            segments, _ = _transcribe_openai_api(
                wav_path=wav_path,
                language=language,
            )
        else:
            raise ValueError(f"Unknown Whisper backend '{backend}'.")

    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
