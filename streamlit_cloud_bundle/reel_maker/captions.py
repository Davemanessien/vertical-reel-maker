"""Caption timeline remapping, chunking, SRT export, and styled 9:16 ASS generation."""

from __future__ import annotations

from pathlib import Path
from typing import List

from reel_maker.models import CaptionEvent, StorySegment, Transcript, WordTimestamp


def _synthesize_words_for_segment(text: str, start: float, end: float) -> List[WordTimestamp]:
    """Distribute timestamps proportionally across words when word-level timings are absent."""
    tokens = [tok for tok in text.strip().split() if tok]
    if not tokens:
        return []
    duration = max(0.05, end - start)
    total_weight = sum(max(1, len(tok)) for tok in tokens)
    cursor = start
    words: List[WordTimestamp] = []
    for idx, tok in enumerate(tokens):
        weight = max(1, len(tok))
        span = duration * (weight / total_weight)
        w_end = end if idx == len(tokens) - 1 else min(end, cursor + span)
        words.append(WordTimestamp(word=tok, start=cursor, end=max(cursor + 0.01, w_end)))
        cursor = w_end
    return words


def extract_remapped_words(
    transcript: Transcript,
    story_segments: List[StorySegment],
) -> List[WordTimestamp]:
    """Map source transcript words into the concatenated reel timeline [0, total_duration]."""
    all_source_words: List[WordTimestamp] = []
    for seg in transcript.segments:
        if seg.words:
            for w in seg.words:
                cleaned = w.word.strip()
                if cleaned:
                    all_source_words.append(
                        WordTimestamp(word=cleaned, start=w.start, end=max(w.start, w.end))
                    )
        elif seg.text.strip():
            all_source_words.extend(
                _synthesize_words_for_segment(seg.text, seg.start, seg.end)
            )

    remapped: List[WordTimestamp] = []
    timeline_offset = 0.0

    for clip in story_segments:
        clip_len = clip.duration
        if clip_len <= 0.0:
            continue

        for w in all_source_words:
            # Include words whose midpoint lies within the clip window.
            midpoint = 0.5 * (w.start + w.end)
            if clip.start - 0.05 <= midpoint <= clip.end + 0.05:
                rel_start = max(0.0, w.start - clip.start)
                rel_end = min(clip_len, max(rel_start + 0.04, w.end - clip.start))
                if rel_start < clip_len:
                    remapped.append(
                        WordTimestamp(
                            word=w.word,
                            start=timeline_offset + rel_start,
                            end=timeline_offset + rel_end,
                        )
                    )

        timeline_offset += clip_len

    remapped.sort(key=lambda w: (w.start, w.end))
    return remapped


def build_caption_events(
    words: List[WordTimestamp],
    max_words: int = 4,
    max_chars: int = 26,
    max_gap: float = 0.45,
) -> List[CaptionEvent]:
    """Group remapped words into punchy, readable vertical-reel caption chunks."""
    if not words:
        return []

    events: List[CaptionEvent] = []
    chunk: List[WordTimestamp] = []

    def flush() -> None:
        nonlocal chunk
        if not chunk:
            return
        text = " ".join(w.word for w in chunk).strip()
        start = chunk[0].start
        end = max(start + 0.15, chunk[-1].end)
        events.append(CaptionEvent(start=start, end=end, text=text, words=list(chunk)))
        chunk = []

    for word in words:
        if chunk:
            gap = word.start - chunk[-1].end
            prospective_text = " ".join(w.word for w in chunk) + " " + word.word
            prev_ends_sentence = chunk[-1].word[-1:] in {".", "!", "?", ";", ":"}
            if (
                gap > max_gap
                or len(chunk) >= max_words
                or len(prospective_text) > max_chars
                or prev_ends_sentence
            ):
                flush()
        chunk.append(word)

    flush()

    # Prevent overlapping caption cues.
    for i in range(len(events) - 1):
        if events[i].end > events[i + 1].start:
            events[i].end = max(events[i].start + 0.05, events[i + 1].start)

    return events


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def write_srt(events: List[CaptionEvent], output_path: Path) -> Path:
    """Write standard SubRip (.srt) captions."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for idx, event in enumerate(events, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_time(event.start)} --> {_format_srt_time(event.end)}")
        lines.append(event.text)
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _wrap_hook_banner(text: str, max_line_chars: int = 18) -> str:
    """Wrap a short bold hook headline into at most 2 balanced uppercase lines."""
    words = text.strip().upper().split()
    if not words:
        return ""
    joined = " ".join(words)
    if len(joined) <= max_line_chars or len(words) == 1:
        return joined
    mid = max(1, len(words) // 2)
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def _hex_to_ass_color(hex_color: str, alpha: str = "00") -> str:
    """Convert #RRGGBB hex string into ASS &HAABBGGRR color code."""
    cleaned = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "FFFFFF"
    r, g, b = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H{alpha}{b.upper()}{g.upper()}{r.upper()}"


def write_ass(
    events: List[CaptionEvent],
    output_path: Path,
    font_name: str = "Arial",
    font_size: int = 74,
    highlight_active_word: bool = True,
    hook_caption: str | None = None,
    hook_duration: float = 0.0,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    primary_color_hex: str = "#FFFFFF",
    highlight_color_hex: str = "#FFEA00",
    outline_color_hex: str = "#000000",
    position: str = "bottom",
    margin_v: int = 290,
    bold: bool = True,
    uppercase: bool = True,
) -> Path:
    """Write a styled Advanced SubStation Alpha (.ass) caption file with optional style profile and bold hook banner."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    primary_ass = _hex_to_ass_color(primary_color_hex, "00")
    highlight_ass = _hex_to_ass_color(highlight_color_hex, "00")
    outline_ass = _hex_to_ass_color(outline_color_hex, "00")

    primary_tag = f"{{\\c{primary_ass}&}}"
    highlight_tag = f"{{\\c{highlight_ass}&}}"
    hook_font_size = max(72, int(round(font_size * 1.18)))
    bold_flag = -1 if bold else 0

    align_map = {"bottom": 2, "middle": 5, "top": 8}
    alignment = align_map.get(position.lower().strip(), 2)
    # Place HookBanner opposite the caption position when captions are at the top so they never collide.
    hook_align = 2 if alignment == 8 else 8
    hook_margin_v = min(240, max(120, int(play_res_y * 0.125)))
    effective_margin_v = min(margin_v, max(80, int(play_res_y * 0.30)))

    header = f"""[Script Info]
Title: Styled Reel Captions
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: {play_res_x}
PlayResY: {play_res_y}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ReelCaption,{font_name},{font_size},{primary_ass},{highlight_ass},{outline_ass},&H80000000,{bold_flag},0,0,0,100,100,0,0,1,6,2,{alignment},70,70,{effective_margin_v},1
Style: HookBanner,{font_name},{hook_font_size},{highlight_ass},{primary_ass},{outline_ass},&HC0000000,-1,0,0,0,100,100,1,0,3,16,0,{hook_align},65,65,{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dialogue_lines: List[str] = []

    # Bold animated hook headline banner at the start of the reel.
    if hook_caption and hook_caption.strip() and hook_duration > 0.2:
        wrapped = _wrap_hook_banner(hook_caption)
        escaped_hook = _escape_ass_text(wrapped)
        pop_anim = r"{\fscx82\fscy82\t(0,180,\fscx108\fscy108)\t(180,320,\fscx100\fscy100)\fad(0,180)}"
        dialogue_lines.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(hook_duration)},"
            f"HookBanner,,0,0,0,,{pop_anim}{escaped_hook}"
        )

    for event in events:
        if highlight_active_word and len(event.words) > 1:
            for active_idx, active_word in enumerate(event.words):
                seg_start = active_word.start
                if active_idx + 1 < len(event.words):
                    seg_end = max(seg_start + 0.03, event.words[active_idx + 1].start)
                else:
                    seg_end = max(seg_start + 0.03, event.end)

                styled_tokens: List[str] = []
                for idx, w in enumerate(event.words):
                    word_txt = w.word.upper() if uppercase else w.word
                    escaped = _escape_ass_text(word_txt)
                    if idx == active_idx:
                        styled_tokens.append(f"{highlight_tag}{escaped}{primary_tag}")
                    else:
                        styled_tokens.append(escaped)

                line_text = " ".join(styled_tokens)
                dialogue_lines.append(
                    f"Dialogue: 0,{_format_ass_time(seg_start)},{_format_ass_time(seg_end)},"
                    f"ReelCaption,,0,0,0,,{line_text}"
                )
        else:
            raw_txt = event.text.upper() if uppercase else event.text
            escaped = _escape_ass_text(raw_txt)
            dialogue_lines.append(
                f"Dialogue: 0,{_format_ass_time(event.start)},{_format_ass_time(event.end)},"
                f"ReelCaption,,0,0,0,,{escaped}"
            )

    output_path.write_text(header + "\n".join(dialogue_lines) + "\n", encoding="utf-8")
    return output_path
