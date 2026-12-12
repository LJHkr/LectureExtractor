"""Temporal alignment between extracted slides and speech transcript segments."""

from __future__ import annotations

from .models import SlideRecord, TranscriptResult, TranscriptSegment


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def align_transcript_to_slides(
    slides: list[SlideRecord],
    transcript: TranscriptResult,
) -> list[SlideRecord]:
    """Assign each transcript segment to the best-matching chronological slide without dropping content."""
    if not slides:
        return slides

    for slide in slides:
        slide.transcript_segments = []
        slide.transcript_text = ""

    if not transcript.segments:
        return slides

    # Ensure slide windows form a clean ordered partition for edge segments
    for seg in transcript.segments:
        seg_mid = 0.5 * (seg.start + seg.end)
        best_idx = 0
        best_overlap = -1.0
        best_dist = float("inf")

        for idx, slide in enumerate(slides):
            ov = _overlap(seg.start, seg.end, slide.start_time, slide.end_time)
            if ov > best_overlap:
                best_overlap = ov
                best_idx = idx
            elif ov == best_overlap and ov == 0.0:
                # Distance from segment midpoint to slide interval
                if seg_mid < slide.start_time:
                    dist = slide.start_time - seg_mid
                elif seg_mid > slide.end_time:
                    dist = seg_mid - slide.end_time
                else:
                    dist = 0.0
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

        slides[best_idx].transcript_segments.append(seg)

    for slide in slides:
        slide.transcript_segments.sort(key=lambda s: (s.start, s.id))
        slide.transcript_text = "\n".join(
            f"[{_fmt_ts(s.start)} -> {_fmt_ts(s.end)}] {s.text}"
            for s in slide.transcript_segments
        )

    return slides


def _fmt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"
