"""Tests for temporal alignment between slides and transcript segments."""

from lecture_extractor.aligner import align_transcript_to_slides
from lecture_extractor.models import SlideRecord, TranscriptResult, TranscriptSegment


def _slide(sid: int, start: float, end: float) -> SlideRecord:
    return SlideRecord(
        slide_id=sid,
        slide_group_id=sid,
        version_index=1,
        timestamp=start,
        start_time=start,
        end_time=end,
        detection_type="slide_change",
        image_path=f"slides/slide_{sid:04d}.png",
        width=1280,
        height=720,
        detail_score=0.05,
        ssim_to_prev=0.8,
        phash_dist_to_prev=12,
    )


def test_align_preserves_all_segments_without_duplication() -> None:
    slides = [_slide(1, 0.0, 10.0), _slide(2, 10.0, 22.0), _slide(3, 22.0, 35.0)]
    segs = [
        TranscriptSegment(id=0, start=0.5, end=4.0, text="Welcome to error coding."),
        # Straddles 10.0, majority in slide 2 (10..13 = 3s vs 9..10 = 1s)
        TranscriptSegment(id=1, start=9.0, end=13.0, text="Now let us check parity matrix H."),
        TranscriptSegment(id=2, start=23.0, end=30.0, text="Finally Viterbi decoding."),
        # Slightly past last slide end_time
        TranscriptSegment(id=3, start=35.2, end=37.0, text="See you next time."),
    ]
    tr = TranscriptResult(language="en", duration=37.0, segments=segs, full_text="")
    aligned = align_transcript_to_slides(slides, tr)

    assert [s.id for s in aligned[0].transcript_segments] == [0]
    assert [s.id for s in aligned[1].transcript_segments] == [1]
    assert [s.id for s in aligned[2].transcript_segments] == [2, 3]
    total = sum(len(sl.transcript_segments) for sl in aligned)
    assert total == len(segs)
