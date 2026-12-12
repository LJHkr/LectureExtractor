"""Tests for v0.2.0 improvements: blank filtering, non-adjacent dedup, ASR loop collapse, clock mask, active timings."""

from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np

from lecture_extractor.audio import collapse_hallucination_loops
from lecture_extractor.config import ExtractorConfig
from lecture_extractor.deduplicator import deduplicate_and_select_slides
from lecture_extractor.models import CandidateFrame, TranscriptResult, TranscriptSegment
from lecture_extractor.pipeline import process_batch
from lecture_extractor.video_analyzer import _CornerPipDetector


def _make_slide_img(path: Path, text: str, bg: int = 248, fg: int = 20) -> None:
    img = np.full((540, 960, 3), bg, dtype=np.uint8)
    if text:
        cv2.putText(img, text, (80, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (fg, fg, fg), 3)
        cv2.putText(img, "Details y = mx + b", (80, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 20, 20), 2)
    cv2.imwrite(str(path), img)


def _cand(cid: int, img_path: Path, ts: float, det_type: str = "slide_change", grp: int = 1, ver: int = 1, detail: float = 0.04) -> CandidateFrame:
    return CandidateFrame(
        candidate_id=cid,
        frame_index=cid * 10,
        timestamp=ts,
        start_time=ts,
        end_time=ts + 5.0,
        detection_type=det_type,  # type: ignore[arg-type]
        slide_group_id=grp,
        version_index=ver,
        image_path=str(img_path),
        width=960,
        height=540,
        detail_score=detail,
        ssim_to_prev=0.7,
        phash="0" * 16,
        phash_dist_to_prev=10,
        changed_blocks=10,
        added_detail_ratio=0.01,
        removed_detail_ratio=0.0,
        reason="test",
    )


def test_filters_blank_and_placeholder_frames_while_keeping_real_slides(tmp_path: Path) -> None:
    cands_dir = tmp_path / "cands"
    cands_dir.mkdir()
    slides_dir = tmp_path / "slides"

    p_black = cands_dir / "c1.png"
    p_s1 = cands_dir / "c2.png"
    p_placeholder = cands_dir / "c3.png"
    _make_slide_img(p_black, "", bg=0)
    _make_slide_img(p_s1, "Slide 1: Information Theory")
    # Uniform dark-grey screen with tiny centered label (Zoom stop-sharing placeholder)
    ph = np.full((540, 960, 3), 26, dtype=np.uint8)
    cv2.putText(ph, "Speaker", (430, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1)
    cv2.imwrite(str(p_placeholder), ph)

    cands = [
        _cand(1, p_black, 0.0, det_type="initial", grp=1, detail=0.0),
        _cand(2, p_s1, 3.0, det_type="slide_change", grp=2, detail=0.04),
        _cand(3, p_placeholder, 60.0, det_type="slide_change", grp=3, detail=0.002),
    ]
    cfg = ExtractorConfig()
    records, stats = deduplicate_and_select_slides(cands, slides_dir, cfg)
    assert len(records) == 1
    assert records[0].start_time == 0.0
    assert records[0].end_time == 65.0
    assert stats.duplicates_removed == 2


def test_non_adjacent_revisit_deduplication(tmp_path: Path) -> None:
    cands_dir = tmp_path / "cands"
    cands_dir.mkdir()
    slides_dir = tmp_path / "slides"

    p1 = cands_dir / "c1.png"
    p2 = cands_dir / "c2.png"
    p3_revisit = cands_dir / "c3.png"
    _make_slide_img(p1, "Page A: Parity Check")
    _make_slide_img(p2, "Page B: CRC Division", bg=30, fg=240)
    _make_slide_img(p3_revisit, "Page A: Parity Check")

    cands = [
        _cand(1, p1, 0.0, det_type="initial", grp=1),
        _cand(2, p2, 10.0, det_type="slide_change", grp=2),
        _cand(3, p3_revisit, 20.0, det_type="slide_change", grp=3),
    ]
    cfg = ExtractorConfig()
    records, stats = deduplicate_and_select_slides(cands, slides_dir, cfg)
    assert len(records) == 2
    assert stats.duplicates_removed == 1


def test_collapse_hallucination_loops_preserves_slow_speech() -> None:
    segs = [
        TranscriptSegment(id=0, start=0.0, end=2.0, text="Welcome to lecture one."),
        # Real slow spoken zeros separated by >1s pauses
        TranscriptSegment(id=1, start=10.0, end=10.6, text="0."),
        TranscriptSegment(id=2, start=12.0, end=12.6, text="0."),
        TranscriptSegment(id=3, start=14.0, end=14.6, text="0."),
        # Tight middle stutter loop
        TranscriptSegment(id=4, start=20.0, end=20.4, text="okay so um"),
        TranscriptSegment(id=5, start=20.5, end=20.9, text="okay so um"),
        TranscriptSegment(id=6, start=21.0, end=21.4, text="okay so um"),
        # Trailing micro-burst hallucination ("so" x5 in 0.5s)
        TranscriptSegment(id=7, start=50.0, end=50.1, text="so"),
        TranscriptSegment(id=8, start=50.1, end=50.2, text="so"),
        TranscriptSegment(id=9, start=50.2, end=50.3, text="so"),
        TranscriptSegment(id=10, start=50.3, end=50.4, text="so"),
        TranscriptSegment(id=11, start=50.4, end=50.5, text="so"),
    ]
    cleaned = collapse_hallucination_loops(segs)
    texts = [s.text for s in cleaned]
    assert texts == ["Welcome to lecture one.", "0.", "0.", "0.", "okay so um"]
    assert [s.id for s in cleaned] == [0, 1, 2, 3, 4]


def test_corner_pip_detector_masks_small_ticking_clock() -> None:
    h, w = 800, 1280
    det = _CornerPipDetector(h, w, corner_frac=0.24, activity_thr=0.65, clock_w_frac=0.16, clock_h_frac=0.09)
    base = np.zeros((h, w), dtype=np.uint8)
    mask = None
    for i in range(18):
        curr = base.copy()
        # Small ticking clock at bottom-right corner (~30px changed, < 0.001 of frame)
        cv2.putText(curr, f"{i:02d}", (w - 90, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255 if i % 2 else 180, 2)
        mask = det.update(base, curr, pixel_thr=20)
        base = curr

    assert mask is not None
    # Clock corner masked, while slide content at (1000, 620) inside 24% box remains unmasked
    assert not mask[h - 15, w - 50]
    assert mask[620, 1000]


def test_batch_total_duration_excludes_asr_queue_wait(tmp_path: Path) -> None:
    in_dir = tmp_path / "videos"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    for name in ("v1.mp4", "v2.mp4"):
        p = in_dir / name
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (640, 360))
        for i in range(8):
            f = np.full((360, 640, 3), 240 if i < 4 else 40, dtype=np.uint8)
            cv2.putText(f, f"Slide {i // 4}", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
            writer.write(f)
        writer.release()

    cfg = ExtractorConfig()
    cfg.runtime.progress = False
    cfg.runtime.max_workers = 2

    def fake_transcribe(wav_path: Path, audio_cfg, duration_hint: float) -> TranscriptResult:
        time.sleep(0.25)
        return TranscriptResult(
            language="en",
            duration=duration_hint,
            segments=[TranscriptSegment(id=0, start=0.0, end=1.0, text="hi")],
            full_text="hi",
        )

    from lecture_extractor import pipeline as pl

    with (
        patch.object(pl, "has_audio_stream", return_value=True),
        patch.object(pl, "extract_audio_wav", side_effect=lambda src, dst, **kw: dst.write_bytes(b"RIFF") or True),
    ):
        reports = process_batch(in_dir, out_dir, cfg, transcribe_fn=fake_transcribe)

    # Each video's active duration should be ~0.3-0.5s, NOT stacked >=0.5s+
    assert all(r.total_duration_sec < 0.45 for r in reports)


def test_no_resume_run_still_persists_state_for_next_resume(tmp_path: Path) -> None:
    from lecture_extractor.pipeline import process_video

    v = tmp_path / "lec.mp4"
    writer = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (640, 360))
    for i in range(8):
        f = np.full((360, 640, 3), 240 if i < 4 else 40, dtype=np.uint8)
        cv2.putText(f, f"Slide {i // 4}", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
        writer.write(f)
    writer.release()

    out = tmp_path / "out"
    cfg = ExtractorConfig()
    cfg.runtime.progress = False
    cfg.runtime.resume = False
    r1 = process_video(v, out, cfg)
    assert r1.status == "success"
    assert r1.resumed_from_cache["video_analyze"] is False

    cfg.runtime.resume = True
    r2 = process_video(v, out, cfg)
    assert r2.resumed_from_cache["video_analyze"] is True
    assert r2.resumed_from_cache["deduplicate"] is True
