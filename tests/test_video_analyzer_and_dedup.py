"""Integration tests for streaming video analyzer and deduplication on synthetic MP4 lectures."""

from pathlib import Path

import cv2
import numpy as np

from lecture_extractor.config import ExtractorConfig
from lecture_extractor.deduplicator import deduplicate_and_select_slides
from lecture_extractor.video_analyzer import analyze_video_stream, probe_cv2_metadata


def _write_synthetic_video(path: Path, frames: list[np.ndarray], fps: int = 4) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    assert writer.isOpened()
    for f in frames:
        writer.write(f)
    writer.release()


def test_preserves_notes_before_erasure_and_collapses_additive_steps(tmp_path: Path) -> None:
    w, h = 960, 540
    # Slide 1 base (t=0..2s)
    s1 = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.putText(s1, "Slide 1: Coding", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)

    # Slide 1 + note 1 (t=2..4s)
    s1_n1 = s1.copy()
    cv2.putText(s1_n1, "d_min >= 3", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (180, 20, 20), 3)

    # Slide 1 + note 1 + note 2 (t=4..6s) -> most complete before erasure!
    s1_n2 = s1_n1.copy()
    cv2.putText(s1_n2, "H * x = 0", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 180), 3)

    # Slide 1 erased note 1 & note 2, replaced with note 3 (t=6..8s)
    s1_erased = s1.copy()
    cv2.putText(s1_erased, "Syndrome S = H r", (100, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 130, 20), 3)

    # Slide 2 completely different (t=8..10s)
    s2 = np.full((h, w, 3), 30, dtype=np.uint8)
    cv2.putText(s2, "Slide 2: Viterbi", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 3)
    cv2.rectangle(s2, (120, 180), (800, 440), (80, 200, 240), 3)

    fps = 4  # 8 frames = 2 seconds per state
    seq = [s1] * 8 + [s1_n1] * 8 + [s1_n2] * 8 + [s1_erased] * 8 + [s2] * 8
    video_path = tmp_path / "lecture.mp4"
    _write_synthetic_video(video_path, seq, fps=fps)

    cfg = ExtractorConfig()
    cfg.video.sample_fps = 2.0
    cfg.detection.settle_frames = 2

    meta = probe_cv2_metadata(video_path, has_audio=False)
    cands_dir = tmp_path / "cands"
    slides_dir = tmp_path / "slides"

    candidates, sampled = analyze_video_stream(video_path, cands_dir, cfg, meta)
    assert sampled >= 18
    assert len(candidates) >= 4

    records, stats = deduplicate_and_select_slides(candidates, slides_dir, cfg)
    # Must retain:
    # 1) Slide 1 with BOTH note 1 + note 2 (most complete pre-erasure state)
    # 2) Slide 1 post-erasure version ("Syndrome S = H r")
    # 3) Slide 2
    assert len(records) == 3
    assert stats.erasure_versions_retained >= 1
    assert records[0].width == w and records[0].height == h
    assert (tmp_path / records[0].image_path).exists()
    # Verify chronological order
    assert records[0].start_time <= records[1].start_time <= records[2].start_time


def test_transient_ui_popup_suppressed_while_keeping_slide_notes(tmp_path: Path) -> None:
    w, h = 960, 540
    s1 = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.putText(s1, "Parity Check", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    cv2.putText(s1, "f1(D) = 4", (520, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 20, 20), 2)

    # Transient PPT menu popup in bottom-left for 1.5s
    s1_popup = s1.copy()
    cv2.rectangle(s1_popup, (30, 320), (240, 520), (235, 235, 235), -1)
    cv2.rectangle(s1_popup, (30, 320), (240, 520), (80, 80, 80), 2)
    cv2.putText(s1_popup, "Pen / Eraser", (45, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)

    fps = 4
    seq = [s1] * 10 + [s1_popup] * 6 + [s1] * 10
    video_path = tmp_path / "popup.mp4"
    _write_synthetic_video(video_path, seq, fps=fps)

    cfg = ExtractorConfig()
    cfg.video.sample_fps = 2.0
    cfg.detection.settle_frames = 2
    meta = probe_cv2_metadata(video_path, has_audio=False)
    cands, _ = analyze_video_stream(video_path, tmp_path / "cands", cfg, meta)
    records, stats = deduplicate_and_select_slides(cands, tmp_path / "slides", cfg)

    assert len(records) == 1
    assert stats.erasure_versions_retained == 0


def test_crop_region_preserves_cropped_resolution(tmp_path: Path) -> None:
    w, h = 960, 540
    base = np.zeros((h, w, 3), dtype=np.uint8)
    # Active slide area inside [0.1, 0.1, 0.8, 0.8] -> 768x432
    cv2.rectangle(base, (96, 54), (864, 486), (245, 245, 245), -1)
    cv2.putText(base, "Cropped Slide", (160, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)

    # Heavy noise outside crop region (e.g. player bar / webcam border)
    noisy = base.copy()
    cv2.rectangle(noisy, (0, 500), (960, 540), (200, 50, 50), -1)

    video_path = tmp_path / "cropped.mp4"
    _write_synthetic_video(video_path, [base] * 8 + [noisy] * 8, fps=4)

    cfg = ExtractorConfig()
    cfg.video.crop_region = [0.1, 0.1, 0.8, 0.8]
    cfg.detection.settle_frames = 2
    meta = probe_cv2_metadata(video_path, has_audio=False)
    cands, _ = analyze_video_stream(video_path, tmp_path / "cands", cfg, meta)
    records, _ = deduplicate_and_select_slides(cands, tmp_path / "slides", cfg)

    assert len(records) == 1
    assert records[0].width == 768
    assert records[0].height == 432
