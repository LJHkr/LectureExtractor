"""Tests for SSIM, pHash, local image differencing, cursor filtering, and ROI masking."""

import cv2
import numpy as np

from lecture_extractor.config import DetectionConfig
from lecture_extractor.vision_metrics import (
    build_valid_mask,
    compare_frames,
    extract_frame_features,
)


def _blank_slide(w: int = 960, h: int = 540, bg: int = 250) -> np.ndarray:
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    cv2.putText(img, "Lecture 1: Entropy", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    return img


def test_local_formula_addition_not_ignored_by_high_global_ssim() -> None:
    cfg = DetectionConfig()
    mask = np.ones((540, 960), dtype=bool)
    img_a = _blank_slide()
    img_b = img_a.copy()
    # Add a compact math formula in one corner (small global footprint, clear local ink)
    cv2.putText(img_b, "H(X) = -sum p log p", (520, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 180), 2)

    feat_a = extract_frame_features(img_a, 0, 0.0, mask, 1280, cfg)
    feat_b = extract_frame_features(img_b, 1, 0.5, mask, 1280, cfg)
    diff = compare_frames(feat_a, feat_b, mask, cfg)

    assert diff.ssim > 0.95  # Global SSIM remains very high
    assert diff.has_significant_local_change
    assert diff.added_blocks >= 1
    assert diff.erased_blocks == 0


def test_mouse_cursor_movement_filtered_out() -> None:
    cfg = DetectionConfig()
    mask = np.ones((540, 960), dtype=bool)
    img_a = _blank_slide()
    img_b = img_a.copy()
    # Draw small cursor arrow at two locations (~12x16 px)
    cv2.rectangle(img_a, (200, 200), (210, 214), (0, 0, 0), -1)
    cv2.rectangle(img_b, (450, 310), (460, 324), (0, 0, 0), -1)

    feat_a = extract_frame_features(img_a, 0, 0.0, mask, 1280, cfg)
    feat_b = extract_frame_features(img_b, 1, 0.5, mask, 1280, cfg)
    diff = compare_frames(feat_a, feat_b, mask, cfg)

    assert not diff.has_significant_local_change
    assert diff.changed_blocks == 0


def test_exclude_region_ignores_webcam_changes() -> None:
    cfg = DetectionConfig()
    mask = build_valid_mask(960, 540, [(760, 0, 200, 160)], 960, 540)
    img_a = _blank_slide()
    img_b = img_a.copy()
    # Dramatic movement inside excluded webcam box
    cv2.rectangle(img_b, (780, 20), (940, 140), (20, 40, 200), -1)
    cv2.circle(img_b, (860, 80), 40, (240, 240, 240), -1)

    feat_a = extract_frame_features(img_a, 0, 0.0, mask, 1280, cfg)
    feat_b = extract_frame_features(img_b, 1, 0.5, mask, 1280, cfg)
    diff = compare_frames(feat_a, feat_b, mask, cfg)

    assert diff.ssim > 0.999
    assert not diff.has_significant_local_change


def test_dark_blackboard_erasure_detected() -> None:
    cfg = DetectionConfig()
    mask = np.ones((540, 960), dtype=bool)
    img_a = np.full((540, 960, 3), 18, dtype=np.uint8)
    cv2.putText(img_a, "x(t) = A cos(wt)", (120, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (230, 230, 100), 3)
    cv2.putText(img_a, "y(t) = B sin(wt)", (120, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (120, 230, 240), 3)

    img_b = img_a.copy()
    # Erase second equation on dark board
    cv2.rectangle(img_b, (100, 270), (620, 350), (18, 18, 18), -1)

    feat_a = extract_frame_features(img_a, 0, 0.0, mask, 1280, cfg)
    feat_b = extract_frame_features(img_b, 1, 0.5, mask, 1280, cfg)
    diff = compare_frames(feat_a, feat_b, mask, cfg)

    assert diff.erased_blocks >= 1
    assert diff.removed_detail_ratio > 0
