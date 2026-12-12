"""Visual metrics: fast OpenCV SSIM, perceptual hash, local detail maps, and cursor/ROI filtering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import imagehash
import numpy as np
from PIL import Image

from .config import DetectionConfig


@dataclass
class FrameFeatures:
    frame_index: int
    timestamp: float
    orig_width: int
    orig_height: int
    gray: np.ndarray        # uint8 (H_a, W_a)
    detail_mask: np.ndarray # bool (H_a, W_a), high-contrast strokes/text/formulas
    phash: imagehash.ImageHash
    detail_score: float     # fraction of valid pixels with detail


@dataclass
class LocalDiffMetrics:
    ssim: float
    phash_dist: int
    changed_blocks: int
    changed_block_ratio: float
    max_block_changed_ratio: float
    valid_changed_area: int
    added_detail_ratio: float
    removed_detail_ratio: float
    erased_blocks: int
    added_blocks: int
    has_significant_local_change: bool


def build_valid_mask(
    width: int,
    height: int,
    exclude_px_list: list[tuple[int, int, int, int]],
    orig_width: int,
    orig_height: int,
) -> np.ndarray:
    """Create boolean mask (H_a, W_a) where True means active analysis region."""
    mask = np.ones((height, width), dtype=bool)
    if not exclude_px_list:
        return mask
    sx = width / max(1, orig_width)
    sy = height / max(1, orig_height)
    for x, y, w, h in exclude_px_list:
        x0 = max(0, min(width, int(round(x * sx))))
        y0 = max(0, min(height, int(round(y * sy))))
        x1 = max(0, min(width, int(round((x + w) * sx))))
        y1 = max(0, min(height, int(round((y + h) * sy))))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = False
    return mask


def compute_detail_mask(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    blur_ksize: int = 21,
    detail_threshold: int = 14,
) -> np.ndarray:
    """Detect ink/text/formula/diagram strokes regardless of light or dark background."""
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    k = max(3, k)
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    contrast = cv2.absdiff(gray, blurred)
    return (contrast >= detail_threshold) & valid_mask


def extract_frame_features(
    frame_bgr: np.ndarray,
    frame_index: int,
    timestamp: float,
    valid_mask: np.ndarray | None,
    analysis_max_width: int,
    det_cfg: DetectionConfig,
    precomputed_gray: np.ndarray | None = None,
) -> FrameFeatures:
    orig_h, orig_w = frame_bgr.shape[:2]
    if precomputed_gray is not None:
        gray = precomputed_gray
        new_h, new_w = gray.shape[:2]
    else:
        if orig_w > analysis_max_width:
            scale = analysis_max_width / float(orig_w)
            new_w = analysis_max_width
            new_h = max(1, int(round(orig_h * scale)))
            resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr
            new_w, new_h = orig_w, orig_h
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    if valid_mask is None:
        mask = np.ones((new_h, new_w), dtype=bool)
    else:
        mask = valid_mask

    detail_mask = compute_detail_mask(
        gray,
        mask,
        blur_ksize=det_cfg.detail_blur_ksize,
        detail_threshold=det_cfg.detail_threshold,
    )
    valid_count = max(1, int(np.count_nonzero(mask)))
    detail_score = float(np.count_nonzero(detail_mask)) / valid_count

    # For pHash, zero out excluded areas so webcam/controls don't skew hash
    hash_gray = gray if mask.all() else np.where(mask, gray, 0)
    phash = imagehash.phash(Image.fromarray(hash_gray))

    return FrameFeatures(
        frame_index=frame_index,
        timestamp=timestamp,
        orig_width=orig_w,
        orig_height=orig_h,
        gray=gray,
        detail_mask=detail_mask,
        phash=phash,
        detail_score=detail_score,
    )


def filter_cursor_and_noise_components(
    changed_mask: np.ndarray,
    min_area_px: int,
    min_bbox_size: int,
) -> tuple[np.ndarray, int]:
    """Filter out tiny transient blobs such as mouse cursors and compression noise."""
    if not changed_mask.any():
        return changed_mask, 0

    # Group nearby strokes (e.g. characters in a formula) before size filtering
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    grouped = cv2.dilate(changed_mask.astype(np.uint8), kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    keep_labels = np.zeros(num_labels, dtype=bool)
    total_raw_area = 0
    for label_id in range(1, num_labels):
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        # Compute raw (undilated) changed pixel area within this grouped component
        comp_mask = (labels == label_id) & changed_mask
        raw_area = int(np.count_nonzero(comp_mask))
        # Reject small mouse-pointer-sized blobs
        if raw_area < min_area_px and bw <= min_bbox_size * 2 and bh <= min_bbox_size * 2:
            continue
        if bw <= min_bbox_size and bh <= min_bbox_size:
            continue
        keep_labels[label_id] = True
        total_raw_area += raw_area

    if not keep_labels.any():
        return np.zeros_like(changed_mask, dtype=bool), 0

    filtered = keep_labels[labels] & changed_mask
    return filtered, total_raw_area


def compute_fast_ssim(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    valid_mask: np.ndarray,
    max_width: int = 640,
) -> float:
    """Compute Wang et al. SSIM in float32 using OpenCV GaussianBlur (~30x faster than skimage float64)."""
    h, w = gray_a.shape
    if w > max_width:
        scale = max_width / float(w)
        nw = max_width
        nh = max(16, int(round(h * scale)))
        a = cv2.resize(gray_a, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.resize(gray_b, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        mask = (
            cv2.resize(valid_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
            if not valid_mask.all()
            else None
        )
    else:
        a = gray_a.astype(np.float32)
        b = gray_b.astype(np.float32)
        mask = valid_mask if not valid_mask.all() else None

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ksize = (11, 11)
    sigma = 1.5

    mu1 = cv2.GaussianBlur(a, ksize, sigma)
    mu2 = cv2.GaussianBlur(b, ksize, sigma)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(a * a, ksize, sigma) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, ksize, sigma) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, ksize, sigma) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-8)

    if mask is not None and mask.any():
        return float(np.mean(ssim_map[mask]))
    return float(np.mean(ssim_map))


def compare_frames(
    feat_a: FrameFeatures,
    feat_b: FrameFeatures,
    valid_mask: np.ndarray,
    det_cfg: DetectionConfig,
    min_component_area_override: int | None = None,
) -> LocalDiffMetrics:
    """Compare two FrameFeatures using global SSIM, pHash, and local block + ink diffs."""
    gray_a = feat_a.gray
    gray_b = feat_b.gray

    ssim_score = compute_fast_ssim(gray_a, gray_b, valid_mask)
    phash_dist = int(feat_a.phash - feat_b.phash)

    abs_diff = cv2.absdiff(gray_a, gray_b)
    raw_changed = (abs_diff >= det_cfg.pixel_diff_threshold) & valid_mask

    min_area = (
        min_component_area_override
        if min_component_area_override is not None
        else det_cfg.min_note_area_px
    )
    filtered_changed, valid_changed_area = filter_cursor_and_noise_components(
        raw_changed,
        min_area_px=min_area,
        min_bbox_size=det_cfg.min_note_bbox_size,
    )

    # Pixelwise directional ink comparison with 5x5 dilation tolerance against 1-2px codec shift
    tol_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil_a = cv2.dilate(feat_a.detail_mask.astype(np.uint8), tol_kernel, iterations=1) > 0
    dil_b = cv2.dilate(feat_b.detail_mask.astype(np.uint8), tol_kernel, iterations=1) > 0

    added_ink_mask = feat_b.detail_mask & (~dil_a) & filtered_changed
    removed_ink_mask = feat_a.detail_mask & (~dil_b) & filtered_changed

    valid_total = max(1, int(np.count_nonzero(valid_mask)))
    added_detail_ratio = float(np.count_nonzero(added_ink_mask)) / valid_total
    removed_detail_ratio = float(np.count_nonzero(removed_ink_mask)) / valid_total

    # Grid block evaluation (vectorized via reduceat when grid edges are strictly increasing)
    h, w = gray_a.shape
    rows = max(1, det_cfg.grid_rows)
    cols = max(1, det_cfg.grid_cols)
    y_edges = np.linspace(0, h, rows + 1, dtype=int)
    x_edges = np.linspace(0, w, cols + 1, dtype=int)
    y_starts = y_edges[:-1]
    x_starts = x_edges[:-1]

    if (
        len(y_starts) == rows
        and len(x_starts) == cols
        and np.all(np.diff(y_edges) > 0)
        and np.all(np.diff(x_edges) > 0)
    ):
        def _block_sum(mask_2d: np.ndarray) -> np.ndarray:
            return np.add.reduceat(
                np.add.reduceat(mask_2d.astype(np.int32), y_starts, axis=0),
                x_starts,
                axis=1,
            )

        b_total = np.outer(np.diff(y_edges), np.diff(x_edges)).astype(np.float64)
        b_valid_cnt = _block_sum(valid_mask)
        valid_grid = b_valid_cnt >= (0.2 * b_total)
        valid_blocks = int(np.count_nonzero(valid_grid))

        b_changed = _block_sum(filtered_changed)
        b_detail_a = _block_sum(feat_a.detail_mask)
        b_detail_b = _block_sum(feat_b.detail_mask)
        b_removed = _block_sum(removed_ink_mask)
        b_added = _block_sum(added_ink_mask)

        ratios = np.where(valid_grid, b_changed / np.maximum(1, b_valid_cnt), 0.0)
        max_block_changed_ratio = float(np.max(ratios)) if valid_blocks > 0 else 0.0
        changed_blocks = int(np.count_nonzero(valid_grid & (ratios >= det_cfg.block_change_ratio_threshold)))

        erased_cond = (
            valid_grid
            & (b_detail_a >= 30)
            & (
                ((b_removed / np.maximum(1, b_detail_a)) >= det_cfg.erase_block_loss_ratio)
                | ((b_removed >= 90) & (b_removed > b_added * 2.5))
            )
        )
        erased_blocks = int(np.count_nonzero(erased_cond))

        added_cond_1 = valid_grid & (b_added >= 25) & ((b_added / np.maximum(1, b_valid_cnt)) >= 0.004)
        added_cond_2 = (
            valid_grid
            & (~added_cond_1)
            & ((b_detail_b - b_detail_a) >= 35)
            & (ratios >= det_cfg.block_change_ratio_threshold)
        )
        added_blocks = int(np.count_nonzero(added_cond_1 | added_cond_2))
    else:
        valid_blocks = 0
        changed_blocks = 0
        erased_blocks = 0
        added_blocks = 0
        max_block_changed_ratio = 0.0

        for r in range(rows):
            y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
            for c in range(cols):
                x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
                b_valid = valid_mask[y0:y1, x0:x1]
                b_valid_cnt = int(np.count_nonzero(b_valid))
                b_total = max(1, (y1 - y0) * (x1 - x0))
                if b_valid_cnt < 0.2 * b_total:
                    continue
                valid_blocks += 1

                b_changed = int(np.count_nonzero(filtered_changed[y0:y1, x0:x1]))
                ratio = b_changed / max(1, b_valid_cnt)
                if ratio > max_block_changed_ratio:
                    max_block_changed_ratio = ratio
                if ratio >= det_cfg.block_change_ratio_threshold:
                    changed_blocks += 1

                b_detail_a = int(np.count_nonzero(feat_a.detail_mask[y0:y1, x0:x1]))
                b_detail_b = int(np.count_nonzero(feat_b.detail_mask[y0:y1, x0:x1]))
                b_removed = int(np.count_nonzero(removed_ink_mask[y0:y1, x0:x1]))
                b_added = int(np.count_nonzero(added_ink_mask[y0:y1, x0:x1]))

                if b_detail_a >= 30 and (
                    (b_removed / max(1, b_detail_a)) >= det_cfg.erase_block_loss_ratio
                    or (b_removed >= 90 and b_removed > b_added * 2.5)
                ):
                    erased_blocks += 1
                if b_added >= 25 and (b_added / max(1, b_valid_cnt)) >= 0.004:
                    added_blocks += 1
                elif b_detail_b - b_detail_a >= 35 and ratio >= det_cfg.block_change_ratio_threshold:
                    added_blocks += 1
    changed_block_ratio = changed_blocks / max(1, valid_blocks)
    has_significant_local_change = (
        changed_blocks >= det_cfg.note_add_min_blocks
        or added_blocks >= 1
        or erased_blocks >= 1
        or removed_detail_ratio >= det_cfg.erase_min_removed_detail
    )

    return LocalDiffMetrics(
        ssim=ssim_score,
        phash_dist=phash_dist,
        changed_blocks=changed_blocks,
        changed_block_ratio=changed_block_ratio,
        max_block_changed_ratio=max_block_changed_ratio,
        valid_changed_area=valid_changed_area,
        added_detail_ratio=added_detail_ratio,
        removed_detail_ratio=removed_detail_ratio,
        erased_blocks=erased_blocks,
        added_blocks=added_blocks,
        has_significant_local_change=has_significant_local_change,
    )
