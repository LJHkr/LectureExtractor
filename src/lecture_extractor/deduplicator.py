"""Deduplication and slide-version retention using SSIM, pHash, and local image diffing."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import cv2
import numpy as np

from .config import ExtractorConfig, resolve_region_to_pixels
from .models import CandidateFrame, SlideRecord
from .vision_metrics import FrameFeatures, build_valid_mask, compare_frames, extract_frame_features


@dataclass
class DedupStats:
    candidates_total: int
    slides_kept: int
    duplicates_removed: int
    collapsed_incremental: int
    erasure_versions_retained: int


def _load_candidate_features(
    cand: CandidateFrame,
    cfg: ExtractorConfig,
) -> tuple[FrameFeatures, np.ndarray]:
    bgr = cv2.imread(cand.image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Missing candidate image: {cand.image_path}")
    h, w = bgr.shape[:2]
    ah, aw = h, w
    if aw > cfg.video.analysis_max_width:
        scale = cfg.video.analysis_max_width / float(aw)
        aw = cfg.video.analysis_max_width
        ah = max(1, int(round(ah * scale)))

    # Exclude regions were already relative to cropped or full frame
    exclude_px: list[tuple[int, int, int, int]] = []
    if cfg.video.exclude_regions:
        # Approximate full size from crop_region if set
        crop_px = (
            resolve_region_to_pixels(cfg.video.crop_region, w, h)
            if cfg.video.crop_region is not None
            else None
        )
        for reg in cfg.video.exclude_regions:
            rx, ry, rw, rh = resolve_region_to_pixels(reg, w, h)
            if crop_px is None:
                exclude_px.append((rx, ry, rw, rh))

    valid_mask = build_valid_mask(aw, ah, exclude_px, w, h)
    feat = extract_frame_features(
        bgr,
        frame_index=cand.frame_index,
        timestamp=cand.timestamp,
        valid_mask=valid_mask,
        analysis_max_width=cfg.video.analysis_max_width,
        det_cfg=cfg.detection,
    )
    del bgr
    return feat, valid_mask


def _is_true_duplicate(
    feat_a: FrameFeatures,
    feat_b: FrameFeatures,
    valid_mask: np.ndarray,
    cfg: ExtractorConfig,
) -> tuple[bool, float, int]:
    """Return True ONLY when global SSIM, pHash, AND local block diff all agree no meaningful difference exists."""
    diff = compare_frames(
        feat_a,
        feat_b,
        valid_mask,
        cfg.detection,
        min_component_area_override=cfg.dedup.local_min_component_area_px,
    )
    # Never drop a frame that has a localized new formula, note, or erasure!
    if diff.has_significant_local_change:
        return False, diff.ssim, diff.phash_dist
    if diff.max_block_changed_ratio >= cfg.dedup.local_max_block_diff_ratio:
        return False, diff.ssim, diff.phash_dist
    is_dup = (
        diff.ssim >= cfg.dedup.ssim_threshold
        and diff.phash_dist <= cfg.dedup.phash_threshold
    )
    return is_dup, diff.ssim, diff.phash_dist


def _is_blank_or_placeholder(feat: FrameFeatures, cfg: ExtractorConfig) -> bool:
    """Detect pure black/white transition frames, blank blur flashes, or uniform placeholder screens."""
    if feat.detail_score < cfg.dedup.min_slide_detail_score:
        return True
    if feat.detail_score < cfg.dedup.blank_max_detail_score and float(np.std(feat.gray)) < cfg.dedup.blank_max_gray_std:
        return True
    return False


def _suppress_transient_overlays(
    candidates: list[CandidateFrame],
    cfg: ExtractorConfig,
    max_transient_duration: float = 4.5,
) -> tuple[list[CandidateFrame], int]:
    if len(candidates) < 3:
        return candidates, 0

    feats_cache: dict[int, tuple[FrameFeatures, np.ndarray]] = {}

    def _get_feat(c: CandidateFrame) -> tuple[FrameFeatures, np.ndarray]:
        if c.candidate_id not in feats_cache:
            feats_cache[c.candidate_id] = _load_candidate_features(c, cfg)
        return feats_cache[c.candidate_id]

    kept = list(candidates)
    removed = 0
    changed = True
    while changed and len(kept) >= 3:
        changed = False
        for i in range(1, len(kept) - 1):
            prev_c = kept[i - 1]
            mid_c = kept[i]
            next_c = kept[i + 1]

            mid_dur = mid_c.end_time - mid_c.start_time
            if mid_dur > max_transient_duration:
                continue
            if mid_c.slide_group_id != prev_c.slide_group_id or next_c.slide_group_id != prev_c.slide_group_id:
                continue
            if next_c.version_index <= mid_c.version_index:
                continue

            feat_prev, mask_prev = _get_feat(prev_c)
            feat_next, _ = _get_feat(next_c)
            direct_diff = compare_frames(feat_prev, feat_next, mask_prev, cfg.detection)

            # True transient UI popup: prev and next stay on same slide with no real erasure/loss
            is_revert_to_prev = (
                direct_diff.erased_blocks == 0
                and direct_diff.removed_detail_ratio < 0.0005
                and direct_diff.ssim >= 0.990
                and direct_diff.phash_dist <= 4
            )
            if is_revert_to_prev:
                dropped_ver = mid_c.version_index
                next_c.start_time = min(next_c.start_time, mid_c.start_time)
                delta_ver = next_c.version_index - prev_c.version_index
                if delta_ver > 0:
                    for k in range(i + 1, len(kept)):
                        if kept[k].slide_group_id == prev_c.slide_group_id and kept[k].version_index >= dropped_ver:
                            kept[k].version_index = max(prev_c.version_index, kept[k].version_index - delta_ver)
                if next_c.detection_type in {"post_erase", "note_modify"}:
                    next_c.detection_type = "note_add"
                kept.pop(i)
                removed += 1
                changed = True
                break

    return kept, removed


def deduplicate_and_select_slides(
    candidates: list[CandidateFrame],
    slides_dir: Path,
    cfg: ExtractorConfig,
) -> tuple[list[SlideRecord], DedupStats]:
    """Deduplicate candidates while preserving added formulas/notes and multi-version erasures."""
    if not candidates:
        return [], DedupStats(0, 0, 0, 0, 0)

    slides_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale slides from interrupted previous run before writing final slides
    for old_file in slides_dir.glob("slide_*"):
        if old_file.is_file():
            old_file.unlink()

    collapsed_incremental = 0
    candidates_clean, transient_removed = _suppress_transient_overlays(candidates, cfg)
    duplicates_removed = transient_removed

    # Step 1: Under "most_complete" mode, for the SAME (slide_group_id, version_index),
    # collapse strictly-additive incremental states into the most complete frame,
    # while keeping multiple versions whenever erasure/overwrite bumped version_index.
    grouped_candidates: list[CandidateFrame] = []
    if cfg.dedup.same_slide_keep_mode == "most_complete":
        i = 0
        while i < len(candidates_clean):
            grp = candidates_clean[i].slide_group_id
            ver = candidates_clean[i].version_index
            j = i + 1
            while (
                j < len(candidates_clean)
                and candidates_clean[j].slide_group_id == grp
                and candidates_clean[j].version_index == ver
            ):
                j += 1

            run = candidates_clean[i:j]
            if len(run) == 1:
                grouped_candidates.append(run[0])
            else:
                # Pick frame with highest detail_score (breaking ties toward latest settled frame)
                best = max(run, key=lambda c: (round(c.detail_score, 6), c.timestamp))
                merged = CandidateFrame(
                    candidate_id=best.candidate_id,
                    frame_index=best.frame_index,
                    timestamp=best.timestamp,
                    start_time=run[0].start_time,
                    end_time=run[-1].end_time,
                    detection_type=best.detection_type if best.detection_type != "initial" else run[-1].detection_type,
                    slide_group_id=grp,
                    version_index=ver,
                    image_path=best.image_path,
                    width=best.width,
                    height=best.height,
                    detail_score=best.detail_score,
                    ssim_to_prev=run[0].ssim_to_prev,
                    phash=best.phash,
                    phash_dist_to_prev=run[0].phash_dist_to_prev,
                    changed_blocks=max(c.changed_blocks for c in run),
                    added_detail_ratio=sum(c.added_detail_ratio for c in run),
                    removed_detail_ratio=max(c.removed_detail_ratio for c in run),
                    reason=f"most complete of {len(run)} progressive states",
                )
                grouped_candidates.append(merged)
                collapsed_incremental += len(run) - 1
            i = j
    else:
        grouped_candidates = list(candidates_clean)
    # Step 1b: Collapse consecutive pure-wipe post_erase steps with no new notes into final post-erase state
    if cfg.dedup.same_slide_keep_mode == "most_complete" and len(grouped_candidates) >= 2:
        merged_erases: list[CandidateFrame] = []
        for cand in grouped_candidates:
            if (
                merged_erases
                and cand.slide_group_id == merged_erases[-1].slide_group_id
                and cand.detection_type == "post_erase"
                and merged_erases[-1].detection_type == "post_erase"
                and cand.added_detail_ratio < 0.00025
            ):
                prev_er = merged_erases[-1]
                cand.start_time = min(cand.start_time, prev_er.start_time)
                cand.removed_detail_ratio += prev_er.removed_detail_ratio
                merged_erases[-1] = cand
                collapsed_incremental += 1
            else:
                merged_erases.append(cand)
        grouped_candidates = merged_erases

    # Step 2: Blank filtering + adjacent & optional non-adjacent deduplication
    kept_candidates: list[CandidateFrame] = []
    kept_features: list[tuple[FrameFeatures, np.ndarray]] = []
    skipped_blanks: list[CandidateFrame] = []
    prev_feat: FrameFeatures | None = None
    prev_mask: np.ndarray | None = None

    def _process_loaded(cand: CandidateFrame, curr_feat: FrameFeatures, curr_mask: np.ndarray) -> None:
        nonlocal duplicates_removed, prev_feat, prev_mask
        if cfg.dedup.filter_blank_frames and _is_blank_or_placeholder(curr_feat, cfg):
            skipped_blanks.append(cand)
            if kept_candidates:
                kept_candidates[-1].end_time = max(kept_candidates[-1].end_time, cand.end_time)
            duplicates_removed += 1
            return

        if prev_feat is None or prev_mask is None:
            if skipped_blanks:
                cand.start_time = min(cand.start_time, skipped_blanks[0].start_time)
            kept_candidates.append(cand)
            kept_features.append((curr_feat, curr_mask))
            prev_feat = curr_feat
            prev_mask = curr_mask
            return

        is_dup, ssim_val, phash_dist = _is_true_duplicate(prev_feat, curr_feat, curr_mask, cfg)
        if is_dup and cand.detection_type not in {"before_erase", "post_erase"}:
            kept_candidates[-1].end_time = max(kept_candidates[-1].end_time, cand.end_time)
            duplicates_removed += 1
            return

        if cfg.dedup.dedup_non_adjacent and cand.detection_type not in {"before_erase", "post_erase"}:
            for k_feat, _ in kept_features[:-1]:
                if int(k_feat.phash - curr_feat.phash) <= cfg.dedup.phash_threshold:
                    k_dup, _, _ = _is_true_duplicate(k_feat, curr_feat, curr_mask, cfg)
                    if k_dup:
                        kept_candidates[-1].end_time = max(kept_candidates[-1].end_time, cand.end_time)
                        duplicates_removed += 1
                        return

        cand.ssim_to_prev = ssim_val
        cand.phash_dist_to_prev = phash_dist
        kept_candidates.append(cand)
        kept_features.append((curr_feat, curr_mask))
        prev_feat = curr_feat
        prev_mask = curr_mask

    load_workers = min(4, os.cpu_count() or 2, max(1, len(grouped_candidates)))
    if load_workers > 1 and len(grouped_candidates) > 1:
        with ThreadPoolExecutor(max_workers=load_workers) as load_pool:
            for chunk_start in range(0, len(grouped_candidates), 16):
                chunk = grouped_candidates[chunk_start : chunk_start + 16]
                loaded = list(load_pool.map(lambda c: _load_candidate_features(c, cfg), chunk))
                for cand, (curr_feat, curr_mask) in zip(chunk, loaded):
                    _process_loaded(cand, curr_feat, curr_mask)
    else:
        for cand in grouped_candidates:
            curr_feat, curr_mask = _load_candidate_features(cand, cfg)
            _process_loaded(cand, curr_feat, curr_mask)

    # Safety fallback: never return 0 slides when input candidates were non-empty
    if not kept_candidates and skipped_blanks:
        best_blank = max(skipped_blanks, key=lambda c: (round(c.detail_score, 6), -c.timestamp))
        best_blank.start_time = min(c.start_time for c in skipped_blanks)
        best_blank.end_time = max(c.end_time for c in skipped_blanks)
        kept_candidates.append(best_blank)
        duplicates_removed = max(0, duplicates_removed - 1)
    # Count distinct slide groups with >1 version retained (erasure/overwrite multi-versioning)
    versions_per_group: dict[int, set[int]] = {}
    for c in kept_candidates:
        versions_per_group.setdefault(c.slide_group_id, set()).add(c.version_index)
    erasure_versions_retained = sum(
        len(vers) - 1 for vers in versions_per_group.values() if len(vers) > 1
    )

    # Step 3: Materialize original-resolution lossless PNGs in slides/
    ext = cfg.output.image_format.lower().lstrip(".")
    records: list[SlideRecord] = []
    for idx, cand in enumerate(kept_candidates, start=1):
        mins = int(cand.timestamp // 60)
        secs = int(cand.timestamp % 60)
        filename = f"slide_{idx:04d}_{mins:02d}m{secs:02d}s.{ext}"
        dest_path = slides_dir / filename
        shutil.copy2(cand.image_path, dest_path)

        records.append(
            SlideRecord(
                slide_id=idx,
                slide_group_id=cand.slide_group_id,
                version_index=cand.version_index,
                timestamp=cand.timestamp,
                start_time=cand.start_time,
                end_time=cand.end_time,
                detection_type=cand.detection_type,
                image_path=f"slides/{filename}",
                width=cand.width,
                height=cand.height,
                detail_score=cand.detail_score,
                ssim_to_prev=cand.ssim_to_prev,
                phash_dist_to_prev=cand.phash_dist_to_prev,
                notes=cand.reason,
            )
        )

    stats = DedupStats(
        candidates_total=len(candidates),
        slides_kept=len(records),
        duplicates_removed=duplicates_removed,
        collapsed_incremental=collapsed_incremental,
        erasure_versions_retained=erasure_versions_retained,
    )
    return records, stats
