"""Streaming OpenCV video analyzer for slide turns, board updates, notes, and erasures."""

from __future__ import annotations
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Callable
import cv2
import numpy as np

from .config import ExtractorConfig, resolve_region_to_pixels
from .models import CandidateFrame, DetectionType, VideoMetadata
from .vision_metrics import (
    FrameFeatures,
    build_valid_mask,
    compare_frames,
    compute_fast_ssim,
    extract_frame_features,
)


@dataclass
class _FrameHolder:
    feat: FrameFeatures
    bgr: np.ndarray
    start_time: float


def probe_cv2_metadata(video_path: Path, has_audio: bool = True) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video with OpenCV: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            fps = 25.0
        duration = total_frames / fps if total_frames > 0 else 0.0
    finally:
        cap.release()

    return VideoMetadata(
        source_path=str(video_path),
        filename=video_path.name,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration=duration,
        has_audio=has_audio,
    )


def _save_lossless_frame(bgr: np.ndarray, out_path: Path, image_format: str = "png") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = image_format.lower().lstrip(".")
    if ext == "png":
        # Compression level 3 balances fast write speed and lossless quality
        ok = cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        ok = cv2.imwrite(str(out_path), bgr)
    if not ok:
        raise RuntimeError(f"Failed to write frame image to {out_path}")


class _CornerPipDetector:
    """Conservatively detects flickering corner webcam boxes and small ticking corner clocks."""

    def __init__(
        self,
        height: int,
        width: int,
        corner_frac: float,
        activity_thr: float,
        clock_w_frac: float = 0.16,
        clock_h_frac: float = 0.09,
    ) -> None:
        self.h = height
        self.w = width
        self.cw = max(1, int(round(width * corner_frac)))
        self.ch = max(1, int(round(height * corner_frac)))
        self.clock_w = max(1, int(round(width * clock_w_frac)))
        self.clock_h = max(1, int(round(height * clock_h_frac)))
        self.activity_thr = activity_thr
        self.corners = {
            "tl": (0, 0, self.cw, self.ch),
            "tr": (width - self.cw, 0, width, self.ch),
            "bl": (0, height - self.ch, self.cw, height),
            "br": (width - self.cw, height - self.ch, width, height),
        }
        self.clock_corners = {
            "tl": (0, 0, self.clock_w, self.clock_h),
            "tr": (width - self.clock_w, 0, width, self.clock_h),
            "bl": (0, height - self.clock_h, self.clock_w, height),
            "br": (width - self.clock_w, height - self.clock_h, width, height),
        }
        self.corner_active_hits = {k: 0 for k in self.corners}
        self.quiet_outside_samples = 0
        self.clock_active_hits = {k: 0 for k in self.clock_corners}
        self.clock_quiet_samples = 0
        self.pip_locked_mask: np.ndarray | None = None
        self.clock_locked_mask: np.ndarray | None = None
        self.locked_mask: np.ndarray | None = None

    def update(self, prev_gray: np.ndarray, curr_gray: np.ndarray, pixel_thr: int) -> np.ndarray | None:
        if self.pip_locked_mask is not None and self.clock_locked_mask is not None:
            return self.locked_mask

        diff = cv2.absdiff(prev_gray, curr_gray) >= pixel_thr
        if self.locked_mask is not None:
            diff = diff & self.locked_mask
        total_changed = int(np.count_nonzero(diff))
        if total_changed == 0:
            return self.locked_mask

        # Tier 1: Large PiP webcam corner box
        if self.pip_locked_mask is None:
            best_corner = None
            best_corner_cnt = 0
            for name, (x0, y0, x1, y1) in self.corners.items():
                cnt = int(np.count_nonzero(diff[y0:y1, x0:x1]))
                if cnt > best_corner_cnt:
                    best_corner_cnt = cnt
                    best_corner = name

            if best_corner is not None:
                outside_changed = total_changed - best_corner_cnt
                outside_ratio = outside_changed / max(1, self.h * self.w - self.cw * self.ch)
                corner_ratio = best_corner_cnt / max(1, self.cw * self.ch)
                if corner_ratio >= 0.015 and outside_ratio < 0.002:
                    self.quiet_outside_samples += 1
                    self.corner_active_hits[best_corner] += 1

                if self.quiet_outside_samples >= 20:
                    for name, hits in self.corner_active_hits.items():
                        if hits / self.quiet_outside_samples >= self.activity_thr:
                            x0, y0, x1, y1 = self.corners[name]
                            mask = np.ones((self.h, self.w), dtype=bool)
                            mask[y0:y1, x0:x1] = False
                            self.pip_locked_mask = mask
                            self.locked_mask = (
                                mask if self.clock_locked_mask is None else (self.clock_locked_mask & mask)
                            )
                            break

        # Tier 2: Small ticking clock / timestamp overlay at extreme corner
        if self.clock_locked_mask is None:
            best_clk = None
            best_clk_cnt = 0
            for name, (x0, y0, x1, y1) in self.clock_corners.items():
                cnt = int(np.count_nonzero(diff[y0:y1, x0:x1]))
                if cnt > best_clk_cnt:
                    best_clk_cnt = cnt
                    best_clk = name

            if best_clk is not None:
                outside_clk = total_changed - best_clk_cnt
                outside_clk_ratio = outside_clk / max(1, self.h * self.w - self.clock_w * self.clock_h)
                if best_clk_cnt >= 12 and outside_clk_ratio < 0.0008:
                    self.clock_quiet_samples += 1
                    self.clock_active_hits[best_clk] += 1

                if self.clock_quiet_samples >= 15:
                    for name, hits in self.clock_active_hits.items():
                        if hits / self.clock_quiet_samples >= self.activity_thr:
                            x0, y0, x1, y1 = self.clock_corners[name]
                            mask = np.ones((self.h, self.w), dtype=bool)
                            mask[y0:y1, x0:x1] = False
                            self.clock_locked_mask = mask
                            self.locked_mask = (
                                mask if self.pip_locked_mask is None else (self.pip_locked_mask & mask)
                            )
                            break

        return self.locked_mask


def analyze_video_stream(
    video_path: Path,
    candidates_dir: Path,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
    progress_callback: Callable[[float, float], None] | None = None,
) -> tuple[list[CandidateFrame], int]:
    """Stream video via OpenCV at configured FPS and emit candidate keyframes.

    Memory stays bounded for 16GB RAM: only a handful of frames reside in memory at once;
    full-resolution candidate frames are written immediately to disk as lossless PNGs.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    det_cfg = cfg.detection
    vid_cfg = cfg.video
    sample_interval = 1.0 / vid_cfg.sample_fps

    crop_px: tuple[int, int, int, int] | None = None
    if vid_cfg.crop_region is not None:
        crop_px = resolve_region_to_pixels(vid_cfg.crop_region, metadata.width, metadata.height)

    eff_w = crop_px[2] if crop_px else metadata.width
    eff_h = crop_px[3] if crop_px else metadata.height

    exclude_px_list: list[tuple[int, int, int, int]] = []
    for reg in vid_cfg.exclude_regions:
        rx, ry, rw, rh = resolve_region_to_pixels(reg, metadata.width, metadata.height)
        if crop_px is not None:
            cx, cy, cw, ch = crop_px
            rx -= cx
            ry -= cy
            x0 = max(0, rx)
            y0 = max(0, ry)
            x1 = min(cw, rx + rw)
            y1 = min(ch, ry + rh)
            if x1 > x0 and y1 > y0:
                exclude_px_list.append((x0, y0, x1 - x0, y1 - y0))
        else:
            exclude_px_list.append((rx, ry, rw, rh))

    candidates: list[CandidateFrame] = []
    frames_sampled = 0
    candidate_counter = 0

    base_valid_mask: np.ndarray | None = None
    pip_detector: _CornerPipDetector | None = None

    episode_peak: _FrameHolder | None = None
    streak_peak: _FrameHolder | None = None
    pre_erase_holder: _FrameHolder | None = None
    last_emitted: CandidateFrame | None = None
    last_emitted_feat: FrameFeatures | None = None
    prev_feat: FrameFeatures | None = None
    prev_bgr: np.ndarray | None = None

    slide_group_id = 1
    version_index = 1
    quiet_count = 0
    pending_mode: str | None = None  # "slide_change" | "erasure" | "note_add" | None
    pending_since: float = 0.0

    write_sem = threading.Semaphore(6)
    write_pool = ThreadPoolExecutor(max_workers=2)
    write_futures: list[Future[None]] = []

    def _write_task(frame_bgr: np.ndarray, out_path: Path, image_format: str) -> None:
        try:
            _save_lossless_frame(frame_bgr, out_path, image_format)
        finally:
            write_sem.release()
    def emit_candidate(
        holder: _FrameHolder,
        detection_type: DetectionType,
        group_id: int,
        ver_idx: int,
        start_t: float,
        end_t: float,
        ssim_prev: float,
        phash_dist: int,
        changed_blocks: int,
        added_ratio: float,
        removed_ratio: float,
        reason: str,
    ) -> CandidateFrame:
        nonlocal candidate_counter, last_emitted, last_emitted_feat
        candidate_counter += 1
        ext = cfg.output.image_format.lower().lstrip(".")
        img_name = f"cand_{candidate_counter:04d}.{ext}"
        img_path = candidates_dir / img_name
        write_sem.acquire()
        try:
            fut = write_pool.submit(_write_task, holder.bgr, img_path, cfg.output.image_format)
        except Exception:
            write_sem.release()
            raise
        write_futures.append(fut)

        if last_emitted is not None and last_emitted.end_time < start_t:
            last_emitted.end_time = start_t
        cand = CandidateFrame(
            candidate_id=candidate_counter,
            frame_index=holder.feat.frame_index,
            timestamp=holder.feat.timestamp,
            start_time=start_t,
            end_time=max(end_t, start_t),
            detection_type=detection_type,
            slide_group_id=group_id,
            version_index=ver_idx,
            image_path=str(img_path),
            width=holder.feat.orig_width,
            height=holder.feat.orig_height,
            detail_score=holder.feat.detail_score,
            ssim_to_prev=ssim_prev,
            phash=str(holder.feat.phash),
            phash_dist_to_prev=phash_dist,
            changed_blocks=changed_blocks,
            added_detail_ratio=added_ratio,
            removed_detail_ratio=removed_ratio,
            reason=reason,
        )
        candidates.append(cand)
        last_emitted = cand
        last_emitted_feat = holder.feat
        return cand

    try:
        frame_idx = 0
        next_sample_t = 0.0
        fps = metadata.fps if metadata.fps > 0 else 25.0
        last_ts = 0.0

        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = pos_msec / 1000.0 if pos_msec and pos_msec > 0 else frame_idx / fps
            if ts < last_ts:
                ts = frame_idx / fps
            last_ts = ts

            if frame_idx > 0 and ts + 1e-6 < next_sample_t:
                frame_idx += 1
                continue

            ok, raw_bgr = cap.retrieve()
            if not ok or raw_bgr is None:
                frame_idx += 1
                continue

            next_sample_t = ts + sample_interval
            frames_sampled += 1
            if crop_px is not None:
                cx, cy, cw, ch = crop_px
                bgr = raw_bgr[cy : cy + ch, cx : cx + cw]
            else:
                bgr = raw_bgr

            if base_valid_mask is None:
                ah, aw = bgr.shape[:2]
                if aw > vid_cfg.analysis_max_width:
                    scale = vid_cfg.analysis_max_width / float(aw)
                    aw = vid_cfg.analysis_max_width
                    ah = max(1, int(round(ah * scale)))
                base_valid_mask = build_valid_mask(aw, ah, exclude_px_list, eff_w, eff_h)
                if vid_cfg.auto_suppress_pip:
                    pip_detector = _CornerPipDetector(
                        ah,
                        aw,
                        corner_frac=vid_cfg.pip_corner_max_fraction,
                        activity_thr=vid_cfg.pip_activity_ratio_threshold,
                        clock_w_frac=vid_cfg.clock_corner_width_fraction,
                        clock_h_frac=vid_cfg.clock_corner_height_fraction,
                    )

            # Downscale & grayscale once per sampled frame before full feature extraction
            bh, bw = bgr.shape[:2]
            if bw > vid_cfg.analysis_max_width:
                scale = vid_cfg.analysis_max_width / float(bw)
                nw = vid_cfg.analysis_max_width
                nh = max(1, int(round(bh * scale)))
                gray_small = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            else:
                gray_small = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            active_mask = base_valid_mask
            prev_pip_mask = pip_detector.locked_mask if pip_detector is not None else None
            if pip_detector is not None and prev_feat is not None:
                pip_mask = pip_detector.update(prev_feat.gray, gray_small, det_cfg.pixel_diff_threshold)
                if pip_mask is not None:
                    active_mask = base_valid_mask & pip_mask
            mask_just_changed = (
                pip_detector is not None and pip_detector.locked_mask is not prev_pip_mask
            )
            if mask_just_changed and prev_feat is not None and prev_bgr is not None:
                prev_feat = extract_frame_features(
                    prev_bgr,
                    frame_index=prev_feat.frame_index,
                    timestamp=prev_feat.timestamp,
                    valid_mask=active_mask,
                    analysis_max_width=vid_cfg.analysis_max_width,
                    det_cfg=det_cfg,
                    precomputed_gray=prev_feat.gray,
                )
                if episode_peak is not None:
                    ep_feat = extract_frame_features(
                        episode_peak.bgr,
                        frame_index=episode_peak.feat.frame_index,
                        timestamp=episode_peak.feat.timestamp,
                        valid_mask=active_mask,
                        analysis_max_width=vid_cfg.analysis_max_width,
                        det_cfg=det_cfg,
                        precomputed_gray=episode_peak.feat.gray,
                    )
                    episode_peak = _FrameHolder(feat=ep_feat, bgr=episode_peak.bgr, start_time=episode_peak.start_time)

            # Fast skip static frames BEFORE computing detail_mask / pHash / connected components
            if prev_feat is not None and pending_mode is None and not mask_just_changed:
                raw_diff = (cv2.absdiff(prev_feat.gray, gray_small) >= det_cfg.pixel_diff_threshold) & active_mask
                if int(np.count_nonzero(raw_diff)) < det_cfg.min_note_area_px:
                    if compute_fast_ssim(prev_feat.gray, gray_small, active_mask) >= 0.998:
                        prev_bgr = bgr
                        if progress_callback and metadata.duration > 0:
                            progress_callback(ts, metadata.duration)
                        frame_idx += 1
                        continue

            curr_feat = extract_frame_features(
                bgr,
                frame_index=frame_idx,
                timestamp=ts,
                valid_mask=active_mask,
                analysis_max_width=vid_cfg.analysis_max_width,
                det_cfg=det_cfg,
                precomputed_gray=gray_small,
            )

            if episode_peak is None or prev_feat is None:
                holder = _FrameHolder(feat=curr_feat, bgr=bgr.copy(), start_time=ts)
                episode_peak = holder
                streak_peak = holder
                emit_candidate(
                    holder,
                    detection_type="initial",
                    group_id=slide_group_id,
                    ver_idx=version_index,
                    start_t=ts,
                    end_t=ts,
                    ssim_prev=1.0,
                    phash_dist=0,
                    changed_blocks=0,
                    added_ratio=0.0,
                    removed_ratio=0.0,
                    reason="initial frame",
                )
                prev_feat = curr_feat
                prev_bgr = bgr
                if progress_callback and metadata.duration > 0:
                    progress_callback(ts, metadata.duration)
                frame_idx += 1
                continue

            step_diff = compare_frames(prev_feat, curr_feat, active_mask, det_cfg)
            is_quiet = (
                not step_diff.has_significant_local_change
                and step_diff.changed_blocks == 0
                and step_diff.ssim >= 0.992
            )
            quiet_count = quiet_count + 1 if is_quiet else 0

            # Fast skip when frame has no valid non-cursor change and nothing is pending
            if (
                pending_mode is None
                and step_diff.valid_changed_area == 0
                and step_diff.ssim >= 0.998
            ):
                prev_feat = curr_feat
                prev_bgr = bgr
                if progress_callback and metadata.duration > 0:
                    progress_callback(ts, metadata.duration)
                frame_idx += 1
                continue

            peak_diff = compare_frames(episode_peak.feat, curr_feat, active_mask, det_cfg)

            is_major_change = (
                peak_diff.ssim < det_cfg.slide_change_ssim
                or (
                    peak_diff.phash_dist >= det_cfg.slide_change_phash_dist
                    and peak_diff.changed_block_ratio >= det_cfg.slide_change_block_ratio
                )
            )
            is_erasure = (not is_major_change) and (
                peak_diff.erased_blocks >= det_cfg.erase_min_blocks
                or peak_diff.removed_detail_ratio >= det_cfg.erase_min_removed_detail
            )
            is_note_change = (not is_major_change) and (not is_erasure) and peak_diff.has_significant_local_change

            # Track continuous writing peak before any erasure/flip begins
            if not is_major_change and not is_erasure:
                if streak_peak is None or curr_feat.detail_score >= streak_peak.feat.detail_score:
                    streak_peak = _FrameHolder(feat=curr_feat, bgr=bgr.copy(), start_time=ts)

            if is_major_change:
                if pending_mode != "slide_change":
                    pending_mode = "slide_change"
                    pending_since = ts
                    pre_erase_holder = streak_peak or episode_peak
            elif is_erasure:
                if pending_mode not in {"erasure", "slide_change"}:
                    pending_mode = "erasure"
                    pending_since = ts
                    pre_erase_holder = streak_peak or episode_peak
            elif is_note_change:
                if pending_mode is None:
                    pending_mode = "note_add"
                    pending_since = ts
                elif pending_mode in {"erasure", "slide_change"}:
                    # Transient occlusion/menu resolved into simple note addition
                    pending_mode = "note_add"
                    pre_erase_holder = None
            else:
                # Reverted back to episode_peak (e.g. hand moved away or cursor/menu vanished)
                if pending_mode is not None and quiet_count >= det_cfg.settle_frames:
                    pending_mode = None
                    pre_erase_holder = None

            force_flush = (
                pending_mode is not None
                and (ts - pending_since) >= det_cfg.max_unsettle_seconds
            )
            settled = pending_mode is not None and (quiet_count >= det_cfg.settle_frames or force_flush)

            if settled:
                # Always verify settled classification against actual peak_diff
                if pending_mode == "erasure" and not is_erasure:
                    pending_mode = "slide_change" if is_major_change else ("note_add" if is_note_change else None)
                elif pending_mode == "slide_change" and not is_major_change:
                    pending_mode = "erasure" if is_erasure else ("note_add" if is_note_change else None)

            if settled and pending_mode is not None:
                if pending_mode == "slide_change":
                    # Preserve unwritten pre-flip peak notes if richer than last emitted
                    if pre_erase_holder is not None and last_emitted_feat is not None:
                        pre_diff = compare_frames(last_emitted_feat, pre_erase_holder.feat, active_mask, det_cfg)
                        if pre_diff.has_significant_local_change and pre_diff.ssim >= det_cfg.slide_change_ssim:
                            emit_candidate(
                                pre_erase_holder,
                                detection_type="note_add",
                                group_id=slide_group_id,
                                ver_idx=version_index,
                                start_t=pre_erase_holder.start_time,
                                end_t=pending_since,
                                ssim_prev=pre_diff.ssim,
                                phash_dist=pre_diff.phash_dist,
                                changed_blocks=pre_diff.changed_blocks,
                                added_ratio=pre_diff.added_detail_ratio,
                                removed_ratio=pre_diff.removed_detail_ratio,
                                reason="pre-transition peak notes",
                            )
                    elif last_emitted is not None:
                        last_emitted.end_time = pending_since

                    slide_group_id += 1
                    version_index = 1
                    new_holder = _FrameHolder(feat=curr_feat, bgr=bgr.copy(), start_time=pending_since)
                    emit_candidate(
                        new_holder,
                        detection_type="slide_change",
                        group_id=slide_group_id,
                        ver_idx=version_index,
                        start_t=pending_since,
                        end_t=ts,
                        ssim_prev=peak_diff.ssim,
                        phash_dist=peak_diff.phash_dist,
                        changed_blocks=peak_diff.changed_blocks,
                        added_ratio=peak_diff.added_detail_ratio,
                        removed_ratio=peak_diff.removed_detail_ratio,
                        reason=f"slide transition (ssim={peak_diff.ssim:.3f}, phash={peak_diff.phash_dist})",
                    )
                    episode_peak = new_holder
                    streak_peak = new_holder
                    pre_erase_holder = None
                    pending_mode = None

                elif pending_mode == "erasure":
                    # Preserve pre-erasure peak frame
                    if pre_erase_holder is not None and last_emitted_feat is not None:
                        pre_diff = compare_frames(last_emitted_feat, pre_erase_holder.feat, active_mask, det_cfg)
                        if pre_diff.has_significant_local_change:
                            emit_candidate(
                                pre_erase_holder,
                                detection_type="before_erase",
                                group_id=slide_group_id,
                                ver_idx=version_index,
                                start_t=pre_erase_holder.start_time,
                                end_t=pending_since,
                                ssim_prev=pre_diff.ssim,
                                phash_dist=pre_diff.phash_dist,
                                changed_blocks=pre_diff.changed_blocks,
                                added_ratio=pre_diff.added_detail_ratio,
                                removed_ratio=pre_diff.removed_detail_ratio,
                                reason="captured peak content immediately before erasure",
                            )
                        elif last_emitted is not None:
                            last_emitted.end_time = pending_since

                    version_index += 1
                    post_type: DetectionType = (
                        "note_modify" if peak_diff.added_blocks >= 1 else "post_erase"
                    )
                    new_holder = _FrameHolder(feat=curr_feat, bgr=bgr.copy(), start_time=pending_since)
                    emit_candidate(
                        new_holder,
                        detection_type=post_type,
                        group_id=slide_group_id,
                        ver_idx=version_index,
                        start_t=pending_since,
                        end_t=ts,
                        ssim_prev=peak_diff.ssim,
                        phash_dist=peak_diff.phash_dist,
                        changed_blocks=peak_diff.changed_blocks,
                        added_ratio=peak_diff.added_detail_ratio,
                        removed_ratio=peak_diff.removed_detail_ratio,
                        reason=f"erasure/overwrite detected (erased_blocks={peak_diff.erased_blocks})",
                    )
                    episode_peak = new_holder
                    streak_peak = new_holder
                    pre_erase_holder = None
                    pending_mode = None

                elif pending_mode == "note_add":
                    is_minor_removal = (
                        peak_diff.removed_detail_ratio > max(peak_diff.added_detail_ratio * 1.5, 0.00015)
                    )
                    if not is_minor_removal:
                        new_holder = _FrameHolder(feat=curr_feat, bgr=bgr.copy(), start_time=pending_since)
                        emit_candidate(
                            new_holder,
                            detection_type="milestone" if force_flush else "note_add",
                            group_id=slide_group_id,
                            ver_idx=version_index,
                            start_t=pending_since,
                            end_t=ts,
                            ssim_prev=peak_diff.ssim,
                            phash_dist=peak_diff.phash_dist,
                            changed_blocks=peak_diff.changed_blocks,
                            added_ratio=peak_diff.added_detail_ratio,
                            removed_ratio=peak_diff.removed_detail_ratio,
                            reason=f"handwritten/local addition (blocks={peak_diff.changed_blocks})",
                        )
                        episode_peak = new_holder
                        streak_peak = new_holder
                    pending_mode = None

            prev_feat = curr_feat
            prev_bgr = bgr
            if progress_callback and metadata.duration > 0:
                progress_callback(ts, metadata.duration)
            frame_idx += 1

        # End-of-video flush: capture any unsettled final notes or changes
        if prev_feat is not None and prev_bgr is not None and last_emitted_feat is not None:
            final_holder = streak_peak or _FrameHolder(feat=prev_feat, bgr=prev_bgr.copy(), start_time=prev_feat.timestamp)
            end_diff = compare_frames(
                last_emitted_feat,
                final_holder.feat,
                base_valid_mask if base_valid_mask is not None else np.ones_like(prev_feat.gray, dtype=bool),
                det_cfg,
            )
            if end_diff.has_significant_local_change or end_diff.ssim < det_cfg.slide_change_ssim:
                is_slide = end_diff.ssim < det_cfg.slide_change_ssim
                if is_slide:
                    slide_group_id += 1
                    version_index = 1
                emit_candidate(
                    final_holder,
                    detection_type="slide_change" if is_slide else "note_add",
                    group_id=slide_group_id,
                    ver_idx=version_index,
                    start_t=pending_since if pending_mode else final_holder.start_time,
                    end_t=max(metadata.duration, last_ts),
                    ssim_prev=end_diff.ssim,
                    phash_dist=end_diff.phash_dist,
                    changed_blocks=end_diff.changed_blocks,
                    added_ratio=end_diff.added_detail_ratio,
                    removed_ratio=end_diff.removed_detail_ratio,
                    reason="end-of-video flush",
                )
            if last_emitted is not None:
                last_emitted.end_time = max(last_emitted.end_time, metadata.duration, last_ts)

        for fut in write_futures:
            fut.result()
    finally:
        write_pool.shutdown(wait=True)
        cap.release()

    return candidates, frames_sampled
