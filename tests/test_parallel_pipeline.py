"""Tests for hybrid GPU/CPU parallelism, vectorized block diffing, and StageCache locking."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from unittest.mock import patch
import cv2
import numpy as np
from click.testing import CliRunner

from lecture_extractor.cache import StageCache
from lecture_extractor.cli import main
from lecture_extractor.config import DetectionConfig, ExtractorConfig
from lecture_extractor.models import TranscriptResult, TranscriptSegment
from lecture_extractor.pipeline import process_batch, process_video
from lecture_extractor.vision_metrics import compare_frames, extract_frame_features


def _make_mp4(path: Path, n_frames: int = 12, fps: int = 4) -> None:
    w, h = 640, 360
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), 240 if i < 6 else 40, dtype=np.uint8)
        cv2.putText(frame, f"Frame {i // 6}", (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 120, 120), 3)
        writer.write(frame)
    writer.release()


def test_vectorized_compare_frames_matches_non_divisible_grid() -> None:
    # Odd frame dims (533x803) with 12x16 grid ensures reduceat matches exact block slicing
    h, w = 533, 803
    cfg = DetectionConfig()
    mask = np.ones((h, w), dtype=bool)
    mask[:40, :60] = False  # partial masked region

    img_a = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.putText(img_a, "Header Text", (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    cv2.putText(img_a, "Old Formula", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 20, 20), 2)

    img_b = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.putText(img_b, "Header Text", (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    cv2.putText(img_b, "New Result = 42", (420, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 180), 2)

    feat_a = extract_frame_features(img_a, 0, 0.0, mask, 1280, cfg)
    feat_b = extract_frame_features(img_b, 1, 0.5, mask, 1280, cfg)
    diff_vec = compare_frames(feat_a, feat_b, mask, cfg)

    # Compare against explicit scalar block slicing
    y_edges = np.linspace(0, h, cfg.grid_rows + 1, dtype=int)
    x_edges = np.linspace(0, w, cfg.grid_cols + 1, dtype=int)
    abs_diff = cv2.absdiff(feat_a.gray, feat_b.gray)
    raw_changed = (abs_diff >= cfg.pixel_diff_threshold) & mask
    from lecture_extractor.vision_metrics import filter_cursor_and_noise_components

    filtered_changed, _ = filter_cursor_and_noise_components(
        raw_changed, cfg.min_note_area_px, cfg.min_note_bbox_size
    )
    tol_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil_a = cv2.dilate(feat_a.detail_mask.astype(np.uint8), tol_kernel, iterations=1) > 0
    dil_b = cv2.dilate(feat_b.detail_mask.astype(np.uint8), tol_kernel, iterations=1) > 0
    added_ink = feat_b.detail_mask & (~dil_a) & filtered_changed
    removed_ink = feat_a.detail_mask & (~dil_b) & filtered_changed

    expected_changed = 0
    expected_erased = 0
    expected_added = 0
    for r in range(cfg.grid_rows):
        y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
        for c in range(cfg.grid_cols):
            x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
            b_valid = int(np.count_nonzero(mask[y0:y1, x0:x1]))
            if b_valid < 0.2 * ((y1 - y0) * (x1 - x0)):
                continue
            b_chg = int(np.count_nonzero(filtered_changed[y0:y1, x0:x1]))
            ratio = b_chg / max(1, b_valid)
            if ratio >= cfg.block_change_ratio_threshold:
                expected_changed += 1
            da = int(np.count_nonzero(feat_a.detail_mask[y0:y1, x0:x1]))
            db = int(np.count_nonzero(feat_b.detail_mask[y0:y1, x0:x1]))
            rem = int(np.count_nonzero(removed_ink[y0:y1, x0:x1]))
            add = int(np.count_nonzero(added_ink[y0:y1, x0:x1]))
            if da >= 30 and ((rem / max(1, da)) >= cfg.erase_block_loss_ratio or (rem >= 90 and rem > add * 2.5)):
                expected_erased += 1
            if add >= 25 and (add / max(1, b_valid)) >= 0.004:
                expected_added += 1
            elif db - da >= 35 and ratio >= cfg.block_change_ratio_threshold:
                expected_added += 1

    assert diff_vec.changed_blocks == expected_changed
    assert diff_vec.erased_blocks == expected_erased
    assert diff_vec.added_blocks == expected_added


def test_stage_cache_concurrent_thread_updates(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"dummy")
    cache = StageCache(tmp_path / "out", video, resume=True)

    stages = ["audio_extract", "transcribe", "video_analyze", "deduplicate", "ocr", "export"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda s: cache.mark_stage_done(s, 0.5), stages))

    for s in stages:
        assert cache.is_stage_done(s)


def test_batch_hybrid_mode_and_workers_cli(tmp_path: Path) -> None:
    in_dir = tmp_path / "videos"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    for name in ("v1.mp4", "v2.mp4", "v3.mp4"):
        _make_mp4(in_dir / name)

    cfg = ExtractorConfig()
    cfg.runtime.progress = False
    cfg.runtime.max_workers = 2
    cfg.video.sample_fps = 2.0

    reports = process_batch(in_dir, out_dir, cfg)
    assert len(reports) == 3
    assert [Path(r.source_video).name for r in reports] == ["v1.mp4", "v2.mp4", "v3.mp4"]
    assert all(r.status == "success" and r.slides_kept >= 1 for r in reports)

    runner = CliRunner()
    res = runner.invoke(
        main,
        [str(in_dir / "v1.mp4"), "-o", str(tmp_path / "cli_out"), "--workers", "2", "--quiet"],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "cli_out" / "v1" / "report.json").exists()


def test_single_video_overlaps_asr_and_video_cpu(tmp_path: Path) -> None:
    v = tmp_path / "overlap.mp4"
    _make_mp4(v)
    cfg = ExtractorConfig()
    cfg.runtime.progress = False
    cfg.runtime.max_workers = 2

    both_active = threading.Barrier(2, timeout=3.0)

    def fake_transcribe(wav_path: Path, audio_cfg, duration_hint: float) -> TranscriptResult:
        both_active.wait()
        return TranscriptResult(
            language="en",
            duration=duration_hint,
            segments=[TranscriptSegment(id=0, start=0.0, end=1.0, text="hello")],
            full_text="hello",
        )

    from lecture_extractor import pipeline as pl

    orig_analyze = pl.analyze_video_stream

    def wrapped_analyze(*args, **kwargs):
        both_active.wait()
        return orig_analyze(*args, **kwargs)

    with (
        patch.object(pl, "has_audio_stream", return_value=True),
        patch.object(pl, "extract_audio_wav", side_effect=lambda src, dst, **kw: dst.write_bytes(b"RIFF") or True),
        patch.object(pl, "analyze_video_stream", side_effect=wrapped_analyze),
    ):
        rep = process_video(v, tmp_path / "out_overlap", cfg, transcribe_fn=fake_transcribe)

    assert rep.status == "success"
    assert rep.transcript_segments_count == 1
    assert rep.slides_kept >= 1


def test_batch_hybrid_serializes_asr_across_videos(tmp_path: Path) -> None:
    in_dir = tmp_path / "videos_asr"
    out_dir = tmp_path / "out_asr"
    in_dir.mkdir()
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        _make_mp4(in_dir / name)

    cfg = ExtractorConfig()
    cfg.runtime.progress = False
    cfg.runtime.max_workers = 2

    active_lock = threading.Lock()
    active_asr = 0
    max_concurrent_asr = 0

    def fake_transcribe(wav_path: Path, audio_cfg, duration_hint: float) -> TranscriptResult:
        nonlocal active_asr, max_concurrent_asr
        with active_lock:
            active_asr += 1
            max_concurrent_asr = max(max_concurrent_asr, active_asr)
        time.sleep(0.03)
        with active_lock:
            active_asr -= 1
        return TranscriptResult(
            language="en",
            duration=duration_hint,
            segments=[TranscriptSegment(id=0, start=0.0, end=1.0, text="seg")],
            full_text="seg",
        )

    from lecture_extractor import pipeline as pl

    with (
        patch.object(pl, "has_audio_stream", return_value=True),
        patch.object(pl, "extract_audio_wav", side_effect=lambda src, dst, **kw: dst.write_bytes(b"RIFF") or True),
    ):
        reports = process_batch(in_dir, out_dir, cfg, transcribe_fn=fake_transcribe)

    assert len(reports) == 3
    assert all(r.status == "success" and r.transcript_segments_count == 1 for r in reports)
    assert max_concurrent_asr == 1
