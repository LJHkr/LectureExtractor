"""End-to-end lecture extraction pipeline with hybrid GPU/CPU parallelism, resume, and retries."""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import gc
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
from typing import Callable

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from .aligner import align_transcript_to_slides
from .audio import extract_audio_wav, has_audio_stream, transcribe_audio_mlx
from .cache import StageCache, atomic_write_json, read_json, retry_call
from .config import ExtractorConfig
from .deduplicator import DedupStats, deduplicate_and_select_slides
from .exporters import (
    export_lecture_json,
    export_lecture_pdf,
    export_report_json,
    export_slides_pdf,
    export_transcript_md,
)
from .models import CandidateFrame, PipelineReport, SlideRecord, TranscriptResult, VideoMetadata
from .ocr import OcrEngine
from .video_analyzer import analyze_video_stream, probe_cv2_metadata


VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov"}


@dataclass
class _CpuStageResult:
    frames_sampled: int
    slides: list[SlideRecord]
    dedup_stats: DedupStats
    stage_timings: dict[str, float]
    resumed_from_cache: dict[str, bool]
    ocr_backend: str
    cpu_wall_sec: float = 0.0


def collect_video_files(input_path: Path, recursive: bool = False) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in sorted(input_path.glob(pattern))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith(".")
    ]
    return files


def resolve_video_output_dir(
    video_path: Path,
    input_root: Path,
    output_root: Path,
) -> Path:
    if input_root.is_file():
        return output_root / video_path.stem
    rel_parent = video_path.parent.relative_to(input_root)
    return output_root / rel_parent / video_path.stem


def _resolve_batch_cpu_workers(cfg: ExtractorConfig, num_videos: int) -> int:
    if num_videos <= 1:
        return 1
    if cfg.runtime.max_workers > 0:
        return max(1, min(cfg.runtime.max_workers, num_videos))
    auto = min(4, max(2, (os.cpu_count() or 4) // 2))
    return max(1, min(auto, num_videos))


def _make_retry_callback(
    console: Console | None,
) -> Callable[[str], Callable[[int, Exception], None]]:
    def _factory(stage: str) -> Callable[[int, Exception], None]:
        def _cb(attempt: int, exc: Exception) -> None:
            if console is not None:
                console.print(f"[yellow][retry][/yellow] {stage} attempt {attempt} failed: {exc}")

        return _cb

    return _factory


def _run_audio_extract(
    video_path: Path,
    output_dir: Path,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
    on_retry_factory: Callable[[str], Callable[[int, Exception], None]],
) -> tuple[float, bool]:
    if not metadata.has_audio:
        return 0.0, False
    cache = StageCache(output_dir=output_dir, source_video=video_path, resume=cfg.runtime.resume)
    wav_path = cache.cache_dir / "audio.wav"
    if cache.is_stage_done("audio_extract", [wav_path]):
        return cache.get_timing("audio_extract"), True

    t0 = time.perf_counter()
    retry_call(
        lambda: extract_audio_wav(
            video_path,
            wav_path,
            sample_rate=cfg.audio.sample_rate,
            channels=cfg.audio.channels,
        ),
        max_retries=cfg.runtime.max_retries,
        delay_seconds=cfg.runtime.retry_delay_seconds,
        stage_name="audio_extract",
        on_retry=on_retry_factory("audio_extract"),
    )
    elapsed = time.perf_counter() - t0
    cache.mark_stage_done("audio_extract", elapsed)
    return round(elapsed, 4), False


def _run_transcribe(
    video_path: Path,
    output_dir: Path,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
    transcribe_fn: Callable | None,
    on_retry_factory: Callable[[str], Callable[[int, Exception], None]],
) -> tuple[TranscriptResult, float, bool]:
    cache = StageCache(output_dir=output_dir, source_video=video_path, resume=cfg.runtime.resume)
    wav_path = cache.cache_dir / "audio.wav"
    transcript_cache_path = cache.cache_dir / "transcript.json"

    if not metadata.has_audio:
        transcript = TranscriptResult(language="none", duration=metadata.duration, segments=[], full_text="")
        atomic_write_json(transcript_cache_path, transcript.to_dict())
        return transcript, 0.0, False

    if cache.is_stage_done("transcribe", [transcript_cache_path]):
        transcript = TranscriptResult.from_dict(read_json(transcript_cache_path))
        return transcript, cache.get_timing("transcribe"), True

    t0 = time.perf_counter()
    runner = transcribe_fn or transcribe_audio_mlx
    transcript = retry_call(
        lambda: runner(wav_path, cfg.audio, metadata.duration),
        max_retries=cfg.runtime.max_retries,
        delay_seconds=cfg.runtime.retry_delay_seconds,
        stage_name="transcribe",
        on_retry=on_retry_factory("transcribe"),
    )
    atomic_write_json(transcript_cache_path, transcript.to_dict())
    elapsed = time.perf_counter() - t0
    cache.mark_stage_done("transcribe", elapsed)
    return transcript, round(elapsed, 4), False


def _run_video_analyze(
    video_path: Path,
    cache: StageCache,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
    progress: Progress | None,
    vid_task: int | None,
    on_retry_factory: Callable[[str], Callable[[int, Exception], None]],
) -> tuple[list[CandidateFrame], int]:
    def _cb(ts: float, dur: float) -> None:
        if progress is not None and vid_task is not None and dur > 0:
            pct = min(99.0, (ts / dur) * 100.0)
            progress.update(vid_task, completed=pct)

    candidates, frames_sampled = retry_call(
        lambda: analyze_video_stream(
            video_path,
            cache.candidates_dir,
            cfg,
            metadata,
            progress_callback=_cb if progress is not None else None,
        ),
        max_retries=cfg.runtime.max_retries,
        delay_seconds=cfg.runtime.retry_delay_seconds,
        stage_name="video_analyze",
        on_retry=on_retry_factory("video_analyze"),
    )
    atomic_write_json(
        cache.cache_dir / "candidates.json",
        {
            "frames_sampled": frames_sampled,
            "candidates": [c.to_dict() for c in candidates],
        },
    )
    return candidates, frames_sampled


def _run_cpu_pipeline(
    video_path: Path,
    output_dir: Path,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
    on_retry_factory: Callable[[str], Callable[[int, Exception], None]],
    progress: Progress | None = None,
    vid_task: int | None = None,
    dedup_task: int | None = None,
) -> _CpuStageResult:
    cache = StageCache(output_dir=output_dir, source_video=video_path, resume=cfg.runtime.resume)
    slides_dir = output_dir / "slides"
    candidates_cache_path = cache.cache_dir / "candidates.json"
    dedup_cache_path = cache.cache_dir / "dedup.json"
    ocr_cache_path = cache.cache_dir / "ocr.json"

    t_cpu_start = time.perf_counter()
    resumed_from_cache: dict[str, bool] = {}
    stage_timings: dict[str, float] = {}

    # 3. Stream & analyze video frames
    t0 = time.perf_counter()
    if cache.is_stage_done("video_analyze", [candidates_cache_path]):
        raw_cand = read_json(candidates_cache_path)
        candidates = [CandidateFrame.from_dict(c) for c in raw_cand["candidates"]]
        frames_sampled = int(raw_cand["frames_sampled"])
        if all(Path(c.image_path).exists() for c in candidates):
            resumed_from_cache["video_analyze"] = True
            stage_timings["video_analyze"] = cache.get_timing("video_analyze")
        else:
            resumed_from_cache["video_analyze"] = False
            candidates, frames_sampled = _run_video_analyze(
                video_path, cache, cfg, metadata, progress, vid_task, on_retry_factory
            )
            elapsed = time.perf_counter() - t0
            cache.mark_stage_done("video_analyze", elapsed)
            stage_timings["video_analyze"] = round(elapsed, 4)
    else:
        resumed_from_cache["video_analyze"] = False
        candidates, frames_sampled = _run_video_analyze(
            video_path, cache, cfg, metadata, progress, vid_task, on_retry_factory
        )
        elapsed = time.perf_counter() - t0
        cache.mark_stage_done("video_analyze", elapsed)
        stage_timings["video_analyze"] = round(elapsed, 4)
    if progress is not None and vid_task is not None:
        progress.update(vid_task, completed=100)

    # 4. Deduplicate & materialize slides/
    t0 = time.perf_counter()
    if cache.is_stage_done("deduplicate", [dedup_cache_path]):
        raw_dedup = read_json(dedup_cache_path)
        slides = [
            SlideRecord(
                slide_id=s["slide_id"],
                slide_group_id=s["slide_group_id"],
                version_index=s["version_index"],
                timestamp=s["timestamp"],
                start_time=s["start_time"],
                end_time=s["end_time"],
                detection_type=s["detection_type"],
                image_path=s["image_path"],
                width=s["width"],
                height=s["height"],
                detail_score=s["detail_score"],
                ssim_to_prev=s["ssim_to_prev"],
                phash_dist_to_prev=s["phash_dist_to_prev"],
                notes=s.get("notes", ""),
            )
            for s in raw_dedup["slides"]
        ]
        if all((output_dir / s.image_path).exists() for s in slides):
            resumed_from_cache["deduplicate"] = True
            dedup_stats = DedupStats(**raw_dedup["stats"])
            stage_timings["deduplicate"] = cache.get_timing("deduplicate")
        else:
            resumed_from_cache["deduplicate"] = False
            slides, dedup_stats = retry_call(
                lambda: deduplicate_and_select_slides(candidates, slides_dir, cfg),
                max_retries=cfg.runtime.max_retries,
                delay_seconds=cfg.runtime.retry_delay_seconds,
                stage_name="deduplicate",
                on_retry=on_retry_factory("deduplicate"),
            )
            atomic_write_json(
                dedup_cache_path,
                {"slides": [s.to_dict() for s in slides], "stats": asdict(dedup_stats)},
            )
            elapsed = time.perf_counter() - t0
            cache.mark_stage_done("deduplicate", elapsed)
            stage_timings["deduplicate"] = round(elapsed, 4)
    else:
        resumed_from_cache["deduplicate"] = False
        slides, dedup_stats = retry_call(
            lambda: deduplicate_and_select_slides(candidates, slides_dir, cfg),
            max_retries=cfg.runtime.max_retries,
            delay_seconds=cfg.runtime.retry_delay_seconds,
            stage_name="deduplicate",
            on_retry=on_retry_factory("deduplicate"),
        )
        atomic_write_json(
            dedup_cache_path,
            {"slides": [s.to_dict() for s in slides], "stats": asdict(dedup_stats)},
        )
        elapsed = time.perf_counter() - t0
        cache.mark_stage_done("deduplicate", elapsed)
        stage_timings["deduplicate"] = round(elapsed, 4)
    if progress is not None and dedup_task is not None:
        progress.update(dedup_task, completed=100)

    # 5. Optional OCR
    t0 = time.perf_counter()
    ocr_engine = OcrEngine(cfg.ocr, cache_dir=cache.cache_dir)
    if cfg.ocr.enabled and ocr_engine.active_backend != "none":
        ocr_task = (
            progress.add_task(
                f"[{video_path.name}] Optional OCR ({ocr_engine.active_backend})",
                total=max(1, len(slides)),
            )
            if progress is not None
            else None
        )
        if cache.is_stage_done("ocr", [ocr_cache_path]):
            resumed_from_cache["ocr"] = True
            ocr_map = read_json(ocr_cache_path)
            for s in slides:
                s.ocr_text = str(ocr_map.get(s.image_path, ""))
            stage_timings["ocr"] = cache.get_timing("ocr")
            if progress is not None and ocr_task is not None:
                progress.update(ocr_task, completed=max(1, len(slides)))
        else:
            resumed_from_cache["ocr"] = False
            texts = ocr_engine.recognize_batch(
                [output_dir / s.image_path for s in slides],
                max_workers=4,
            )
            ocr_map: dict[str, str] = {}
            for s, txt in zip(slides, texts):
                s.ocr_text = txt
                ocr_map[s.image_path] = txt
            atomic_write_json(ocr_cache_path, ocr_map)
            elapsed = time.perf_counter() - t0
            cache.mark_stage_done("ocr", elapsed)
            stage_timings["ocr"] = round(elapsed, 4)
            if progress is not None and ocr_task is not None:
                progress.update(ocr_task, completed=max(1, len(slides)))
    else:
        resumed_from_cache["ocr"] = False
        stage_timings["ocr"] = 0.0

    return _CpuStageResult(
        frames_sampled=frames_sampled,
        slides=slides,
        dedup_stats=dedup_stats,
        stage_timings=stage_timings,
        resumed_from_cache=resumed_from_cache,
        ocr_backend=ocr_engine.active_backend,
        cpu_wall_sec=round(time.perf_counter() - t_cpu_start, 4),
    )


def _run_cpu_pipeline_worker(
    video_path: Path,
    output_dir: Path,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
) -> _CpuStageResult:
    """Top-level picklable worker entry for ProcessPoolExecutor."""
    return _run_cpu_pipeline(
        video_path=video_path,
        output_dir=output_dir,
        cfg=cfg,
        metadata=metadata,
        on_retry_factory=_make_retry_callback(None),
        progress=None,
    )


def _finalize_and_export(
    video_path: Path,
    output_dir: Path,
    cfg: ExtractorConfig,
    metadata: VideoMetadata,
    transcript: TranscriptResult,
    audio_timing: float,
    audio_resumed: bool,
    asr_timing: float,
    asr_resumed: bool,
    cpu_res: _CpuStageResult,
    t_total_start: float,
    active_before_export: float | None = None,
) -> PipelineReport:
    cache = StageCache(output_dir=output_dir, source_video=video_path, resume=cfg.runtime.resume)

    t0 = time.perf_counter()
    align_transcript_to_slides(cpu_res.slides, transcript)

    export_transcript_md(output_dir / "transcript.md", metadata, transcript)
    export_slides_pdf(output_dir / "slides.pdf", cpu_res.slides, output_dir)
    export_lecture_pdf(output_dir / "lecture.pdf", metadata, transcript, cpu_res.slides, output_dir, cfg.output)
    export_lecture_json(output_dir / "lecture.json", metadata, transcript, cpu_res.slides)

    elapsed_export = time.perf_counter() - t0

    stage_timings = {
        "audio_extract": audio_timing,
        "transcribe": asr_timing,
        "video_analyze": cpu_res.stage_timings.get("video_analyze", 0.0),
        "deduplicate": cpu_res.stage_timings.get("deduplicate", 0.0),
        "ocr": cpu_res.stage_timings.get("ocr", 0.0),
        "export": round(elapsed_export, 4),
    }
    resumed_from_cache = {
        "audio_extract": audio_resumed,
        "transcribe": asr_resumed,
        "video_analyze": cpu_res.resumed_from_cache.get("video_analyze", False),
        "deduplicate": cpu_res.resumed_from_cache.get("deduplicate", False),
        "ocr": cpu_res.resumed_from_cache.get("ocr", False),
    }
    total_duration = (
        (active_before_export + elapsed_export)
        if active_before_export is not None
        else (time.perf_counter() - t_total_start)
    )

    report = PipelineReport(
        source_video=str(video_path),
        output_dir=str(output_dir),
        status="success",
        video_metadata=asdict(metadata),
        language=transcript.language,
        stage_timings_sec=stage_timings,
        total_duration_sec=round(total_duration, 4),
        frames_sampled=cpu_res.frames_sampled,
        candidates_detected=cpu_res.dedup_stats.candidates_total,
        slides_kept=cpu_res.dedup_stats.slides_kept,
        duplicates_removed=cpu_res.dedup_stats.duplicates_removed,
        collapsed_incremental=cpu_res.dedup_stats.collapsed_incremental,
        erasure_versions_retained=cpu_res.dedup_stats.erasure_versions_retained,
        transcript_segments_count=len(transcript.segments),
        ocr_enabled=cfg.ocr.enabled,
        ocr_backend=cpu_res.ocr_backend,
        resumed_from_cache=resumed_from_cache,
        errors=[],
    )
    export_report_json(output_dir / "report.json", report)
    cache.mark_stage_done("export", elapsed_export)

    if not cfg.runtime.keep_cache and cache.cache_dir.exists():
        shutil.rmtree(cache.cache_dir, ignore_errors=True)

    gc.collect()
    return report


def _probe_video_metadata(video_path: Path) -> VideoMetadata:
    audio_present = has_audio_stream(video_path)
    return probe_cv2_metadata(video_path, has_audio=audio_present)


def process_video(
    video_path: Path,
    output_dir: Path,
    cfg: ExtractorConfig,
    console: Console | None = None,
    transcribe_fn: Callable | None = None,
) -> PipelineReport:
    """Process a single lecture video into slides/, PDFs, transcript.md, lecture.json, and report.json."""
    cfg.validate()
    t_total_start = time.perf_counter()
    console = console or Console(quiet=not cfg.runtime.progress)
    on_retry_factory = _make_retry_callback(console)

    # Ensure cache dir initialized (reset once upfront if resume=False) before concurrent stage access
    StageCache(
        output_dir=output_dir,
        source_video=video_path,
        resume=cfg.runtime.resume,
        reset=not cfg.runtime.resume,
    )
    metadata = _probe_video_metadata(video_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        disable=not cfg.runtime.progress,
    ) as progress:
        audio_task = progress.add_task(f"[{video_path.name}] Audio extraction", total=100)
        asr_task = progress.add_task(f"[{video_path.name}] Speech transcription (MLX Whisper)", total=100)
        vid_task = progress.add_task(f"[{video_path.name}] Video frame analysis", total=100)
        dedup_task = progress.add_task(f"[{video_path.name}] Slide deduplication", total=100)

        # 1. Extract audio (fast FFmpeg step)
        audio_timing, audio_resumed = _run_audio_extract(
            video_path, output_dir, cfg, metadata, on_retry_factory
        )
        progress.update(audio_task, completed=100)

        # 2-5. Overlap GPU ASR (main thread) and CPU video analysis/dedup/OCR (worker thread)
        if cfg.runtime.max_workers != 1:
            with ThreadPoolExecutor(max_workers=1) as cpu_exec:
                cpu_future = cpu_exec.submit(
                    _run_cpu_pipeline,
                    video_path,
                    output_dir,
                    cfg,
                    metadata,
                    on_retry_factory,
                    progress,
                    vid_task,
                    dedup_task,
                )
                transcript, asr_timing, asr_resumed = _run_transcribe(
                    video_path, output_dir, cfg, metadata, transcribe_fn, on_retry_factory
                )
                progress.update(asr_task, completed=100)
                cpu_res = cpu_future.result()
        else:
            transcript, asr_timing, asr_resumed = _run_transcribe(
                video_path, output_dir, cfg, metadata, transcribe_fn, on_retry_factory
            )
            progress.update(asr_task, completed=100)
            cpu_res = _run_cpu_pipeline(
                video_path,
                output_dir,
                cfg,
                metadata,
                on_retry_factory,
                progress,
                vid_task,
                dedup_task,
            )

        # 6. Align & export outputs
        export_task = progress.add_task(f"[{video_path.name}] Alignment & document generation", total=100)
        report = _finalize_and_export(
            video_path=video_path,
            output_dir=output_dir,
            cfg=cfg,
            metadata=metadata,
            transcript=transcript,
            audio_timing=audio_timing,
            audio_resumed=audio_resumed,
            asr_timing=asr_timing,
            asr_resumed=asr_resumed,
            cpu_res=cpu_res,
            t_total_start=t_total_start,
        )
        progress.update(export_task, completed=100)

    return report


def _failed_report(video_path: Path, out_dir: Path, cfg: ExtractorConfig, exc: Exception) -> PipelineReport:
    err_report = PipelineReport(
        source_video=str(video_path),
        output_dir=str(out_dir),
        status="failed",
        video_metadata={},
        language="unknown",
        stage_timings_sec={},
        total_duration_sec=0.0,
        frames_sampled=0,
        candidates_detected=0,
        slides_kept=0,
        duplicates_removed=0,
        collapsed_incremental=0,
        erasure_versions_retained=0,
        transcript_segments_count=0,
        ocr_enabled=cfg.ocr.enabled,
        ocr_backend=cfg.ocr.backend,
        resumed_from_cache={},
        errors=[str(exc)],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    export_report_json(out_dir / "report.json", err_report)
    return err_report


def process_batch(
    input_path: Path,
    output_root: Path,
    cfg: ExtractorConfig,
    console: Console | None = None,
    transcribe_fn: Callable | None = None,
) -> list[PipelineReport]:
    """Process a single MP4 or a directory of MP4 lecture videos."""
    cfg.validate()
    console = console or Console(quiet=not cfg.runtime.progress)
    videos = collect_video_files(input_path, recursive=cfg.runtime.recursive)
    if not videos:
        raise FileNotFoundError(f"No video files found in: {input_path}")

    cpu_workers = _resolve_batch_cpu_workers(cfg, len(videos))
    if len(videos) == 1 or cfg.runtime.max_workers == 1 or cpu_workers == 1:
        reports: list[PipelineReport] = []
        for idx, video_path in enumerate(videos, start=1):
            out_dir = resolve_video_output_dir(video_path, input_path, output_root)
            console.print(f"\n[bold cyan][{idx}/{len(videos)}][/bold cyan] Processing: {video_path.name} -> {out_dir}")
            try:
                report = process_video(
                    video_path=video_path,
                    output_dir=out_dir,
                    cfg=cfg,
                    console=console,
                    transcribe_fn=transcribe_fn,
                )
                reports.append(report)
                console.print(
                    f"[green]Done[/green] {video_path.name}: "
                    f"{report.slides_kept} slides kept "
                    f"(dedup={report.duplicates_removed}, collapsed={report.collapsed_incremental}, "
                    f"erasures={report.erasure_versions_retained}), "
                    f"{report.transcript_segments_count} speech segments, "
                    f"{report.total_duration_sec:.1f}s"
                )
            except Exception as exc:
                console.print(f"[red]Failed[/red] {video_path.name}: {exc}")
                reports.append(_failed_report(video_path, out_dir, cfg, exc))
        return reports

    # Hybrid multi-video execution:
    # - Up to `cpu_workers` processes run video_analyze -> deduplicate -> OCR concurrently
    # - Audio extraction runs in a thread pool
    # - MLX Whisper runs strictly 1 video at a time on Metal GPU (main thread)
    on_retry_factory = _make_retry_callback(console)
    out_dirs = [resolve_video_output_dir(v, input_path, output_root) for v in videos]
    start_times = [time.perf_counter() for _ in videos]

    console.print(
        f"\n[bold cyan]Batch hybrid mode[/bold cyan]: {len(videos)} videos "
        f"(CPU workers={cpu_workers}, Metal ASR queue=1)"
    )

    with ThreadPoolExecutor(max_workers=min(4, len(videos))) as probe_pool:
        metadata_list = list(probe_pool.map(_probe_video_metadata, videos))

    # Initialize StageCache dirs upfront so concurrent processes share valid initial state
    for v, d in zip(videos, out_dirs):
        StageCache(
            output_dir=d,
            source_video=v,
            resume=cfg.runtime.resume,
            reset=not cfg.runtime.resume,
        )

    reports_by_idx: dict[int, PipelineReport] = {}
    asr_results: dict[int, tuple[TranscriptResult, float, bool, float, bool]] = {}
    cpu_results: dict[int, _CpuStageResult] = {}
    errors_by_idx: dict[int, Exception] = {}

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        disable=not cfg.runtime.progress,
    ) as progress:
        audio_task = progress.add_task("Audio extraction", total=len(videos))
        asr_task = progress.add_task("Speech transcription (Metal GPU queue)", total=len(videos))
        cpu_task = progress.add_task(f"Video analysis & dedup ({cpu_workers} CPU workers)", total=len(videos))
        export_task = progress.add_task("Alignment & document export", total=len(videos))

        def _try_finalize(idx: int) -> None:
            if idx in reports_by_idx:
                return
            if idx in errors_by_idx:
                reports_by_idx[idx] = _failed_report(videos[idx], out_dirs[idx], cfg, errors_by_idx[idx])
                console.print(f"[red]Failed[/red] {videos[idx].name}: {errors_by_idx[idx]}")
                progress.advance(export_task, 1)
                return
            if idx not in asr_results or idx not in cpu_results:
                return
            transcript, audio_t, audio_res, asr_t, asr_res = asr_results[idx]
            cpu_res = cpu_results[idx]
            try:
                active_audio = 0.0 if audio_res else audio_t
                active_asr = 0.0 if asr_res else asr_t
                active_before_export = active_audio + max(active_asr, cpu_res.cpu_wall_sec)
                rep = _finalize_and_export(
                    video_path=videos[idx],
                    output_dir=out_dirs[idx],
                    cfg=cfg,
                    metadata=metadata_list[idx],
                    transcript=transcript,
                    audio_timing=audio_t,
                    audio_resumed=audio_res,
                    asr_timing=asr_t,
                    asr_resumed=asr_res,
                    cpu_res=cpu_res,
                    t_total_start=start_times[idx],
                    active_before_export=active_before_export,
                )
                reports_by_idx[idx] = rep
                console.print(
                    f"[green]Done[/green] {videos[idx].name}: "
                    f"{rep.slides_kept} slides kept "
                    f"(dedup={rep.duplicates_removed}, collapsed={rep.collapsed_incremental}, "
                    f"erasures={rep.erasure_versions_retained}), "
                    f"{rep.transcript_segments_count} speech segments, "
                    f"{rep.total_duration_sec:.1f}s"
                )
            except Exception as exc:
                reports_by_idx[idx] = _failed_report(videos[idx], out_dirs[idx], cfg, exc)
                console.print(f"[red]Failed[/red] {videos[idx].name}: {exc}")
            progress.advance(export_task, 1)

        with (
            ThreadPoolExecutor(max_workers=min(4, len(videos))) as audio_pool,
            ProcessPoolExecutor(max_workers=cpu_workers, mp_context=mp.get_context("spawn")) as cpu_pool,
        ):
            audio_fut_to_idx: dict[Future[tuple[float, bool]], int] = {
                audio_pool.submit(
                    _run_audio_extract, videos[i], out_dirs[i], cfg, metadata_list[i], on_retry_factory
                ): i
                for i in range(len(videos))
            }
            cpu_fut_to_idx: dict[Future[_CpuStageResult], int] = {
                cpu_pool.submit(
                    _run_cpu_pipeline_worker, videos[i], out_dirs[i], cfg, metadata_list[i]
                ): i
                for i in range(len(videos))
            }
            completed_cpu_futs: set[Future[_CpuStageResult]] = set()

            def _drain_ready_cpu() -> None:
                for cfut, cidx in cpu_fut_to_idx.items():
                    if cfut in completed_cpu_futs or not cfut.done():
                        continue
                    completed_cpu_futs.add(cfut)
                    try:
                        cpu_results[cidx] = cfut.result()
                    except Exception as exc:
                        errors_by_idx.setdefault(cidx, exc)
                    progress.advance(cpu_task, 1)
                    _try_finalize(cidx)

            # Run Metal ASR one video at a time as audio WAVs become ready
            for afut in as_completed(audio_fut_to_idx):
                idx = audio_fut_to_idx[afut]
                _drain_ready_cpu()
                audio_ok = False
                try:
                    audio_t, audio_res = afut.result()
                    audio_ok = True
                    progress.advance(audio_task, 1)
                    transcript, asr_t, asr_res = _run_transcribe(
                        videos[idx], out_dirs[idx], cfg, metadata_list[idx], transcribe_fn, on_retry_factory
                    )
                    asr_results[idx] = (transcript, audio_t, audio_res, asr_t, asr_res)
                except Exception as exc:
                    if not audio_ok:
                        progress.advance(audio_task, 1)
                    errors_by_idx.setdefault(idx, exc)
                progress.advance(asr_task, 1)
                _drain_ready_cpu()
                _try_finalize(idx)

            # Drain remaining CPU futures
            remaining_cpu = [f for f in cpu_fut_to_idx if f not in completed_cpu_futs]
            for cfut in as_completed(remaining_cpu):
                completed_cpu_futs.add(cfut)
                cidx = cpu_fut_to_idx[cfut]
                try:
                    cpu_results[cidx] = cfut.result()
                except Exception as exc:
                    errors_by_idx.setdefault(cidx, exc)
                progress.advance(cpu_task, 1)
                _try_finalize(cidx)

    return [reports_by_idx[i] for i in range(len(videos))]
