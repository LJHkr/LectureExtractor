"""Audio extraction (FFmpeg) and local speech transcription (MLX Whisper)."""

from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import AudioConfig
from .models import TranscriptResult, TranscriptSegment


def ensure_ffmpeg_available() -> tuple[str, str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError(
            "ffmpeg and ffprobe are required on PATH. Install on macOS via: brew install ffmpeg"
        )
    return ffmpeg_bin, ffprobe_bin


def probe_video_streams(video_path: Path) -> dict[str, Any]:
    _, ffprobe_bin = ensure_ffmpeg_available()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def has_audio_stream(video_path: Path) -> bool:
    info = probe_video_streams(video_path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def extract_audio_wav(
    video_path: Path,
    wav_path: Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bool:
    """Extract mono 16kHz PCM WAV via FFmpeg. Returns False if video has no audio stream."""
    ffmpeg_bin, _ = ensure_ffmpeg_available()
    if not has_audio_stream(video_path):
        return False

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = wav_path.with_suffix(".tmp.wav")
    if tmp_wav.exists():
        tmp_wav.unlink()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(tmp_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if tmp_wav.exists():
            tmp_wav.unlink()
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr.strip()}")
    tmp_wav.replace(wav_path)
    return True


def _normalize_rep_text(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def collapse_hallucination_loops(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Collapse tight Whisper repetition/silence-hallucination loops while preserving real speech."""
    if len(segments) < 3:
        return segments

    kept: list[TranscriptSegment] = []
    n = len(segments)
    i = 0
    while i < n:
        norm = _normalize_rep_text(segments[i].text)
        if not norm:
            kept.append(segments[i])
            i += 1
            continue

        j = i + 1
        while j < n and _normalize_rep_text(segments[j].text) == norm:
            j += 1

        run = segments[i:j]
        if len(run) >= 3:
            durations = [max(0.0, s.end - s.start) for s in run]
            gaps = [max(0.0, run[k].start - run[k - 1].end) for k in range(1, len(run))]
            is_trailing = j == n
            has_micro = any(d < 0.35 for d in durations)
            tight_chain = max(gaps) < 1.0 if gaps else True

            if is_trailing or has_micro or tight_chain:
                avg_dur = sum(durations) / len(durations)
                if is_trailing and avg_dur < 0.35:
                    # Drop pure trailing silence micro-burst completely (e.g. "so" x5 in 0.5s)
                    i = j
                    continue
                kept.append(run[0])
                i = j
                continue

        kept.extend(run)
        i = j

    for idx, seg in enumerate(kept):
        seg.id = idx
    return kept


def transcribe_audio_mlx(
    wav_path: Path,
    audio_cfg: AudioConfig,
    duration_hint: float = 0.0,
) -> TranscriptResult:
    """Run local MLX Whisper transcription preserving original language and timestamps."""
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import mlx.core as mx
    import mlx_whisper

    kwargs: dict[str, Any] = {
        "path_or_hf_repo": audio_cfg.whisper_model,
        "task": "transcribe",  # Never translate; preserve original language
        "condition_on_previous_text": audio_cfg.condition_on_previous_text,
        "word_timestamps": audio_cfg.word_timestamps,
        "verbose": False,
    }
    if audio_cfg.hallucination_silence_threshold is not None:
        kwargs["hallucination_silence_threshold"] = audio_cfg.hallucination_silence_threshold
    if audio_cfg.language:
        kwargs["language"] = audio_cfg.language

    try:
        raw = mlx_whisper.transcribe(str(wav_path), **kwargs)
    except Exception:
        if kwargs.get("word_timestamps"):
            kwargs["word_timestamps"] = False
            raw = mlx_whisper.transcribe(str(wav_path), **kwargs)
        else:
            raise

    segments: list[TranscriptSegment] = []
    for idx, seg in enumerate(raw.get("segments", [])):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        words_raw = seg.get("words") or []
        words = [
            {
                "word": str(w.get("word", "")),
                "start": float(w.get("start", seg.get("start", 0.0))),
                "end": float(w.get("end", seg.get("end", 0.0))),
            }
            for w in words_raw
        ]
        segments.append(
            TranscriptSegment(
                id=idx,
                start=float(seg.get("start", 0.0)),
                end=float(seg.get("end", 0.0)),
                text=text,
                words=words,
            )
        )

    if audio_cfg.collapse_repetitions and segments:
        before_cnt = len(segments)
        segments = collapse_hallucination_loops(segments)
        if len(segments) != before_cnt:
            full_text = " ".join(s.text for s in segments)
        else:
            full_text = str(raw.get("text") or "").strip()
            if not full_text and segments:
                full_text = " ".join(s.text for s in segments)
    else:
        full_text = str(raw.get("text") or "").strip()
        if not full_text and segments:
            full_text = " ".join(s.text for s in segments)

    language = str(raw.get("language") or audio_cfg.language or "unknown")

    end_dur = segments[-1].end if segments else duration_hint
    result = TranscriptResult(
        language=language,
        duration=max(duration_hint, end_dur),
        segments=segments,
        full_text=full_text,
    )

    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return result
