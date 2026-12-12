# LectureExtractor

Local Apple Silicon tool for converting recorded MP4 lecture videos into multimodal-LLM-ready image and text materials (HD slides, handwritten notes, blackboard states, math formulas, and timestamped speech).

## Features

- **100% Local on Apple Silicon**: Uses FFmpeg + `mlx-whisper` (`mlx-community/whisper-large-v3-turbo`) for local speech transcription, preserving original language and timestamps without translation or summarization.
- **16GB Unified Memory Friendly**: Streams video frames sequentially via OpenCV (`cv2.VideoCapture.grab/retrieve`), downscaling only analysis buffers while writing full-resolution lossless PNG keyframes directly to disk.
- **Smart Change & Erasure Detection**:
  - Detects PPT page flips (`slide_change`), blackboard/whiteboard transitions, handwritten note additions (`note_add`), overwrites (`note_modify`), and pre-erasure states (`before_erase` / `post_erase`).
  - Works on both light PPT/whiteboard slides and dark chalkboards using local contrast detail maps.
  - On the same slide without erasure, prioritizes retaining the most complete notes (`same_slide_keep_mode: most_complete`); retains multiple versions whenever erasure or major content replacement occurs.
- **Hybrid Deduplication (SSIM + pHash + Local Diff)**: Never drops frames with localized new formulas or handwritten notes just because global SSIM/pHash are high.
- **Noise & Clutter Suppression**: Connected-component cursor filtering, optional `crop_region` / `exclude_regions`, and conservative corner PiP webcam suppression.
- **Optional OCR**: Supports macOS Vision (`swift` / `VNRecognizeTextRequest`) or Tesseract when enabled (`--ocr`), strictly supplementary to original-resolution images.
- **Resume, Cache & Retries**: Stage-level checkpoints in `.cache/` allow resuming interrupted runs and retrying transient failures.

## Requirements

- macOS on Apple Silicon (tested on Apple M5, 16GB unified memory)
- Python 3.11+
- FFmpeg (`brew install ffmpeg`)

## Installation

```bash
brew install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Process a single MP4 video:

```bash
lecture-extractor path/to/lecture.mp4 -o output
```

Process a whole directory of MP4 videos (hybrid Metal GPU ASR + multi-worker CPU analysis):

```bash
lecture-extractor sample_video/ -o output --fps 2.0
```

Control parallel CPU worker count (`0` = auto, `1` = sequential):

```bash
lecture-extractor sample_video/ -o output --workers 4
```

Use a custom config file, crop region, or webcam exclusion:

```bash
lecture-extractor lecture.mp4 -o output \
  -c config.example.yaml \
  --crop 0.0,0.0,1.0,0.92 \
  --exclude 0.78,0.0,0.22,0.24
```

Enable optional macOS Vision OCR:

```bash
lecture-extractor lecture.mp4 -o output --ocr --ocr-backend vision
```

Disable resume cache (re-run from scratch):

```bash
lecture-extractor lecture.mp4 -o output --no-resume
```

## Output Layout

Each input video produces `<output>/<video_stem>/`:

- `lecture.pdf`: Chronological HD slides/board frames paired with timestamped speech transcripts.
- `slides.pdf`: Key slides and board frames only, at native resolution.
- `slides/`: Lossless original-resolution PNG keyframes.
- `transcript.md`: Complete timestamped speech transcript in the original language.
- `lecture.json`: Structured JSON linking slide timestamps, image paths, detection types, and transcript segments.
- `report.json`: Processing duration, stage timings, sampled frames, deduplication counts, and retained erasure versions.

## Testing

```bash
pytest
```
