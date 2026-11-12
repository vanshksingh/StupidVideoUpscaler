# StupidVideoUpscaler

Lightweight Python wrapper around FFmpeg (with optional Real-ESRGAN AI upscaling) for boosting video resolution and frame rate.

## Features

- High-quality Lanczos scaling or optional Real-ESRGAN (`USE_AI = True`)
- Automatic frame-rate boosting via `minterpolate` (`TARGET_FPS`)
- Configurable unsharp mask presets (`off`, `low`, `medium`, `high`)
- Configurable H.264 `CRF` and encoding `PRESET`

## Requirements

- Python 3.10+
- `ffmpeg` and `ffprobe` on `PATH` (`brew install ffmpeg` / `apt install ffmpeg`)
- `pip install -r requirements.txt`

## Usage

Edit the configuration block at the top of `upscale_video.py` (`INPUT_FILE`, `RESOLUTION`, `TARGET_FPS`, `SHARPEN`, `CRF`) and run:

```bash
python upscale_video.py
```

## Running Tests

```bash
python -m unittest discover -s tests
```
