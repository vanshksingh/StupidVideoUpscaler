#!/usr/bin/env python3
"""
Video upscaler: increase resolution and/or FPS using FFmpeg.
Supports AI upscaling via Real-ESRGAN (optional) or high-quality FFmpeg filters.

Requirements:
    pip install tqdm
    ffmpeg must be installed and on PATH (brew install ffmpeg / apt install ffmpeg)

Optional AI upscaling:
    pip install spandrel opencv-python torch
"""

# ─────────────────────────────────────────────
#  CONFIGURE HERE — then just press Run in PyCharm
# ─────────────────────────────────────────────

INPUT_FILE   = r"/Users/vks/Downloads/Background_Looping_Video_Generation.mp4"  # <-- path to your input video

OUTPUT_FILE  = ""           # Leave empty to auto-name (input_upscaled.mp4)

RESOLUTION   = "1920x1080"  # Target resolution: "3840x2160", "2560x1440", "1920x1080", ""
                             # Leave empty "" to use 2x the source resolution

TARGET_FPS   = 60           # Target FPS. Set to 0 to keep source FPS.
                             # FPS is only boosted, never lowered.

USE_AI       = False         # True = Real-ESRGAN AI upscaling (much sharper, but slow)
                             # False = FFmpeg Lanczos filter (fast)

AI_SCALE     = 2             # AI upscale factor: 2 or 4  (only used when USE_AI = True)
AI_TILE      = 0             # Tile size to limit VRAM usage. 0 = auto. Try 400 if you get OOM.

SHARPEN      = "low"      # Sharpening after upscale: "off", "low", "medium", "high"
                             # Applied via FFmpeg unsharp mask — stacks with AI or Lanczos upscaling

CRF          = 0            # H.264 quality: 0 = lossless, 18 = great, 28 = decent, 51 = worst
PRESET       = "slow"        # Encoding speed: ultrafast / fast / medium / slow / veryslow

# ─────────────────────────────────────────────

import subprocess, sys, os, shutil, tempfile
from pathlib import Path


def check_ffmpeg():
    if not shutil.which("ffmpeg"):
        sys.exit("Error: ffmpeg not found. Install it with: brew install ffmpeg")
    if not shutil.which("ffprobe"):
        sys.exit("Error: ffprobe not found. Install it with: brew install ffmpeg")


def probe_video(path: str) -> dict:
    """Return basic video metadata using ffprobe."""
    import json
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    for stream in data["streams"]:
        if stream.get("codec_type") == "video":
            w = int(stream["width"])
            h = int(stream["height"])
            # fps may be a fraction string like "30000/1001"
            fps_raw = stream.get("r_frame_rate", "0/1")
            num, den = fps_raw.split("/")
            fps = round(int(num) / int(den), 3)
            return {"width": w, "height": h, "fps": fps}
    sys.exit("Error: no video stream found in file.")


SHARPEN_PRESETS = {
    # unsharp=luma_msize_x:luma_msize_y:luma_amount:chroma_msize_x:chroma_msize_y:chroma_amount
    # luma_amount > 0 sharpens, < 0 blurs; kernel size must be odd 3–23
    "off":    None,
    "low":    "unsharp=3:3:0.8:3:3:0.4",
    "medium": "unsharp=5:5:1.5:5:5:0.6",
    "high":   "unsharp=7:7:2.5:7:7:0.8",
}


def build_filter_chain(
    src_w: int, src_h: int, src_fps: float,
    target_w: int, target_h: int, target_fps: float,
    use_ai: bool, sharpen: str = "off"
) -> tuple[list[str], bool]:
    """
    Build ffmpeg -vf filter chain.
    Returns (filter_list, needs_fps_interp).
    """
    filters = []
    needs_fps = target_fps > src_fps

    if not use_ai:
        # High-quality Lanczos scaling
        if (target_w, target_h) != (src_w, src_h):
            filters.append(f"scale={target_w}:{target_h}:flags=lanczos")

    # Sharpening (applied after scaling / AI so it acts on the full-res frame)
    sharpen_filter = SHARPEN_PRESETS.get(sharpen.lower())
    if sharpen_filter:
        filters.append(sharpen_filter)

    # Motion-compensated FPS interpolation (slow but high quality)
    if needs_fps:
        filters.append(
            f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )

    return filters, needs_fps


def _download_model(url: str, dest: Path):
    """Download a file with a progress bar if it doesn't already exist."""
    if dest.exists():
        return
    import requests
    from tqdm import tqdm

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model to {dest} ...")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, miniters=1) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def upscale_with_realesrgan(
    input_path: str, output_path: str, scale: int, tile: int = 0
):
    """Use Real-ESRGAN via spandrel for AI-based upscaling (frame by frame)."""
    try:
        import cv2
        import numpy as np
        import torch
        import spandrel
        from tqdm import tqdm
    except ImportError:
        sys.exit(
            "AI dependencies not installed.\n"
            "Run: pip install spandrel opencv-python torch tqdm"
        )

    MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    model_path = Path.home() / ".cache" / "realesrgan" / "RealESRGAN_x4plus.pth"
    _download_model(MODEL_URL, model_path)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    model_desc = spandrel.ModelLoader(device=device).load_from_file(str(model_path))
    model_desc.model.eval()

    def enhance_frame(bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model_desc.model(tensor)
        out_np = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
        return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

    cap = cv2.VideoCapture(input_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w, out_h = src_w * scale, src_h * scale

    # Write frames as PNGs then stitch with FFmpeg — avoids cv2.VideoWriter codec issues on macOS
    frames_dir = Path(output_path).parent / "_ai_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    print(f"AI upscaling {total} frames ({src_w}x{src_h} → {out_w}x{out_h})...")
    idx = 0
    for _ in tqdm(range(total)):
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(str(frames_dir / f"frame_{idx:06d}.png"), enhance_frame(frame))
        idx += 1

    cap.release()

    # Stitch PNGs into a lossless video using FFmpeg
    tmp_video = output_path.replace(".mp4", "_ai_tmp.mp4")
    stitch_cmd = [
        "ffmpeg", "-y",
        "-framerate", str(src_fps),
        "-i", str(frames_dir / "frame_%06d.png"),
        "-c:v", "libx264",
        "-crf", "0",          # lossless — final encode will re-compress
        "-preset", "ultrafast",
        "-pix_fmt", "yuv444p",
        tmp_video,
    ]
    print("Stitching frames into video...")
    subprocess.run(stitch_cmd, check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    return tmp_video


def merge_audio(original: str, video_only: str, output: str):
    """Copy audio from the original file into the new video."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_only,
        "-i", original,
        "-map", "0:v:0",
        "-map", "1:a:0?",   # optional audio
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        output
    ]
    subprocess.run(cmd, check=True)


def ffmpeg_upscale(
    input_path: str, output_path: str,
    target_w: int, target_h: int, target_fps: float,
    crf: int, preset: str, use_ai: bool, ai_scale: int, tile: int,
    sharpen: str = "off"
):
    meta = probe_video(input_path)
    print(f"Source:  {meta['width']}x{meta['height']} @ {meta['fps']} fps")
    print(f"Target:  {target_w}x{target_h} @ {target_fps} fps")
    print(f"Sharpen: {sharpen}")

    tmp_dir = None

    try:
        if use_ai:
            tmp_dir = tempfile.mkdtemp()
            ai_video = upscale_with_realesrgan(
                input_path,
                os.path.join(tmp_dir, "ai.mp4"),
                scale=ai_scale,
                tile=tile,
            )
            # Recalculate actual output size after AI
            ai_meta = probe_video(ai_video)
            filters, _ = build_filter_chain(
                ai_meta["width"], ai_meta["height"], ai_meta["fps"],
                target_w, target_h, target_fps,
                use_ai=False,   # AI already done; remaining filters are sharpen + FPS
                sharpen=sharpen,
            )
            base_input = ai_video
        else:
            filters, _ = build_filter_chain(
                meta["width"], meta["height"], meta["fps"],
                target_w, target_h, target_fps,
                use_ai=False,
                sharpen=sharpen,
            )
            base_input = input_path

        cmd = [
            "ffmpeg", "-y", "-i", base_input,
            "-map", "0:v:0",
        ]

        if filters:
            cmd += ["-vf", ",".join(filters)]

        cmd += [
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", preset,
            "-pix_fmt", "yuv420p",
            # Mux audio from original separately
            "-an",
            output_path.replace(".mp4", "_noaudio.mp4"),
        ]

        print("\nRunning FFmpeg... (this may take a while)")
        subprocess.run(cmd, check=True)

        noaudio = output_path.replace(".mp4", "_noaudio.mp4")
        merge_audio(input_path, noaudio, output_path)
        os.remove(noaudio)

        print(f"\nDone! Saved to: {output_path}")

    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_resolution(res: str) -> tuple[int, int]:
    """Parse '1920x1080' or '1920:1080'."""
    for sep in ("x", "X", ":"):
        if sep in res:
            w, h = res.split(sep)
            return int(w), int(h)
    sys.exit(f"Invalid resolution format: '{res}'. Use WxH, e.g. 1920x1080")


if __name__ == "__main__":
    check_ffmpeg()

    input_path = INPUT_FILE.strip()
    if not input_path:
        sys.exit("Set INPUT_FILE at the top of the script before running.")
    if not os.path.isfile(input_path):
        sys.exit(f"Input file not found: {input_path}")

    stem = Path(input_path).stem
    output_path = OUTPUT_FILE.strip() or f"{stem}_upscaled.mp4"

    meta = probe_video(input_path)

    # Determine target resolution
    if RESOLUTION.strip():
        target_w, target_h = parse_resolution(RESOLUTION)
    elif USE_AI:
        target_w = meta["width"] * AI_SCALE
        target_h = meta["height"] * AI_SCALE
    else:
        target_w = meta["width"] * 2
        target_h = meta["height"] * 2
        print(f"No resolution specified — defaulting to 2x: {target_w}x{target_h}")

    # Determine target FPS
    target_fps = float(TARGET_FPS) if TARGET_FPS else meta["fps"]
    if target_fps <= meta["fps"] and TARGET_FPS:
        print(f"Warning: target FPS ({target_fps}) is not higher than source ({meta['fps']}). FPS interpolation skipped.")
        target_fps = meta["fps"]

    sharpen = SHARPEN.strip().lower()
    if sharpen not in SHARPEN_PRESETS:
        sys.exit(f"Invalid SHARPEN value '{SHARPEN}'. Choose from: {', '.join(SHARPEN_PRESETS)}")

    ffmpeg_upscale(
        input_path=input_path,
        output_path=output_path,
        target_w=target_w,
        target_h=target_h,
        target_fps=target_fps,
        crf=CRF,
        preset=PRESET,
        use_ai=USE_AI,
        ai_scale=AI_SCALE,
        tile=AI_TILE,
        sharpen=sharpen,
    )
