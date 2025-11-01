import os
import subprocess
from pathlib import Path

def extract_frames_ffmpeg(clips_dir="data/raw", out_dir="data/frames", fps=2, debug=False):
    """
    Extract frames from all video files inside clips_dir using ffmpeg.

    Args:
        clips_dir (str): Path to folder containing .mp4 / .mov / .avi files
        out_dir (str): Output folder where extracted frames are saved
        fps (int): Frames per second to extract
        debug (bool): Print debug logs if True
    """
    clips_dir = Path(clips_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check for videos
    video_files = list(clips_dir.glob("*.mp4")) + list(clips_dir.glob("*.mov")) + list(clips_dir.glob("*.avi"))

    if len(video_files) == 0:
        print(f"⚠️  No video files found in {clips_dir}")
        return

    print(f"🎬 Found {len(video_files)} videos in {clips_dir}")

    for video_path in video_files:
        clip_name = video_path.stem
        clip_out = out_dir / clip_name
        clip_out.mkdir(parents=True, exist_ok=True)

        if debug:
            print(f"➡️  Extracting frames from: {video_path}")
            print(f"   → Saving to: {clip_out}")
            print(f"   → FPS: {fps}")

        # ffmpeg command
        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-vf", f"fps={fps}",
            str(clip_out / "frame_%05d.jpg"),
            "-hide_banner",
            "-loglevel", "error"
        ]

        try:
            subprocess.run(cmd, check=True)
            print(f"✅ Done: {clip_name}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed for {video_path}: {e}")

    print(f"\n✨ Frame extraction complete! Frames saved under {out_dir}")
