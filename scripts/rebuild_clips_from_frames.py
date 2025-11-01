import os
import subprocess

def rebuild_clips(frames_root="data/frames", output_dir="data/videos", fps=2):
    os.makedirs(output_dir, exist_ok=True)
    clip_dirs = [d for d in os.listdir(frames_root) if os.path.isdir(os.path.join(frames_root, d))]
    print(f"🎬 Found {len(clip_dirs)} frame folders")

    for clip_name in clip_dirs:
        clip_path = os.path.join(frames_root, clip_name)
        out_path = os.path.join(output_dir, f"{clip_name}.mp4")

        # Command to assemble frames into a video
        cmd = [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-pattern_type", "glob", "-i", f"{clip_path}/*.jpg",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path
        ]

        print(f"🧩 Building video for {clip_name}...")
        subprocess.run(cmd, check=False)
    print("✅ All clips rebuilt under data/videos")

if __name__ == "__main__":
    rebuild_clips()

