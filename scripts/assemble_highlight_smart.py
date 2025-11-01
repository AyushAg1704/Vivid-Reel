import os
from moviepy.editor import VideoFileClip, concatenate_videoclips

def read_scores(score_path="data/clip_scores.txt", top_k=5):
    scores = []
    with open(score_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                name, score = parts
                scores.append((name, float(score)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [name for name, _ in scores[:top_k]]

def assemble_highlight_from_scores(frames_root="data/frames", outputs_dir="outputs", top_k=5):
    os.makedirs(outputs_dir, exist_ok=True)
    top_clips = read_scores("data/clip_scores.txt", top_k)
    print(f"🎯 Top {top_k} clips selected: {top_clips}")

    video_clips = []
    for clip_name in top_clips:
        clip_path = os.path.join(frames_root, clip_name)
        video_path = os.path.join("data/videos", f"{clip_name}.mp4")
        if not os.path.exists(video_path):
            print(f"⚠️ Missing video for clip {clip_name}, skipping...")
            continue
        try:
            clip = VideoFileClip(video_path).subclip(0, min(5, VideoFileClip(video_path).duration))
            video_clips.append(clip)
        except Exception as e:
            print(f"Error loading {video_path}: {e}")

    if not video_clips:
        print("❌ No valid clips to assemble.")
        return

    final = concatenate_videoclips(video_clips, method="compose")
    out_path = os.path.join(outputs_dir, "final_highlight_smart.mp4")
    final.write_videofile(out_path, codec="libx264", audio_codec="aac")
    print(f"✅ Smart highlight reel ready at: {out_path}")

if __name__ == "__main__":
    assemble_highlight_from_scores()

