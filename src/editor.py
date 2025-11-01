import os
from moviepy.editor import VideoFileClip, concatenate_videoclips

def assemble_highlight(ranked_list_path="data/ranked_clips.txt", clips_dir="data/raw", out_path="outputs/final_highlight.mp4", max_duration=60):
    """
    Concatenate top-ranked clips into one final highlight reel.
    """
    if not os.path.exists(ranked_list_path):
        raise FileNotFoundError("Ranked clips file not found. Run rank_highlights.py first.")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Load top-ranked clips
    clips = []
    total_duration = 0

    with open(ranked_list_path, "r") as f:
        ranked = [line.strip().split(",")[0] for line in f.readlines()]

    for clip_name in ranked:
        clip_path = os.path.join(clips_dir, f"{clip_name}.mp4")
        if not os.path.exists(clip_path):
            print(f"⚠️ Skipping missing clip: {clip_path}")
            continue

        clip = VideoFileClip(clip_path)
        if total_duration + clip.duration > max_duration:
            clip = clip.subclip(0, max(0, max_duration - total_duration))

        clips.append(clip)
        total_duration += clip.duration

        if total_duration >= max_duration:
            break

    if not clips:
        print("❌ No valid clips found to merge.")
        return

    final_video = concatenate_videoclips(clips, method="compose")
    final_video.write_videofile(out_path, codec="libx264", audio_codec="aac", fps=24)

    print(f"✅ Final highlight reel saved at: {out_path}")
    print(f"⏱️ Total duration: {total_duration:.2f} sec")

