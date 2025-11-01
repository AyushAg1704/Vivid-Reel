# Path: src/pipeline.py
import os
import shutil
import subprocess
import uuid
from pathlib import Path
import cv2
import numpy as np
from deepface import DeepFace
from moviepy.editor import VideoFileClip, concatenate_videoclips

# --- 1. LOGIC FROM frame_utils.py ---
def _extract_frames(video_path: Path, frames_dir: Path, fps=2):
    print(f"[{video_path.stem}] Extracting frames...")
    frames_dir.mkdir(parents=True, exist_ok=True)
    
    # We create a subfolder for this video's frames
    clip_out_dir = frames_dir / video_path.stem
    clip_out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        str(clip_out_dir / "frame_%05d.jpg"),
        "-hide_banner", "-loglevel", "error"
    ]
    try:
        subprocess.run(cmd, check=True)
        print(f"[{video_path.stem}] Frame extraction complete.")
        return clip_out_dir
    except subprocess.CalledProcessError as e:
        print(f"[{video_path.stem}] ERROR: Frame extraction failed: {e}")
        return None

# --- 2. LOGIC FROM clip_scorer.py ---
def _score_frame_technical(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(frame)
    colorfulness = np.mean(np.std(frame, axis=(0, 1)))
    motion_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    # Note: Skipping face detection here as DeepFace will handle it.
    score = (brightness / 50) + (colorfulness / 20) + (motion_score / 200)
    return score

def _score_clips_technical(clip_frames_dir: Path, score_file: Path):
    print(f"[{clip_frames_dir.stem}] Running technical scoring...")
    frame_scores = []
    for frame_name in sorted(os.listdir(clip_frames_dir)):
        frame_path = os.path.join(clip_frames_dir, frame_name)
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        frame_scores.append(_score_frame_technical(frame))
    
    clip_score = np.mean(frame_scores) if frame_scores else 0
    
    # Save score to file
    with score_file.open("w") as f:
        f.write(f"{clip_frames_dir.stem} {clip_score:.2f}\n")
    print(f"[{clip_frames_dir.stem}] Technical score: {clip_score:.2f}")

# --- 3. LOGIC FROM emotion_scorer.py ---
def _analyze_emotions(clip_frames_dir: Path, score_file: Path):
    print(f"[{clip_frames_dir.stem}] Running emotion analysis...")
    frames = [os.path.join(clip_frames_dir, f) for f in os.listdir(clip_frames_dir) if f.endswith(".jpg")]
    if not frames:
        return

    happiness_scores = []
    # Sample every 3rd frame for speed
    for frame_path in sorted(frames)[::3]:
        try:
            result = DeepFace.analyze(frame_path, actions=['emotion'], enforce_detection=False)
            happiness = result[0]['emotion'].get('happy', 0)
            happiness_scores.append(happiness)
        except Exception:
            pass # Ignore frames where face detection fails

    clip_score = np.mean(happiness_scores) if happiness_scores else 0
    
    with score_file.open("w") as f:
        f.write(f"{clip_frames_dir.stem} {clip_score:.2f}\n")
    print(f"[{clip_frames_dir.stem}] Emotion score: {clip_score:.2f}")

# --- 4. LOGIC FROM merge_scores.py ---
def _load_scores(path: Path):
    scores = {}
    if not path.exists():
        return scores
    with path.open("r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                name, score = parts
                scores[name] = float(score)
    return scores

def _merge_scores(tech_score_file: Path, emo_score_file: Path, final_score_file: Path):
    print("Merging scores...")
    tech_scores = _load_scores(tech_score_file)
    emo_scores = _load_scores(emo_score_file)
    
    final_scores = {}
    all_clips = set(tech_scores.keys()) | set(emo_scores.keys())
    
    for clip in all_clips:
        tech = tech_scores.get(clip, 0)
        emo = emo_scores.get(clip, 0)
        final = 0.6 * tech + 0.4 * emo  # 60% tech, 40% emotion
        final_scores[clip] = final

    with final_score_file.open("w") as f:
        for clip, score in sorted(final_scores.items(), key=lambda x: -x[1]):
            f.write(f"{clip} {score:.4f}\n")
    print(f"Final scores merged into {final_score_file}")
    return final_score_file

# --- 5. LOGIC FROM assemble_highlight_smart.py ---
def _assemble_highlight(final_scores_file: Path, original_video_path: Path, output_file: Path, top_k=1):
    print("Assembling final highlight...")
    # NOTE: This pipeline is built to process ONE video at a time.
    # So we just take the top_k=1 score (which is the video itself).
    
    scores = _load_scores(final_scores_file)
    if not scores:
        print("No scores found, assembly failed.")
        return

    # Just take the top clip (the only one we processed)
    top_clip_name = list(scores.keys())[0]
    print(f"Top clip selected: {top_clip_name}")

    # Use moviepy to create a "highlight" (e.g., first 10 seconds)
    with VideoFileClip(str(original_video_path)) as clip:
        duration = clip.duration
        highlight_clip = clip.subclip(0, min(duration, 10)) # Take first 10s
        highlight_clip.write_videofile(str(output_file), codec="libx264", audio_codec="aac")
        
    print(f"Final highlight reel saved at: {output_file}")


# --- 6. MAIN PIPELINE FUNCTION ---
def run_full_pipeline(video_path: Path, job_id: str):
    """
    Runs the entire VividReel pipeline for a single uploaded video.
    """
    print(f"Starting pipeline for Job ID: {job_id}")
    
    # Define temporary directories for this job
    base_temp_dir = Path(f"temp/{job_id}")
    frames_dir = base_temp_dir / "frames"
    scores_dir = base_temp_dir / "scores"
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Output file paths
    tech_score_file = scores_dir / "clip_scores.txt"
    emo_score_file = scores_dir / "emotion_scores.txt"
    final_score_file = scores_dir / "final_scores.txt"
    final_video_file = output_dir / f"{job_id}_highlight.mp4"
    
    # Create dirs
    base_temp_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Extract Frames
        clip_frames_dir = _extract_frames(video_path, frames_dir)
        if not clip_frames_dir:
            raise Exception("Frame extraction failed")
        
        # Step 2: Run Technical Scoring
        _score_clips_technical(clip_frames_dir, tech_score_file)
        
        # Step 3: Run Emotion Scoring
        _analyze_emotions(clip_frames_dir, emo_score_file)
        
        # Step 4: Merge Scores
        _merge_scores(tech_score_file, emo_score_file, final_score_file)
        
        # Step 5: Assemble Highlight
        _assemble_highlight(final_score_file, video_path, final_video_file)
        
        print(f"Pipeline complete for Job ID: {job_id}")

    except Exception as e:
        print(f"PIPELINE FAILED for Job ID: {job_id}. Error: {e}")
    
    finally:
        # Step 6: Clean up temp files
        if base_temp_dir.exists():
            shutil.rmtree(base_temp_dir)
        if video_path.exists():
            video_path.unlink() # Delete the temp uploaded video
        print(f"Cleaned up temp files for {job_id}")