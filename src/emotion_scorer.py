import os
from deepface import DeepFace
from tqdm import tqdm
import numpy as np

def analyze_emotions(frames_dir="data/frames", output_file="data/emotion_scores.txt"):
    clip_scores = {}
    clip_dirs = [d for d in os.listdir(frames_dir) if os.path.isdir(os.path.join(frames_dir, d))]

    print(f"🧠 Analyzing emotions across {len(clip_dirs)} clips...")

    for clip in tqdm(clip_dirs):
        clip_path = os.path.join(frames_dir, clip)
        frames = [os.path.join(clip_path, f) for f in os.listdir(clip_path) if f.endswith(".jpg")]

        if not frames:
            clip_scores[clip] = 0
            continue

        happiness_scores = []

        for frame in frames[::3]:  # sample every 3rd frame for speed
            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                happiness = result[0]['emotion'].get('happy', 0)
                happiness_scores.append(happiness)
            except Exception:
                pass

        clip_scores[clip] = np.mean(happiness_scores) if happiness_scores else 0

    # Save results
    with open(output_file, "w") as f:
        for clip, score in sorted(clip_scores.items(), key=lambda x: x[1], reverse=True):
            f.write(f"{clip},{score:.2f}\n")

    print(f"✅ Emotion scores saved to {output_file}")

if __name__ == "__main__":
    analyze_emotions()

