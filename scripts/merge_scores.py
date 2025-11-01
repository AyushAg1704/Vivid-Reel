import numpy as np
from pathlib import Path

clip_scores_path = Path("data/clip_scores.txt")
emotion_scores_path = Path("data/emotion_scores.txt")
final_scores_path = Path("data/final_scores.txt")

def load_scores(path):
    scores = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                name, score = parts
                scores[name] = float(score)
    return scores

def main():
    clip_scores = load_scores(clip_scores_path)
    emotion_scores = load_scores(emotion_scores_path)

    final_scores = {}
    for clip in clip_scores:
        tech = clip_scores.get(clip, 0)
        emo = emotion_scores.get(clip, 0)
        final = 0.6 * tech + 0.4 * emo   # 60/40 weighting
        final_scores[clip] = final

    with open(final_scores_path, "w") as f:
        for clip, score in sorted(final_scores.items(), key=lambda x: -x[1]):
            f.write(f"{clip} {score:.4f}\n")

    print(f"✅ Merged {len(final_scores)} clips into {final_scores_path}")

if __name__ == "__main__":
    main()

