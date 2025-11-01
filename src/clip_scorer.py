import cv2
import numpy as np
import os

def score_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml").detectMultiScale(gray, 1.3, 5)
    brightness = np.mean(frame)
    colorfulness = np.mean(np.std(frame, axis=(0, 1)))
    motion_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    score = (len(faces) * 3) + (brightness / 50) + (colorfulness / 20) + (motion_score / 200)
    return score

def score_clips(frames_dir, out_path="data/clip_scores.txt"):
    results = []
    for clip_name in sorted(os.listdir(frames_dir)):
        clip_path = os.path.join(frames_dir, clip_name)
        if not os.path.isdir(clip_path):
            continue
        frame_scores = []
        for frame_name in sorted(os.listdir(clip_path)):
            frame = cv2.imread(os.path.join(clip_path, frame_name))
            if frame is None:
                continue
            frame_scores.append(score_frame(frame))
        clip_score = np.mean(frame_scores) if frame_scores else 0
        results.append((clip_name, clip_score))
    results.sort(key=lambda x: x[1], reverse=True)
    with open(out_path, "w") as f:
        for name, score in results:
            f.write(f"{name} {score:.2f}\n")
    print(f"✅ Scored {len(results)} clips. Results saved to {out_path}")

if __name__ == "__main__":
    score_clips("data/frames")

