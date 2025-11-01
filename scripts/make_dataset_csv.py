import os
import csv

def main():
    root = "data/frames"
    output_csv = "data/training_data.csv"

    if not os.path.exists(root):
        print(f"❌ Directory not found: {root}")
        return

    rows = []
    for clip_name in sorted(os.listdir(root)):
        clip_dir = os.path.join(root, clip_name)
        if os.path.isdir(clip_dir):
            frames = [f for f in os.listdir(clip_dir) if f.endswith(".jpg")]
            if frames:
                rows.append([clip_name, len(frames), clip_dir])

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_name", "num_frames", "path"])
        writer.writerows(rows)

    print(f"✅ Saved {len(rows)} entries to {output_csv}")

if __name__ == "__main__":
    main()
