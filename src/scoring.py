import torch
import faiss
import numpy as np

def rank_highlights(features_path="data/features.pt", top_k=5, out_path="data/ranked_clips.txt"):
    # Load clip features
    features = torch.load(features_path)
    clip_names = list(features.keys())
    feats = torch.stack(list(features.values())).numpy()

    # Normalize
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)

    # Build FAISS index
    dim = feats.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(feats)

    # Compute similarity matrix
    sims = np.matmul(feats, feats.T)

    # Calculate uniqueness + representativeness score
    # (simple heuristic: highlight = distinct but high-quality visual)
    diversity = 1 - np.mean(sims, axis=1)
    quality = np.linalg.norm(feats, axis=1)
    scores = 0.6 * quality + 0.4 * diversity

    # Rank clips
    ranked = sorted(zip(clip_names, scores), key=lambda x: x[1], reverse=True)

    # Save
    with open(out_path, "w") as f:
        for name, score in ranked[:top_k]:
            f.write(f"{name},{score:.4f}\n")

    print(f"✨ Saved top {top_k} ranked clips to {out_path}")
    print("🏆 Top highlights:")
    for name, score in ranked[:top_k]:
        print(f" - {name}: {score:.4f}")

    return ranked[:top_k]

