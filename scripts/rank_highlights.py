from src.scoring import rank_highlights

if __name__ == "__main__":
    rank_highlights("data/features.pt", top_k=5)
