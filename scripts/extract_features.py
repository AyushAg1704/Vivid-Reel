from src.feature_extractor import FrameFeatureExtractor

if __name__ == "__main__":
    extractor = FrameFeatureExtractor(model_name="resnet50")
    extractor.extract_folder("data/frames", "data/features.pt")
