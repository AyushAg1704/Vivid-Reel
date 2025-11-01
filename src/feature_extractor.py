import torch
import timm
from torchvision import transforms
from PIL import Image
import os

class FrameFeatureExtractor:
    def __init__(self, model_name="resnet50"):
        self.model = timm.create_model(model_name, pretrained=True)
        self.model.eval()
        self.model = torch.nn.Sequential(*(list(self.model.children())[:-1]))  # remove classifier
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def extract_folder(self, frames_dir, out_path="data/features.pt"):
        features = {}
        for clip_name in os.listdir(frames_dir):
            clip_path = os.path.join(frames_dir, clip_name)
            clip_feats = []
            for img_name in sorted(os.listdir(clip_path)):
                img_path = os.path.join(clip_path, img_name)
                img = Image.open(img_path).convert("RGB")
                x = self.transform(img).unsqueeze(0)
                with torch.no_grad():
                    feat = self.model(x).squeeze().flatten().cpu()
                clip_feats.append(feat)
            features[clip_name] = torch.stack(clip_feats).mean(dim=0)
            print(f"✅ Extracted features for {clip_name}")
        torch.save(features, out_path)
        print(f"✨ Saved all clip features to {out_path}")
