import torch
from torchvision import transforms
from PIL import Image
import os

class FramesClipDataset:
    def __init__(self, root_dir, transform=None, clip_len=16):
        self.root_dir = root_dir
        self.clips = sorted(os.listdir(root_dir))
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        self.clip_len = clip_len
        print(f"Loaded {len(self.clips)} clips from {root_dir}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        clip_name = self.clips[idx]
        clip_path = os.path.join(self.root_dir, clip_name)
        frames = sorted(os.listdir(clip_path))[:self.clip_len]

        imgs = []
        for f in frames:
            img = Image.open(os.path.join(clip_path, f)).convert("RGB")
            img = self.transform(img)
            imgs.append(img)

        # Stack into tensor shape [C, T, H, W]
        clip_tensor = torch.stack(imgs, dim=1)
        return clip_tensor, clip_name
