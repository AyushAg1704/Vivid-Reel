import torch
from torch.utils.data import DataLoader
from src.dataloader import FramesClipDataset
from src.model import SimpleVideoCNN
import torch.nn as nn
import torch.optim as optim

# Load dataset
dataset = FramesClipDataset("data/frames")
loader = DataLoader(dataset, batch_size=1, shuffle=True)

# Initialize model
model = SimpleVideoCNN(num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Dummy labels for now (we just test pipeline)
for i, (clips, names) in enumerate(loader):
    labels = torch.randint(0, 2, (clips.size(0),))  # random labels
    outputs = model(clips)
    loss = criterion(outputs, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Batch {i+1}/{len(loader)} | Loss: {loss.item():.4f}")
    if i == 4:  # only 5 batches for sanity check
        break

print("✅ Training pipeline works!")
