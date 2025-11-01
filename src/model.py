import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleVideoCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleVideoCNN, self).__init__()
        self.conv1 = nn.Conv3d(3, 16, kernel_size=(3,3,3), stride=1, padding=1)
        self.pool = nn.MaxPool3d((1,2,2))
        self.conv2 = nn.Conv3d(16, 32, kernel_size=(3,3,3), stride=1, padding=1)
        self.fc1 = nn.Linear(32 * 16 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: [B, 3, T, H, W]
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
