import torch
from torch import nn

class InceptionBlock(nn.Module):

    def __init__(self, in_channels, branch_channels=96):
        super().__init__()
        self.branch1 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, kernel_size=1), nn.ReLU())
        self.branch2 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, kernel_size=1), nn.ReLU(), nn.Conv2d(branch_channels, branch_channels, kernel_size=3, padding=1), nn.ReLU())
        self.branch3 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, kernel_size=1), nn.ReLU(), nn.Conv2d(branch_channels, branch_channels, kernel_size=5, padding=2), nn.ReLU())
        self.branch4 = nn.Sequential(nn.MaxPool2d(kernel_size=3, stride=1, padding=1), nn.ReLU(), nn.Conv2d(in_channels, branch_channels, kernel_size=1), nn.ReLU())

    def forward(self, x):
        features1 = self.branch1(x)
        features2 = self.branch2(x)
        features3 = self.branch3(x)
        features4 = self.branch4(x)
        return torch.cat([features1, features2, features3, features4], dim=1)
