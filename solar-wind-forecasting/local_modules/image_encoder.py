from torch import nn
from .inception import InceptionBlock

class ImageEncoder(nn.Module):

    def __init__(self, in_channels=2, branch_channels=96):
        super().__init__()
        self.first_conv = nn.Sequential(nn.Conv2d(in_channels, branch_channels, kernel_size=7, padding=3), nn.ReLU())
        out_channels = branch_channels * 4
        self.inception1 = InceptionBlock(branch_channels, branch_channels)
        self.inception2 = InceptionBlock(out_channels, branch_channels)
        self.inception3 = InceptionBlock(out_channels, branch_channels)
        self.pool = nn.Sequential(nn.ConstantPad2d((0, 1, 0, 1), float('-inf')), nn.MaxPool2d(kernel_size=3, stride=2))
        self.flatten = nn.Flatten(start_dim=1)

    def forward(self, images):
        x = self.first_conv(images)
        x = self.pool(x)
        x = self.inception1(x)
        x = self.pool(x)
        x = self.inception2(x)
        x = self.pool(x)
        x = self.inception3(x)
        x = self.pool(x)
        return self.flatten(x)

