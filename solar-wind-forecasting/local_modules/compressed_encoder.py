from torch import nn
from .image_encoder import ImageEncoder

class CompressedImageSequenceEncoder(nn.Module):
    """Inception CNN -> 6144-to-512 projection -> BiLSTM(256)."""

    def __init__(self, in_channels=2, branch_channels=96, projection_size=512, hidden_size=256):
        super().__init__()
        if projection_size < 1 or hidden_size < 1:
            raise ValueError('Projection and hidden sizes must be positive')
        self.image_encoder = ImageEncoder(in_channels=in_channels, branch_channels=branch_channels)
        flattened_features = branch_channels * 4 * 4 * 4
        self.projection = nn.Sequential(nn.Linear(flattened_features, projection_size), nn.ReLU())
        self.lstm = nn.LSTM(input_size=projection_size, hidden_size=hidden_size, batch_first=True, bidirectional=True)
        self.activation = nn.ReLU()

    def forward(self, images):
        if images.ndim != 5:
            raise ValueError('Expected images with shape (B,T,C,H,W)')
        batch, steps, channels, height, width = images.shape
        frames = images.reshape(batch * steps, channels, height, width)
        frame_features = self.image_encoder(frames)
        compressed = self.projection(frame_features)
        sequence = compressed.reshape(batch, steps, -1)
        _, (hidden, _) = self.lstm(sequence)
        combined = hidden.transpose(0, 1).reshape(batch, -1)
        return self.activation(combined)

