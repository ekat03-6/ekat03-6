from torch import nn
from .compressed_encoder import CompressedImageSequenceEncoder

class SolarWindModel(nn.Module):
    """Predict speed solely from AIA images with a train-mean anchor."""

    def __init__(self, image_channels=2, image_hidden_size=256, projection_size=512, forecast_hours=72, lstm_activation='identity'):
        super().__init__()
        self.image_encoder = CompressedImageSequenceEncoder(in_channels=image_channels, projection_size=projection_size, hidden_size=image_hidden_size)
        if lstm_activation == 'identity':
            self.image_encoder.activation = nn.Identity()
        elif lstm_activation != 'relu':
            raise ValueError('lstm_activation must be identity or relu')
        self.image_head = nn.Sequential(nn.Linear(image_hidden_size * 2, 128), nn.ReLU(), nn.Linear(128, forecast_hours))
        nn.init.zeros_(self.image_head[-1].weight)
        nn.init.zeros_(self.image_head[-1].bias)

    def forward(self, images):
        features = self.image_encoder(images)
        return self.image_head(features)

