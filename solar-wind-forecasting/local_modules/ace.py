from .ace_encoder import AceEncoder
from torch import nn


class SolarWindModel(nn.Module):
    """Forecast standardized 1..72h speed as Vlast plus a learned residual."""

    def __init__(self, n_ace_features=6, hidden_size=100, forecast_hours=72):
        super().__init__()
        self.encoder = AceEncoder(n_features=n_ace_features, embedding_size=32, hidden_size=hidden_size)
        self.predictor = nn.Sequential(nn.Linear(hidden_size * 2, 128), nn.ReLU(), nn.Linear(128, forecast_hours))
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def forward(self, ace_history, vlast_standardized):
        """Inputs: (B,20,F), (B,). Output: standardized (B,72)."""
        if ace_history.ndim != 3:
            raise ValueError('ace_history must be (batch, time, features)')
        if vlast_standardized.ndim != 1 or vlast_standardized.size(0) != ace_history.size(0):
            raise ValueError('vlast_standardized must be (batch,)')
        residual = self.predictor(self.encoder(ace_history))
        return vlast_standardized.unsqueeze(1) + residual

