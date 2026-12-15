import torch
from torch import nn

class LeadWiseFusion(nn.Module):
    """Learn one bounded ACE weight per forecast horizon."""

    def __init__(self, forecast_hours=72, tau_hours=48.0):
        super().__init__()
        if forecast_hours < 1 or tau_hours <= 0:
            raise ValueError('Invalid horizon or tau')
        hours = torch.arange(1, forecast_hours + 1, dtype=torch.float32)
        prior = torch.exp(-hours / tau_hours).clamp(0.0001, 1 - 0.0001)
        self.register_buffer('prior_alpha', prior)
        self.logits = nn.Parameter(torch.logit(prior))

    def ace_weights(self):
        """Return (H,) ACE mixture weights in the open unit interval."""
        return torch.sigmoid(self.logits)

    def forward(self, ace_speed, sdo_speed):
        """Blend two (B,H) predictions, expressed in km/s."""
        if ace_speed.shape != sdo_speed.shape or ace_speed.ndim != 2:
            raise ValueError('Expected matching ACE/SDO tensors shaped (batch, hours)')
        if ace_speed.shape[1] != self.logits.numel():
            raise ValueError('Unexpected forecast horizon')
        alpha = self.ace_weights().unsqueeze(0)
        return alpha * ace_speed + (1.0 - alpha) * sdo_speed

