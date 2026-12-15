import math
import torch
from torch import nn
from .ace import SolarWindModel as ACEModel
from .sdo import SolarWindModel as SDOModel
from .fusion import LeadWiseFusion

class OldFusionPeakModel(nn.Module):
    """End-to-end inference in km/s with a nonnegative peak correction."""

    def __init__(self, ace_kwargs=None, sdo_kwargs=None, forecast_hours=72, tau_hours=48.0, threshold_kms=450.0, ace_target_mean=0.0, ace_target_std=1.0, sdo_target_mean=0.0, sdo_target_std=1.0, gamma=0.0):
        super().__init__()
        if forecast_hours != 72:
            raise ValueError('Expected a 72-hour forecast')
        if not math.isfinite(threshold_kms) or not 0 <= gamma:
            raise ValueError('Invalid threshold or gamma')
        if min(ace_target_std, sdo_target_std) <= 0:
            raise ValueError('Target standard deviations must be positive')
        ace_kwargs = dict(ace_kwargs or {})
        sdo_kwargs = dict(sdo_kwargs or {})
        if int(ace_kwargs.get('forecast_hours', forecast_hours)) != forecast_hours:
            raise ValueError('ACE forecast horizon mismatch')
        if int(sdo_kwargs.get('forecast_hours', forecast_hours)) != forecast_hours:
            raise ValueError('SDO forecast horizon mismatch')
        self.ace = ACEModel(**ace_kwargs)
        self.sdo = SDOModel(**sdo_kwargs)
        self.fusion = LeadWiseFusion(forecast_hours=forecast_hours, tau_hours=tau_hours)
        self.register_buffer('ace_target_mean', torch.tensor(float(ace_target_mean)))
        self.register_buffer('ace_target_std', torch.tensor(float(ace_target_std)))
        self.register_buffer('sdo_target_mean', torch.tensor(float(sdo_target_mean)))
        self.register_buffer('sdo_target_std', torch.tensor(float(sdo_target_std)))
        self.register_buffer('gamma', torch.tensor(float(gamma)))
        self.register_buffer('threshold_kms', torch.tensor(float(threshold_kms)))

    def forward(self, ace_history_standardized, images, vlast_standardized, *, return_components=False):
        """Return physical-speed forecasts (B,72) with aligned batch inputs.

        ACE: (B,20,6), with the first 3 channels normalized using ACE scalers.
        Images: (B,10,2,64,64), with original dataset image preprocessing.
        Vlast: (B,), normalized using ACE target mean and standard deviation.
        """
        ace_z = self.ace(ace_history_standardized, vlast_standardized)
        sdo_z = self.sdo(images)
        ace_kms = ace_z * self.ace_target_std + self.ace_target_mean
        sdo_kms = sdo_z * self.sdo_target_std + self.sdo_target_mean
        fused_kms = self.fusion(ace_kms, sdo_kms)
        corrected = fused_kms + self.gamma * torch.relu(fused_kms - self.threshold_kms)
        if return_components:
            return {'ace_kms': ace_kms, 'sdo_kms': sdo_kms, 'fusion_kms': fused_kms, 'corrected_kms': corrected}
        return corrected

