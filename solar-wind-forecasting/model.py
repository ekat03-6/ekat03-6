#!/usr/bin/env python3
# Example submission. Replace with anything — this exists to show the shape
# of the contract, not to constrain your language.
#
# Usage:  python3 model.py 20261111T060000Z   ->  JSON on stdout

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from local_modules.model_arc.integrated import OldFusionPeakModel
from local_modules.input_dataset import prepare_input
from local_modules.realtime_data import fetch_data 


FORECAST_HOURS = 72

WEIGHTS_DIR = (
    Path(__file__).resolve().parent
    / "local_modules"
    / "ensemble_v1"
)



def load_model(filename):
    """Load a frozen forecasting model and its scalers."""
    checkpoint = torch.load(
        WEIGHTS_DIR / filename,
        map_location="cpu",
        weights_only=False,
    )

    model = OldFusionPeakModel(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    return model, checkpoint["ace_scalers"]


# Load models once.
model0, scalers0 = load_model("phase0.pt")
model3, scalers3 = load_model("phase3.pt")

def predict(t0):
    """Return 72 hourly solar-wind speed forecasts in km/s."""

    data = fetch_data(t0)

    # NPZ_INPUT_ADAPTER_V1
    with np.load(data["inputs_path"], allow_pickle=False) as npz:
        ace = npz["ace_features"]
        images = npz["images"]
        vlast = float(npz["vlast_raw"].item())

        if ace.shape != (1, 20, 6):
            raise ValueError(f"Unexpected ACE shape: {ace.shape}")
        if images.shape != (1, 10, 2, 64, 64):
            raise ValueError(f"Unexpected SDO shape: {images.shape}")

        data = {
            "ace_history_with_mask": ace[0].copy(),
            "images": images[0].copy(),
            "vlast_raw": vlast,
        }

    # Extract Vlast from fetched data.
    vlast = data["vlast_raw"]

    inputs0 = prepare_input(data, scalers0, vlast)
    inputs3 = prepare_input(data, scalers3, vlast)

    with torch.inference_mode():
        pred0 = model0(*inputs0)
        pred3 = model3(*inputs3)

        prediction = 0.5 * pred0 + 0.5 * pred3


    return [
        round(float(v), 6)
        for v in prediction.squeeze(0).cpu().tolist()
    ]


def main():
    if len(sys.argv) != 2:
        print("usage: model.py <YYYYMMDDTHHMMSSZ>", file=sys.stderr)
        return 2

    t0 = datetime.strptime(sys.argv[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    speeds = predict(t0)

    if len(speeds) != FORECAST_HOURS:
        print(
            "FATAL: produced %d values, need %d" % (len(speeds), FORECAST_HOURS),
            file=sys.stderr,
        )
        return 3

    json.dump(
        {
            "t0": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "valid_from": (t0 + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast_speed_kms": [float(v) for v in speeds],
        },
        sys.stdout,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
