"""Data/feature preparation module; no model loading or inference."""
from __future__ import annotations
from pathlib import Path
if __package__:
    from .fetch_live import create_live_inputs
else:
    from fetch_live import create_live_inputs


def create_inputs(t0: str, *, output_dir: str | Path,
                  io_threads: int = 4, lag_minutes: int = 60,
                  enable_helioviewer: bool = True,
                  enable_interpolation: bool = True,
                  max_interpolation_gap_hours: float = 36.0,
                  enable_rotation: bool = True,
                  rotation_days: float = 27.0) -> dict:
    """Produce inputs.npz and manifest.json; runs frozen ACE preprocessing.

    SDO priority: NASA -> Helioviewer -> temporal linear -> 27-day proxy.
    The returned NPZ can be replayed independently via inference_pipeline.
    """
    return create_live_inputs(t0=t0,output_dir=Path(output_dir),
                              io_threads=io_threads,lag_minutes=lag_minutes,
                              enable_helioviewer=enable_helioviewer,
                              enable_interpolation=enable_interpolation,
                              max_interpolation_gap_hours=max_interpolation_gap_hours,
                              enable_rotation=enable_rotation,
                              rotation_days=rotation_days)
