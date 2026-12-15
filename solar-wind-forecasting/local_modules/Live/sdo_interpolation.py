"""Causal-at-origin temporal interpolation for missing SDO frames.

Each 12-hour slot is one sample. Interpolation uses only successfully acquired
NASA/Helioviewer frames; BOTH real image observation times must be <= the
forecast's permitted cutoff. It never treats an interpolated frame as a real
observation and never silently extrapolates at an edge.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

ORIGINAL_SOURCES = frozenset({'nasa_browse', 'helioviewer'})


def fill_sdo_by_time(slots, results, cutoff, *, max_gap_hours=36.0):
    """Mutate results[(slot_index, wavelength)] with bounded linear fills.

    Returns inserted metadata list. Valid endpoints must be ORIGINAL_SOURCES
    and their observation timestamp <= cutoff (global as-of t0; not per slot).
    Image interpolation is performed on float32 (64,64) arrays, not JPEG bytes.
    An interior slot is interpolable only when the distance between the two
    known frame slots is <= max_gap_hours. No extrapolation is performed.
    """
    if not 12 <= float(max_gap_hours) <= 108:
        raise ValueError('max_gap_hours must be in [12,108]')
    cutoff = pd.Timestamp(cutoff)
    inserted = []
    for wave in (193, 211):
        anchors = []
        for k, slot in enumerate(slots):
            result = results.get((k, wave))
            if result is None:
                continue
            arr, info = result
            if info.get('source') not in ORIGINAL_SOURCES:
                continue
            observed = pd.Timestamp(info['observation_time_utc'])
            if observed > cutoff:
                raise ValueError('SDO anchor observation is newer than t0 cutoff')
            if arr.shape != (64, 64) or not np.isfinite(arr).all():
                raise ValueError('Invalid SDO anchor array')
            anchors.append(k)
        for left, right in zip(anchors, anchors[1:]):
            gap = (slots[right] - slots[left]).total_seconds() / 3600
            if gap > max_gap_hours:
                continue
            if right - left < 2:
                continue
            left_arr, left_info = results[(left, wave)]
            right_arr, right_info = results[(right, wave)]
            for k in range(left + 1, right):
                if (k, wave) in results:
                    continue
                alpha = (slots[k] - slots[left]).total_seconds() / (slots[right] - slots[left]).total_seconds()
                arr = ((1. - alpha) * left_arr + alpha * right_arr).astype(np.float32)
                if not np.isfinite(arr).all():
                    raise ValueError('SDO interpolation produced NaN/Inf')
                arr = np.clip(arr, 0., 1.)
                info = {
                    'slot': slots[k].isoformat(),
                    'wave': wave,
                    'source': 'temporal_linear_interpolation',
                    'fallback_used': True,
                    'url': None,
                    'observation_time_utc': None,  # never label synthetic image as observed
                    'observation_age_hours': None,
                    'proxy_slot_utc': None,
                    'solar_rotation_days': None,
                    'image_id': None,
                    'listing_url': None,
                    'interpolation_alpha': round(float(alpha), 6),
                    'interpolation_max_gap_hours': float(max_gap_hours),
                    'left_slot_utc': slots[left].isoformat(),
                    'right_slot_utc': slots[right].isoformat(),
                    'left_observation_utc': left_info['observation_time_utc'],
                    'right_observation_utc': right_info['observation_time_utc'],
                    'left_source': left_info['source'],
                    'right_source': right_info['source'],
                    'publication_time_verified': False,
                    'equivalent_to_training_image_unverified': True,
                    'synthetic_frame': True,
                }
                results[(k, wave)] = (arr, info)
                inserted.append(info)
    return inserted
