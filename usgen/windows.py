"""Pure functions: choose window centres and match them to frames of the pull run."""
from __future__ import annotations

import math

import numpy as np


def _arange(lo: float, hi: float, step: float) -> list[float]:
    n = int(math.floor((hi - lo) / step + 1e-9))
    return [lo + i * step for i in range(n + 1)]


def default_range(values) -> tuple[float, float]:
    vmin, vmax = float(np.min(values)), float(np.max(values))
    lo = math.ceil(vmin * 100 - 1e-9) / 100
    hi = math.floor(vmax * 100 + 1e-9) / 100
    return lo, hi


def build_targets(lo: float, hi: float, spacing: float, refine=()) -> list[float]:
    """Uniform grid from lo to hi, with [a, b, s] refinement ranges replacing the base grid
    strictly inside (a, b)."""
    if hi < lo:
        raise ValueError(f"window range is empty (min {lo} > max {hi})")
    pts = _arange(lo, hi, spacing)
    for a, b, s in refine:
        a, b = (a, b) if a <= b else (b, a)
        pts = [p for p in pts if not (a + 1e-6 < p < b - 1e-6)]
        pts += [p for p in _arange(a, b, s) if lo - 1e-9 <= p <= hi + 1e-9]
    pts = sorted(round(p, 4) for p in pts)
    out: list[float] = []
    for p in pts:
        if not out or p - out[-1] > 1e-3:
            out.append(p)
    return out


def select_frames(times, values, targets, tolerance: float) -> list[dict]:
    """For each target find the frame of the pull trajectory closest in coordinate value.

    Targets outside the sampled range (beyond `tolerance`) are dropped. Targets whose nearest
    frame is further than `tolerance` away are kept but flagged.
    """
    times = np.asarray(times, float)
    values = np.asarray(values, float)
    vmin, vmax = values.min(), values.max()
    out = []
    for tgt in targets:
        if tgt < vmin - tolerance or tgt > vmax + tolerance:
            continue
        dev = np.abs(values - tgt)
        i = int(np.argmin(dev))  # first occurrence on ties
        out.append({
            "target": float(tgt),
            "frame": i,
            "src_time": float(times[i]),
            "src_value": float(values[i]),
            "deviation": float(dev[i]),
            "warn": bool(dev[i] > tolerance),
        })
    return out


def check_half_box(max_distance: float, box, dim: str, geometry: str):
    """For distance geometry the pull distance must stay below half the shortest pulled box vector."""
    if geometry != "distance":
        return None
    flags = str(dim).split()
    dims = [b for b, f in zip(box, flags) if f.upper().startswith("Y")] or list(box)
    half = 0.5 * min(dims)
    if max_distance >= half:
        return (f"largest window distance {max_distance:.3f} nm is not below half the box "
                f"({half:.3f} nm); use a larger box, restrict pull.dim, or a direction geometry")
    return None
