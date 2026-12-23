"""Small parsers for GROMACS file formats (ndx, gro box, xvg)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_ndx_groups(path) -> list[str]:
    names = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            names.append(s[1:-1].strip())
    return names


def read_gro_box(path) -> list[float]:
    """Return the three diagonal box lengths (nm) from the last line of a .gro file."""
    for line in reversed(Path(path).read_text().splitlines()):
        if line.strip():
            vals = [float(v) for v in line.split()]
            if len(vals) < 3:
                raise ValueError(f"cannot parse box line in {path}: {line!r}")
            return vals[:3]
    raise ValueError(f"empty gro file: {path}")


def parse_xvg(path) -> np.ndarray:
    """Parse a numeric xvg file, skipping '#' and '@' lines. Returns 2-D array."""
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s[0] in "#@":
            continue
        try:
            rows.append([float(x) for x in s.split()])
        except ValueError:
            continue
    if not rows:
        return np.zeros((0, 0))
    width = min(len(r) for r in rows)
    return np.array([r[:width] for r in rows])


def last_xvg_time(path):
    """Cheaply return the last time stamp (first column) of an xvg file, or None."""
    p = Path(path)
    if not p.exists():
        return None
    last = None
    for line in p.read_text().splitlines():
        s = line.strip()
        if s and s[0] not in "#@":
            last = s
    if last is None:
        return None
    try:
        return float(last.split()[0])
    except ValueError:
        return None
