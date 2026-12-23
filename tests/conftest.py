import sys
import textwrap
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FAKE = Path(__file__).with_name("fake_gmx.py")


@pytest.fixture
def project(tmp_path):
    (tmp_path / "eq.gro").write_text("sys\n 1\n    1SOL     OW    1   0.000   0.000   0.000\n   6.0   6.0   6.0\n")
    (tmp_path / "topol.top").write_text("; top\n")
    (tmp_path / "index.ndx").write_text("[ System ]\n1\n[ Protein ]\n1\n[ LIG ]\n1\n")
    cfg = {
        "workdir": "run",
        "system": {"gro": "eq.gro", "top": "topol.top", "ndx": "index.ndx"},
        "groups": {"reference": "Protein", "pulled": "LIG"},
        "pull": {"k": 1000, "rate": 0.01, "length": 1.0, "nstout": 500},
        "windows": {"spacing": 0.1},
        "equil": {"time_ps": 4},
        "production": {"time_ns": 0.02},
        "run": {"gmx": f"{sys.executable} {FAKE}", "max_parallel": 2},
        "analysis": {"bins": 60, "bootstrap": 5, "convergence_blocks": 2},
        "slurm": {"partition": "gpu", "modules": ["gromacs/2024"], "max_parallel": 4},
    }
    path = tmp_path / "us.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return tmp_path, path
