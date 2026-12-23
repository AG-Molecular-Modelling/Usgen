"""Working-directory layout, the window plan and per-window status."""
from __future__ import annotations

import json
from pathlib import Path

from .gmxio import last_xvg_time


def workdir(cfg) -> Path:
    return Path(cfg.workdir)


def pull_dir(cfg) -> Path:
    return workdir(cfg) / "01_pull"


def windows_dir(cfg) -> Path:
    return workdir(cfg) / "02_windows"


def analysis_dir(cfg) -> Path:
    return workdir(cfg) / "03_analysis"


def log_dir(cfg) -> Path:
    return workdir(cfg) / "logs"


def plan_path(cfg) -> Path:
    return workdir(cfg) / "plan.json"


def save_plan(cfg, plan: dict) -> None:
    workdir(cfg).mkdir(parents=True, exist_ok=True)
    plan_path(cfg).write_text(json.dumps(plan, indent=2))


def load_plan(cfg) -> dict:
    p = plan_path(cfg)
    if not p.exists():
        raise RuntimeError(f"no window plan found ({p}). Run 'usgen windows' first.")
    return json.loads(p.read_text())


def win_dir(cfg, w: dict) -> Path:
    return windows_dir(cfg) / w["dir"]


def window_status(cfg, w: dict) -> dict:
    """Derive status purely from files so that concurrent jobs never share mutable state."""
    d = win_dir(cfg, w)
    if (d / "FAILED").exists():
        status = "failed"
    elif (d / "prod.gro").exists():
        status = "done"
    elif (d / "prod.tpr").exists():
        status = "production"
    elif (d / "eq.gro").exists():
        status = "eq_done"
    elif (d / "eq.tpr").exists():
        status = "equilibration"
    else:
        status = "pending"
    progress = None
    if status == "production":
        t = last_xvg_time(d / "prod_pullx.xvg")
        total = cfg.production.time_ns * 1000.0
        if t is not None and total > 0:
            progress = min(1.0, t / total)
    return {"status": status, "progress": progress}
