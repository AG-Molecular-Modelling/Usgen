"""SLURM script generation and submission."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import usgen as _pkg
from .layout import log_dir, workdir


def compress_ranges(nums) -> str:
    nums = sorted(set(int(n) for n in nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(parts)


def write_script(cfg, name: str, command: str, array=None, script_dir=None) -> Path:
    s = cfg.slurm
    logs = log_dir(cfg)
    logs.mkdir(parents=True, exist_ok=True)
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}"]
    if array is not None:
        spec = compress_ranges(array)
        if s.max_parallel:
            spec += f"%{int(s.max_parallel)}"
        lines.append(f"#SBATCH --array={spec}")
        lines.append(f"#SBATCH --output={logs}/slurm_{name}_%A_%a.out")
    else:
        lines.append(f"#SBATCH --output={logs}/slurm_{name}_%j.out")
    lines.append("#SBATCH --nodes=1")
    lines.append("#SBATCH --ntasks=1")
    lines.append(f"#SBATCH --cpus-per-task={int(s.cpus_per_task)}")
    if s.gres:
        lines.append(f"#SBATCH --gres={s.gres}")
    elif s.gpus:
        lines.append(f"#SBATCH --gres=gpu:{int(s.gpus)}")
    lines.append(f"#SBATCH --time={s.time}")
    if s.partition:
        lines.append(f"#SBATCH --partition={s.partition}")
    if s.account:
        lines.append(f"#SBATCH --account={s.account}")
    for extra in s.extra_sbatch or []:
        lines.append(f"#SBATCH {extra}")
    lines += ["", "set -euo pipefail"]
    for m in s.modules or []:
        lines.append(f"module load {m}")
    for c in s.setup_commands or []:
        lines.append(c)
    pkg_root = Path(_pkg.__file__).resolve().parent.parent
    lines += [
        f'export PYTHONPATH="{pkg_root}${{PYTHONPATH:+:$PYTHONPATH}}"',
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
        f"cd {workdir(cfg)}",
        command,
        "",
    ]
    d = Path(script_dir) if script_dir else workdir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.sbatch"
    path.write_text("\n".join(lines))
    return path


def submit(script: Path, dependency: str | None = None) -> str:
    if shutil.which("sbatch") is None:
        raise RuntimeError("'sbatch' not found; copy the scripts to a SLURM login node and submit there")
    cmd = ["sbatch", "--parsable"]
    if dependency:
        cmd.append(f"--dependency=afterok:{dependency}")
    cmd.append(str(script))
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"sbatch failed: {out.stderr.strip()}")
    m = re.match(r"(\d+)", out.stdout.strip())
    if not m:
        raise RuntimeError(f"could not parse sbatch output: {out.stdout!r}")
    return m.group(1)
