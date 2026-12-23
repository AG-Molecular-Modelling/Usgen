"""Workflow stages: pull -> windows -> (equilibration + production per window)."""
from __future__ import annotations

import datetime as dt
import os
import queue
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import mdp as M
from .gmx import Gmx, GmxError
from .gmxio import parse_xvg, read_gro_box
from .layout import (load_plan, log_dir, pull_dir, save_plan, win_dir, window_status,
                     windows_dir, workdir)
from .windows import build_targets, check_half_box, default_range, select_frames


def make_gmx(cfg, dry_run=False) -> Gmx:
    return Gmx(cfg.run.gmx, dry_run=dry_run, logdir=log_dir(cfg))


def _mdrun_args(cfg, ntomp_default=None) -> list[str]:
    ntomp = cfg.run.ntomp or ntomp_default
    if not ntomp and os.environ.get("SLURM_CPUS_PER_TASK"):
        ntomp = os.environ["SLURM_CPUS_PER_TASK"]
    args = ["-ntomp", str(ntomp)] if ntomp else []
    return args + shlex.split(cfg.run.mdrun_extra or "")


def _grompp(cfg, gmx, cwd, name, mdp, conf, out, po):
    gmx.run(["grompp", "-f", mdp, "-c", conf, "-p", cfg.system.top, "-n", cfg.system.ndx,
             "-o", out, "-po", po] + shlex.split(cfg.run.grompp_extra or ""),
            cwd=cwd, name=name)


# ----------------------------------------------------------------------------- pull
def run_pull(cfg, dry_run=False, force=False, env=None):
    d = pull_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    gmx = make_gmx(cfg, dry_run)
    if (d / "pull.gro").exists() and (d / "pullx.xvg").exists() and not force and not dry_run:
        print("pull run already finished (use --force to redo)")
        return
    if cfg.pull.geometry == "distance":
        box = read_gro_box(cfg.system.gro)
        flags = str(cfg.pull.dim).split()
        dims = [b for b, f in zip(box, flags) if f.upper().startswith("Y")] or box
        if cfg.pull.length >= 0.5 * min(dims):
            print(f"warning: pull.length ({cfg.pull.length} nm) >= half the box ({0.5 * min(dims):.2f} nm); "
                  "the pull distance may exceed the minimum-image limit")
    nsteps = M.nsteps_for_ps(cfg.pull.length / abs(cfg.pull.rate), cfg.md.dt)
    opts = M.build_options(cfg, M.PULL_STAGE, nsteps=nsteps)
    (d / "pull.mdp").write_text(M.render_mdp(opts, "usgen: constant-velocity pull"))
    if not (d / "pull.tpr").exists() or force or dry_run:
        _grompp(cfg, gmx, d, "pull_grompp", "pull.mdp", cfg.system.gro, "pull.tpr", "pull_out.mdp")
    args = ["mdrun", "-deffnm", "pull", "-px", "pullx.xvg", "-pf", "pullf.xvg"] + _mdrun_args(cfg)
    if (d / "pull.cpt").exists() and not force and not dry_run:
        args += ["-cpi", "pull.cpt"]
    gmx.run(args, cwd=d, name="pull_mdrun", env=env)
    if not dry_run:
        print(f"pull run finished: {d}")


# ----------------------------------------------------------------------------- windows
def make_windows(cfg, dry_run=False, force=False):
    d = pull_dir(cfg)
    px = d / "pullx.xvg"
    if not px.exists():
        raise RuntimeError(f"{px} not found; run 'usgen pull' first")
    data = parse_xvg(px)
    if data.shape[0] < 2 or data.shape[1] < 2:
        raise RuntimeError(f"{px} has no usable data")
    times, values = data[:, 0], data[:, 1]
    lo_d, hi_d = default_range(values)
    lo = cfg.windows.min if cfg.windows.min is not None else lo_d
    hi = cfg.windows.max if cfg.windows.max is not None else hi_d
    targets = build_targets(lo, hi, cfg.windows.spacing, cfg.windows.refine or [])
    sel = select_frames(times, values, targets, cfg.windows.tolerance)
    if not sel:
        raise RuntimeError("no windows could be selected from the pull trajectory")
    dropped = len(targets) - len(sel)
    if dropped:
        print(f"note: {dropped} target(s) lie outside the sampled range and were dropped")
    msg = check_half_box(max(s["target"] for s in sel), read_gro_box(cfg.system.gro),
                         cfg.pull.dim, cfg.pull.geometry)
    if msg:
        raise RuntimeError(msg)
    if (workdir(cfg) / "plan.json").exists() and not force and not dry_run:
        raise RuntimeError("window plan already exists; use --force to regenerate "
                           "(this deletes nothing but rewrites inputs)")
    nwarn = sum(s["warn"] for s in sel)
    print(f"{len(sel)} windows from {sel[0]['target']:.3f} to {sel[-1]['target']:.3f} nm"
          + (f" ({nwarn} with start-frame deviation > {cfg.windows.tolerance} nm)" if nwarn else ""))
    if dry_run:
        for s in sel:
            print(f"  d={s['target']:.3f}  <- pull frame t={s['src_time']:.1f} ps (value {s['src_value']:.3f})")
        return sel

    gmx = make_gmx(cfg)
    eq_steps = M.nsteps_for_ps(cfg.equil.time_ps, cfg.md.dt)
    prod_steps = M.nsteps_for_ps(cfg.production.time_ns * 1000.0, cfg.md.dt)
    windows = []
    for i, s in enumerate(sel):
        name = f"win_{i:03d}_d{s['target']:.3f}"
        wd = windows_dir(cfg) / name
        wd.mkdir(parents=True, exist_ok=True)
        gmx.run(["trjconv", "-s", "../../01_pull/pull.tpr", "-f", "../../01_pull/pull.xtc",
                 "-dump", f"{s['src_time']:.4f}", "-o", "conf.gro"],
                cwd=wd, name=f"windows_trjconv_{i:03d}", stdin="0\n")
        for stage, ns in ((M.EQ_STAGE, eq_steps), (M.PROD_STAGE, prod_steps)):
            opts = M.build_options(cfg, stage, nsteps=ns, target=s["target"])
            (wd / f"{stage}.mdp").write_text(
                M.render_mdp(opts, f"usgen: window {i} d={s['target']:.3f} nm ({stage})"))
        windows.append({"idx": i, "dir": name, **s})
    save_plan(cfg, {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "pull_range": [float(values.min()), float(values.max())],
        "windows": windows,
    })
    print(f"wrote {len(windows)} windows under {windows_dir(cfg)}")
    return windows


# ----------------------------------------------------------------------------- run
def run_window(cfg, idx: int, dry_run=False, env=None, ntomp_default=None):
    plan = load_plan(cfg)
    w = plan["windows"][idx]
    d = win_dir(cfg, w)
    gmx = make_gmx(cfg, dry_run)
    tag = f"win{idx:03d}"
    fail = d / "FAILED"
    if fail.exists() and not dry_run:
        fail.unlink()
    mdrun = _mdrun_args(cfg, ntomp_default)
    try:
        if dry_run or not (d / "eq.gro").exists():
            if dry_run or not (d / "eq.tpr").exists():
                _grompp(cfg, gmx, d, f"{tag}_eq_grompp", "eq.mdp", "conf.gro", "eq.tpr", "eq_out.mdp")
            a = ["mdrun", "-deffnm", "eq", "-px", "eq_pullx.xvg", "-pf", "eq_pullf.xvg"] + mdrun
            if (d / "eq.cpt").exists() and not dry_run:
                a += ["-cpi", "eq.cpt"]
            gmx.run(a, cwd=d, name=f"{tag}_eq_mdrun", env=env)
        if dry_run or not (d / "prod.gro").exists():
            if dry_run or not (d / "prod.tpr").exists():
                _grompp(cfg, gmx, d, f"{tag}_prod_grompp", "prod.mdp", "eq.gro", "prod.tpr", "prod_out.mdp")
            a = ["mdrun", "-deffnm", "prod", "-px", "prod_pullx.xvg", "-pf", "prod_pullf.xvg"] + mdrun
            if (d / "prod.cpt").exists() and not dry_run:
                a += ["-cpi", "prod.cpt"]
            gmx.run(a, cwd=d, name=f"{tag}_prod_mdrun", env=env)
    except (GmxError, OSError) as e:
        if not dry_run:
            fail.write_text(str(e))
        raise


def run_local(cfg, indices, dry_run=False):
    n = int(cfg.run.max_parallel)
    slots: queue.Queue = queue.Queue()
    for s in range(n):
        slots.put(s)
    gpus = list(cfg.run.gpu_ids or [])
    ntomp_default = max(1, (os.cpu_count() or 1) // n) if n > 1 else None

    def work(i):
        slot = slots.get()
        try:
            env = os.environ.copy()
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = str(gpus[slot % len(gpus)])
            run_window(cfg, i, dry_run=dry_run, env=env, ntomp_default=ntomp_default)
            print(f"window {i:3d}: done")
            return i, None
        except Exception as e:  # keep other windows going
            print(f"window {i:3d}: FAILED - {str(e).splitlines()[0]}")
            return i, str(e)
        finally:
            slots.put(slot)

    with ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(work, indices))
    failed = [i for i, err in results if err]
    if failed:
        raise RuntimeError(f"{len(failed)} window(s) failed: {failed}. Fix and re-run 'usgen run' to resume.")


def pending_windows(cfg, only=None) -> list[int]:
    plan = load_plan(cfg)
    out = []
    for w in plan["windows"]:
        if only is not None and w["idx"] not in only:
            continue
        if window_status(cfg, w)["status"] != "done":
            out.append(w["idx"])
    return out


def parse_index_spec(spec: str | None):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out
