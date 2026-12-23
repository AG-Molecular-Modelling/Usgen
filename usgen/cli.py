"""Command line interface."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import EXAMPLE_YAML, ConfigError, load_config


def _cfg(args):
    return load_config(args.config)


def _backend(args, cfg):
    return args.backend or cfg.run.backend


def cmd_init(args):
    out = Path(args.output)
    if out.exists() and not args.force:
        raise RuntimeError(f"{out} exists (use --force)")
    out.write_text(EXAMPLE_YAML)
    print(f"wrote example config to {out}")


def _slurm_dispatch(cfg, args, name, command, array=None, dependency=None):
    from . import slurm
    script = slurm.write_script(cfg, name, command, array=array)
    print(f"wrote {script}")
    if args.submit and not args.dry_run:
        jid = slurm.submit(script, dependency)
        print(f"submitted job {jid}")
        return jid
    print(f"not submitted (add --submit); e.g.  sbatch {script}")
    return None


def cmd_pull(args):
    from . import stages
    cfg = _cfg(args)
    if _backend(args, cfg) == "slurm":
        _slurm_dispatch(cfg, args, "us_pull",
                        f"{cfg.slurm.python} -m usgen pull -c {cfg._cfg_path} --backend local")
        return
    stages.run_pull(cfg, dry_run=args.dry_run, force=args.force)


def cmd_windows(args):
    from . import stages
    stages.make_windows(_cfg(args), dry_run=args.dry_run, force=args.force)


def cmd_run(args):
    from . import stages
    cfg = _cfg(args)
    only = stages.parse_index_spec(args.windows)
    idx = stages.pending_windows(cfg, only)
    if not idx:
        print("nothing to run: all selected windows are done")
        return
    print(f"{len(idx)} window(s) to run: {idx}")
    if _backend(args, cfg) == "slurm":
        jid = _slurm_dispatch(
            cfg, args, "us_win",
            f"{cfg.slurm.python} -m usgen run-window -c {cfg._cfg_path} -i $SLURM_ARRAY_TASK_ID",
            array=idx)
        if args.then_analyze:
            _slurm_dispatch(cfg, args, "us_analyze",
                            f"{cfg.slurm.python} -m usgen analyze -c {cfg._cfg_path}", dependency=jid)
        return
    stages.run_local(cfg, idx, dry_run=args.dry_run)


def cmd_run_window(args):
    from . import stages
    stages.run_window(_cfg(args), args.index, dry_run=args.dry_run)


def cmd_analyze(args):
    from . import analysis
    analysis.analyze(_cfg(args), dry_run=args.dry_run, partial=args.partial,
                     begin_ps=args.begin_ps, end_ps=args.end_ps)


def cmd_status(args):
    from .layout import load_plan, window_status
    cfg = _cfg(args)
    plan = load_plan(cfg)
    counts: dict = {}
    print(f"{'idx':>4} {'d (nm)':>8}  {'status':<14} progress")
    for w in plan["windows"]:
        st = window_status(cfg, w)
        counts[st["status"]] = counts.get(st["status"], 0) + 1
        prog = f"{st['progress'] * 100:5.1f}%" if st["progress"] is not None else ""
        flag = "  (start frame off target)" if w.get("warn") else ""
        print(f"{w['idx']:>4} {w['target']:>8.3f}  {st['status']:<14} {prog}{flag}")
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


def cmd_all(args):
    from . import analysis, stages
    cfg = _cfg(args)
    stages.run_pull(cfg, dry_run=args.dry_run)
    if args.dry_run:
        print("(dry run: later stages need the pull output; run them individually)")
        return
    stages.make_windows(cfg, force=True)
    stages.run_local(cfg, stages.pending_windows(cfg))
    analysis.analyze(cfg)


def build_parser():
    p = argparse.ArgumentParser(prog="usgen", description="Automated GROMACS umbrella sampling.")
    p.add_argument("--version", action="version", version=f"usgen {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, dry=True):
        sp.add_argument("-c", "--config", default="us.yaml", help="YAML config (default: us.yaml)")
        if dry:
            sp.add_argument("--dry-run", action="store_true", help="print commands without running them")

    sp = sub.add_parser("init", help="write an example config")
    sp.add_argument("-o", "--output", default="us.yaml")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("pull", help="stage 1: constant-velocity pulling run")
    common(sp)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--backend", choices=["local", "slurm"])
    sp.add_argument("--submit", action="store_true", help="with slurm backend: call sbatch")
    sp.set_defaults(func=cmd_pull)

    sp = sub.add_parser("windows", help="stage 2: pick frames and write window inputs")
    common(sp)
    sp.add_argument("--force", action="store_true", help="regenerate even if a plan exists")
    sp.set_defaults(func=cmd_windows)

    sp = sub.add_parser("run", help="stage 3: equilibration + production for all unfinished windows")
    common(sp)
    sp.add_argument("--backend", choices=["local", "slurm"])
    sp.add_argument("--windows", help="subset, e.g. 0,3,5-7")
    sp.add_argument("--submit", action="store_true", help="with slurm backend: call sbatch")
    sp.add_argument("--then-analyze", action="store_true", help="slurm: chain an analysis job")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("run-window", help="run one window (used by SLURM array jobs)")
    common(sp)
    sp.add_argument("-i", "--index", type=int, required=True)
    sp.set_defaults(func=cmd_run_window)

    sp = sub.add_parser("analyze", help="stage 4: WHAM, overlap check, convergence")
    common(sp)
    sp.add_argument("--partial", action="store_true", help="include unfinished windows")
    sp.add_argument("--begin-ps", type=float, help="first simulation time (ps) for WHAM, like gmx wham -b")
    sp.add_argument("--end-ps", type=float, help="last simulation time (ps) for WHAM, like gmx wham -e")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("status", help="show per-window progress")
    common(sp, dry=False)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("all", help="pull -> windows -> run (local) -> analyze")
    common(sp)
    sp.set_defaults(func=cmd_all)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ConfigError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
