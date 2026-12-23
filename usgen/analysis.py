"""WHAM analysis, histogram-overlap check, block convergence and plots."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .gmxio import last_xvg_time, parse_xvg
from .layout import analysis_dir, load_plan, win_dir
from .stages import make_gmx


def overlap_coefficients(hist: np.ndarray) -> np.ndarray:
    """hist: (nbins, nwin). Overlap of normalised histograms of adjacent windows."""
    h = hist.astype(float)
    s = h.sum(axis=0)
    s[s == 0] = 1.0
    h = h / s
    return np.minimum(h[:, :-1], h[:, 1:]).sum(axis=0)


def shift_profile(x: np.ndarray, y: np.ndarray, mode: str, frac: float = 0.05) -> np.ndarray:
    if mode == "none":
        return y
    if mode == "min":
        return y - np.nanmin(y)
    span = x.max() - x.min()
    if mode == "end":
        mask = x >= x.max() - frac * span
    else:
        mask = x <= x.min() + frac * span
    return y - np.nanmean(y[mask])


def resolve_time_range(cfg, last_times, begin_ps=None, end_ps=None):
    """Simulation-time window (ps) handed to gmx wham as -b / -e.

    Priority: explicit arguments (command line) > analysis.begin_ps/end_ps > analysis.skip_ps /
    automatic end. The automatic end is the latest time that every window has reached, so all
    windows contribute the same amount of sampling.
    """
    a = cfg.analysis
    if begin_ps is not None:
        begin = float(begin_ps)
    elif a.begin_ps is not None:
        begin = float(a.begin_ps)
    else:
        begin = float(a.skip_ps)
    end = end_ps if end_ps is not None else a.end_ps
    avail = min(last_times) if last_times else None
    if end is None:
        end = avail if avail is not None else cfg.production.time_ns * 1000.0
    else:
        end = float(end)
        if avail is not None and end > avail + 1e-6:
            print(f"warning: end time {end:g} ps is beyond the shortest window ({avail:g} ps); "
                  "windows with less data contribute only what they have")
    if begin < 0 or end <= begin:
        raise RuntimeError(f"invalid WHAM time range: begin {begin:g} ps, end {end:g} ps")
    return begin, end


def _wham_args(cfg, force: bool) -> list[str]:
    a = cfg.analysis
    return ["wham", "-it", "tpr-files.dat", "-if" if force else "-ix",
            "pullf-files.dat" if force else "pullx-files.dat",
            "-unit", a.unit, "-temp", cfg.md.temperature, "-bins", a.bins]


def analyze(cfg, dry_run=False, partial=False, begin_ps=None, end_ps=None):
    plan = load_plan(cfg)
    ws = []
    for w in plan["windows"]:
        d = win_dir(cfg, w)
        have = (d / "prod.gro").exists() or (partial and (d / "prod_pullx.xvg").exists())
        if have or dry_run:
            ws.append(w)
        else:
            print(f"note: window {w['idx']} (d={w['target']:.3f}) is not finished, skipping")
    if len(ws) < 3 and not dry_run:
        raise RuntimeError(f"need at least 3 finished windows for WHAM, have {len(ws)}")
    ws.sort(key=lambda w: w["target"])

    adir = analysis_dir(cfg)
    adir.mkdir(parents=True, exist_ok=True)
    kind = "prod_pullf.xvg" if cfg.analysis.use_force else "prod_pullx.xvg"
    rel = lambda p: os.path.relpath(p, adir)
    (adir / "tpr-files.dat").write_text("\n".join(rel(win_dir(cfg, w) / "prod.tpr") for w in ws) + "\n")
    (adir / "pullx-files.dat").write_text("\n".join(rel(win_dir(cfg, w) / "prod_pullx.xvg") for w in ws) + "\n")
    (adir / "pullf-files.dat").write_text("\n".join(rel(win_dir(cfg, w) / "prod_pullf.xvg") for w in ws) + "\n")

    lasts = [t for t in (last_xvg_time(win_dir(cfg, w) / "prod_pullx.xvg") for w in ws) if t is not None]
    begin, end = resolve_time_range(cfg, lasts, begin_ps, end_ps)
    print(f"WHAM time range: {begin:g} - {end:g} ps ({(end - begin) / 1000:g} ns per window)")

    gmx = make_gmx(cfg, dry_run)
    base = _wham_args(cfg, bool(cfg.analysis.use_force))
    full = base + ["-o", "profile.xvg", "-hist", "histo.xvg", "-b", f"{begin:g}", "-e", f"{end:g}"]
    if int(cfg.analysis.bootstrap) > 0:
        full += ["-bsres", "bsResult.xvg", "-bsprof", "bsProfs.xvg", "-nBootstrap", cfg.analysis.bootstrap]
    if cfg.analysis.zprof0 is not None:
        full += ["-zprof0", cfg.analysis.zprof0]
    print("  " + " ".join(gmx.exe + [str(x) for x in full]))
    gmx.run(full, cwd=adir, name="wham_full")

    nblk = int(cfg.analysis.convergence_blocks)
    blocks = []
    if nblk > 1:
        edges = np.linspace(begin, end, nblk + 1)
        for k in range(nblk):
            args = base + ["-o", f"profile_blk{k}.xvg", "-hist", f"histo_blk{k}.xvg",
                           "-b", f"{edges[k]:g}", "-e", f"{edges[k + 1]:g}"]
            gmx.run(args, cwd=adir, name=f"wham_block{k}")
            blocks.append((edges[k], edges[k + 1]))
    if dry_run:
        return None
    return _postprocess(cfg, adir, ws, blocks)


def _postprocess(cfg, adir: Path, ws, blocks):
    a = cfg.analysis
    prof = parse_xvg(adir / "profile.xvg")
    x, y = prof[:, 0], prof[:, 1]
    y = shift_profile(x, y, a.zero)
    err = None
    bs = adir / "bsResult.xvg"
    if bs.exists():
        arr = parse_xvg(bs)
        if arr.shape[1] >= 3 and len(arr) == len(x):
            err = arr[:, 2]
    with open(adir / "pmf.csv", "w") as fh:
        fh.write(f"x_nm,pmf_{a.unit},err_{a.unit}\n")
        for i in range(len(x)):
            fh.write(f"{x[i]:.5f},{y[i]:.5f},{'' if err is None else f'{err[i]:.5f}'}\n")

    # histogram overlap
    hist = parse_xvg(adir / "histo.xvg")
    hx, H = hist[:, 0], hist[:, 1:]
    ovl = overlap_coefficients(H) if H.shape[1] > 1 else np.array([])
    bad = []
    with open(adir / "overlap.csv", "w") as fh:
        fh.write("window_a,window_b,d_a_nm,d_b_nm,overlap\n")
        for i, o in enumerate(ovl):
            fh.write(f"{ws[i]['idx']},{ws[i + 1]['idx']},{ws[i]['target']:.3f},{ws[i + 1]['target']:.3f},{o:.4f}\n")
            if o < a.overlap_warn:
                bad.append((ws[i], ws[i + 1], o))

    # convergence
    conv = []
    if blocks:
        cols = [y]
        for k in range(len(blocks)):
            pb = parse_xvg(adir / f"profile_blk{k}.xvg")
            yb = shift_profile(pb[:, 0], pb[:, 1], a.zero)
            yb = np.interp(x, pb[:, 0], yb)
            cols.append(yb)
            d = yb - y
            conv.append((k, float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d)))))
        with open(adir / "convergence.csv", "w") as fh:
            fh.write("x_nm,full," + ",".join(f"block{k}" for k in range(len(blocks))) + "\n")
            for i in range(len(x)):
                fh.write(f"{x[i]:.5f}," + ",".join(f"{c[i]:.5f}" for c in cols) + "\n")

    _plots(adir, x, y, err, hx, H, a.unit, conv and np.array(cols))
    _report(cfg, x, y, err, ovl, bad, conv, blocks)
    return {"pmf": (x, y, err), "overlap": ovl, "bad_overlap": bad, "convergence": conv}


def _plots(adir, x, y, err, hx, H, unit, cols):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("note: matplotlib not installed, skipping plots")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    if cols is not None and len(cols) > 1:
        for k in range(1, len(cols)):
            ax.plot(x, cols[k], lw=0.8, alpha=0.6, label=f"block {k - 1}")
    ax.plot(x, y, "k", lw=1.8, label="full")
    if err is not None:
        ax.fill_between(x, y - err, y + err, color="k", alpha=0.2)
    ax.set_xlabel("pull coordinate (nm)")
    ax.set_ylabel(f"PMF ({unit}/mol)" if unit != "kT" else "PMF (kT)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(adir / "pmf.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    for j in range(H.shape[1]):
        ax.plot(hx, H[:, j], lw=0.8)
    ax.set_xlabel("pull coordinate (nm)")
    ax.set_ylabel("counts")
    fig.tight_layout()
    fig.savefig(adir / "histograms.png", dpi=200)
    plt.close(fig)


def _report(cfg, x, y, err, ovl, bad, conv, blocks):
    a = cfg.analysis
    imin = int(np.argmin(y))
    print(f"\nPMF written to {analysis_dir(cfg) / 'pmf.csv'}")
    print(f"  minimum {y[imin]:.2f} {a.unit}/mol at x = {x[imin]:.3f} nm; "
          f"x range {x.min():.2f}-{x.max():.2f} nm; PMF({x[-1]:.2f}) = {y[-1]:.2f}")
    if err is not None:
        print(f"  bootstrap error: mean {np.mean(err):.2f}, max {np.max(err):.2f} {a.unit}/mol")
    if len(ovl):
        print(f"  histogram overlap: min {ovl.min():.3f}, median {np.median(ovl):.3f}")
    for wa, wb, o in bad:
        print(f"  WARNING: poor overlap {o:.3f} between d={wa['target']:.3f} and d={wb['target']:.3f} nm "
              f"-> add windows in this gap (windows.refine) or lower pull.k")
    for k, rms, mx in conv:
        t0, t1 = blocks[k]
        print(f"  block {k} ({t0:.0f}-{t1:.0f} ps) vs full: rms {rms:.2f}, max {mx:.2f} {a.unit}/mol")
