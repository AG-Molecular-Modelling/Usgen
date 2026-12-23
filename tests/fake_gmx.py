#!/usr/bin/env python3
"""Minimal stand-in for `gmx` used to test usgen's orchestration without GROMACS.

Implements just enough of grompp / mdrun / trjconv / wham: it records the mdp in the .tpr,
synthesises pullx.xvg files and writes plausible outputs. It does NOT do physics.
"""
import json
import os
import random
import zlib
import sys
from pathlib import Path

import numpy as np

args = sys.argv[1:]
cmd = args[0] if args else ""


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


def parse_mdp(text):
    out = {}
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def write_xvg(path, rows, title="fake"):
    with open(path, "w") as fh:
        fh.write(f"# fake\n@    title \"{title}\"\n")
        for r in rows:
            fh.write(" ".join(f"{v:.6f}" for v in r) + "\n")


if cmd == "grompp":
    for need in ("-f", "-c", "-p", "-n", "-o"):
        if opt(need) is None:
            sys.exit(f"fake grompp: missing {need}")
    for f in (opt("-f"), opt("-c"), opt("-p"), opt("-n")):
        if not Path(f).exists():
            sys.exit(f"fake grompp: file not found {f}")
    mdp = parse_mdp(Path(opt("-f")).read_text())
    Path(opt("-o")).write_text(json.dumps(mdp))

elif cmd == "mdrun":
    deffnm = opt("-deffnm", "md")
    tpr = Path(opt("-s", f"{deffnm}.tpr"))
    if os.environ.get("FAKE_FAIL") and deffnm == os.environ["FAKE_FAIL"] and not Path("RETRY_OK").exists():
        Path("RETRY_OK").write_text("x")
        sys.exit("fake mdrun: simulated crash")
    mdp = json.loads(tpr.read_text())
    nsteps, dt = int(mdp["nsteps"]), float(mdp["dt"])
    nst = int(mdp["pull-nstxout"])
    rate = float(mdp["pull-coord1-rate"])
    init = float(mdp["pull-coord1-init"])
    d0 = float(os.environ.get("FAKE_D0", "0.4"))
    rng = random.Random(zlib.crc32(str(tpr.resolve()).encode()))
    times = [i * nst * dt for i in range(nsteps // nst + 1)]
    if rate != 0:
        vals = [d0 + rate * t for t in times]
    else:
        vals = [rng.gauss(init, 0.05) for t in times]
    write_xvg(opt("-px", f"{deffnm}_pullx.xvg"), list(zip(times, vals)))
    write_xvg(opt("-pf", f"{deffnm}_pullf.xvg"), [(t, 0.0) for t in times])
    Path(f"{deffnm}.xtc").write_text(json.dumps(times))
    Path(f"{deffnm}.cpt").write_text("cpt")
    Path(f"{deffnm}.gro").write_text("fake\n 1\n    1SOL     OW    1   0.000   0.000   0.000\n   6.0   6.0   6.0\n")

elif cmd == "trjconv":
    sys.stdin.read()
    t = float(opt("-dump"))
    times = json.loads(Path(opt("-f")).read_text())
    assert any(abs(x - t) < 1e-3 for x in times), f"dump time {t} not in trajectory"
    Path(opt("-o")).write_text(f"fake t={t}\n 1\n    1SOL     OW    1   0.000   0.000   0.000\n   6.0   6.0   6.0\n")

elif cmd == "wham":
    tprs = Path(opt("-it")).read_text().split()
    pulls = Path(opt("-ix") or opt("-if")).read_text().split()
    assert len(tprs) == len(pulls) and all(Path(p).exists() for p in tprs + pulls), "bad file lists"
    b = float(opt("-b", 0))
    e = float(opt("-e", 1e18))
    nb = int(opt("-bins", 100))
    kT = 0.008314 * float(opt("-temp", 300))
    data = []
    for p in pulls:
        a = np.loadtxt(p, comments=("#", "@"))
        a = a[(a[:, 0] >= b) & (a[:, 0] <= e)]
        data.append(a[:, 1])
    lo, hi = min(d.min() for d in data), max(d.max() for d in data)
    edges = np.linspace(lo, hi, nb + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    H = np.array([np.histogram(d, edges)[0] for d in data]).T
    tot = H.sum(axis=1).astype(float)
    tot[tot == 0] = 1
    y = -kT * np.log(tot / tot.max())
    write_xvg(opt("-o"), list(zip(x, y)))
    write_xvg(opt("-hist"), [[x[i], *H[i]] for i in range(nb)])
    if opt("-bsres"):
        write_xvg(opt("-bsres"), [[x[i], y[i], 0.1] for i in range(nb)])
        write_xvg(opt("-bsprof"), [[x[i], y[i]] for i in range(nb)])
else:
    sys.exit(f"fake gmx: unsupported command {cmd}")
