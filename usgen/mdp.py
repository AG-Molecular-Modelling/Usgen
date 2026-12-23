"""Generation of .mdp files for the pull, equilibration and production stages."""
from __future__ import annotations

from pathlib import Path

PULL_STAGE = "pull"
EQ_STAGE = "eq"
PROD_STAGE = "prod"


def _norm(key: str) -> str:
    return key.strip().lower().replace("_", "-")


def _yn(b) -> str:
    return "yes" if b else "no"


def build_options(cfg, stage: str, *, nsteps: int, target: float | None = None) -> dict:
    """Return an ordered dict of mdp options for the given stage.

    stage: 'pull' (constant-velocity steered MD), 'eq' or 'prod' (static umbrella at `target`).
    """
    if stage not in (PULL_STAGE, EQ_STAGE, PROD_STAGE):
        raise ValueError(stage)
    if stage != PULL_STAGE and target is None:
        raise ValueError("target distance required for window stages")
    md, pull, grp = cfg.md, cfg.pull, cfg.groups
    o: dict = {}
    o["integrator"] = "md"
    o["dt"] = md.dt
    o["nsteps"] = int(nsteps)
    o["include"] = f"-I{Path(cfg.system.top).parent}"

    # output
    pull_nst = pull.nstout if stage == PULL_STAGE else cfg.windows.pull_nstout
    xtc_nst = pull.nstout if stage == PULL_STAGE else md.nstxout_compressed
    o["nstxout"] = 0
    o["nstvout"] = 0
    o["nstfout"] = 0
    o["nstenergy"] = md.nstenergy
    o["nstlog"] = md.nstlog
    o["nstcalcenergy"] = 100
    o["nstxout-compressed"] = xtc_nst
    o["compressed-x-grps"] = "System"

    # non-bonded
    o["cutoff-scheme"] = "Verlet"
    o["nstlist"] = 20
    o["coulombtype"] = "PME"
    o["rcoulomb"] = md.rcoulomb
    o["vdwtype"] = "Cut-off"
    o["vdw-modifier"] = "Potential-shift"
    o["rvdw"] = md.rvdw
    o["DispCorr"] = "EnerPres"

    o["constraints"] = md.constraints
    o["constraint-algorithm"] = "lincs"

    # coupling
    tc = str(md.tc_grps)
    n_tc = len(tc.split())
    tau = str(md.tau_t).split()
    if len(tau) == 1:
        tau = tau * n_tc
    o["tcoupl"] = md.thermostat
    o["tc-grps"] = tc
    o["tau-t"] = " ".join(tau)
    o["ref-t"] = " ".join([str(md.temperature)] * n_tc)
    if str(md.barostat).lower() in ("no", "none", ""):
        o["pcoupl"] = "no"
    else:
        o["pcoupl"] = md.barostat
        o["pcoupltype"] = "isotropic"
        o["tau-p"] = md.tau_p
        o["ref-p"] = md.pressure
        o["compressibility"] = md.compressibility

    # starting velocities
    if stage == PULL_STAGE:
        gen = bool(pull.gen_vel)
        o["gen-vel"] = _yn(gen)
        o["continuation"] = "no"
    elif stage == EQ_STAGE:
        gen = True  # window start frames come from an xtc: no velocities
        o["gen-vel"] = "yes"
        o["continuation"] = "no"
    else:
        gen = False
        o["gen-vel"] = "no"
        o["continuation"] = "yes"
    if gen:
        o["gen-temp"] = md.temperature
        o["gen-seed"] = -1
    o["comm-mode"] = "Linear"
    o["nstcomm"] = 100

    # pulling
    prev = bool(pull.pbc_ref_prev_step_com)
    pb_ref = -1 if prev else int(grp.pbcatom_reference)
    pb_pull = -1 if prev else int(grp.pbcatom_pulled)
    o["pull"] = "yes"
    o["pull-ngroups"] = 2
    o["pull-ncoords"] = 1
    o["pull-group1-name"] = grp.reference
    o["pull-group2-name"] = grp.pulled
    if pb_ref != 0:
        o["pull-group1-pbcatom"] = pb_ref
    if pb_pull != 0:
        o["pull-group2-pbcatom"] = pb_pull
    o["pull-pbc-ref-prev-step-com"] = _yn(prev)
    o["pull-nstxout"] = pull_nst
    o["pull-nstfout"] = pull_nst
    o["pull-coord1-type"] = "umbrella"
    o["pull-coord1-geometry"] = pull.geometry
    o["pull-coord1-groups"] = "1 2"
    o["pull-coord1-dim"] = pull.dim
    if pull.geometry.startswith("direction"):
        o["pull-coord1-vec"] = pull.vec
    o["pull-coord1-k"] = pull.k
    if stage == PULL_STAGE:
        o["pull-coord1-rate"] = pull.rate
        o["pull-coord1-start"] = "yes"
        o["pull-coord1-init"] = 0.0
    else:
        o["pull-coord1-rate"] = 0.0
        o["pull-coord1-start"] = "no"
        o["pull-coord1-init"] = round(float(target), 5)

    for k, v in (md.extra_mdp or {}).items():
        o[_norm(k)] = v
    return _dedupe(o)


def _dedupe(o: dict) -> dict:
    """Merge keys that differ only by case/underscore, later (user) values win."""
    out: dict = {}
    seen: dict = {}
    for k, v in o.items():
        n = _norm(k)
        if n in seen:
            out[seen[n]] = v
        else:
            seen[n] = k
            out[k] = v
    return out


def render_mdp(options: dict, header: str = "") -> str:
    width = max(len(k) for k in options) + 1
    lines = []
    if header:
        lines += [f"; {h}" for h in header.splitlines()]
    for k, v in options.items():
        lines.append(f"{k:<{width}}= {v}")
    return "\n".join(lines) + "\n"


def parse_mdp(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[_norm(k)] = v.strip()
    return out


def nsteps_for_ps(time_ps: float, dt: float) -> int:
    return max(1, int(round(time_ps / dt)))
