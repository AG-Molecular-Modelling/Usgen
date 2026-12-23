"""Configuration defaults, loading and validation."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .gmxio import read_gro_box, read_ndx_groups


class ConfigError(ValueError):
    pass


class AttrDict(dict):
    """dict with attribute access (read-only convenience)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    __setattr__ = dict.__setitem__


def _wrap(o):
    if isinstance(o, dict):
        return AttrDict({k: _wrap(v) for k, v in o.items()})
    return o


DEFAULTS = {
    "workdir": "us_run",
    "system": {"gro": None, "top": None, "ndx": None},
    "groups": {
        "reference": None,      # index group name for pull group 1
        "pulled": None,         # index group name for pull group 2
        "pbcatom_reference": 0, # 0 = GROMACS default (middle atom by number)
        "pbcatom_pulled": 0,
    },
    "pull": {
        "geometry": "distance",  # distance | direction | direction-periodic
        "dim": "Y Y Y",
        "vec": None,             # required for direction*, e.g. "0 0 1"
        "k": 1000.0,             # kJ mol^-1 nm^-2
        "rate": 0.01,            # nm/ps (sign = direction of motion)
        "length": 2.0,           # nm to travel from the starting value
        "nstout": 500,           # steps between pull output / xtc frames in the pull run
        "pbc_ref_prev_step_com": False,
        "gen_vel": True,         # generate velocities at start of the pull run
    },
    "md": {
        "dt": 0.002,
        "temperature": 300.0,
        "pressure": 1.0,
        "thermostat": "V-rescale",
        "barostat": "C-rescale",     # use "no" for NVT; "Parrinello-Rahman" also fine
        "tc_grps": "System",
        "tau_t": "1.0",
        "tau_p": 5.0,
        "compressibility": 4.5e-5,
        "constraints": "h-bonds",
        "rcoulomb": 1.0,
        "rvdw": 1.0,
        "nstenergy": 5000,
        "nstlog": 5000,
        "nstxout_compressed": 5000,  # window runs
        # raw mdp overrides applied last to every stage (force-field specific settings go here)
        "extra_mdp": {},
    },
    "windows": {
        "spacing": 0.1,          # nm
        "min": None,             # default: min of the pulled coordinate, rounded up to 0.01
        "max": None,             # default: max of the pulled coordinate, rounded down to 0.01
        "refine": [],            # list of [lo, hi, spacing] overriding the base spacing
        "tolerance": 0.05,       # warn if nearest pull frame is further than this from a target (nm)
        "pull_nstout": 100,      # steps between pullx/pullf output in window runs
    },
    "equil": {"time_ps": 500.0},
    "production": {"time_ns": 20.0},
    "run": {
        "backend": "local",      # local | slurm
        "gmx": "gmx",            # e.g. "gmx_mpi" or "apptainer exec gmx.sif gmx"
        "max_parallel": 1,       # concurrent windows (local backend)
        "gpu_ids": [],           # e.g. [0, 1]; windows are assigned round-robin
        "ntomp": None,
        "mdrun_extra": "",       # e.g. "-nb gpu -pme gpu -bonded gpu -update gpu"
        "grompp_extra": "",      # e.g. "-maxwarn 1"
    },
    "slurm": {
        "partition": None,
        "account": None,
        "time": "48:00:00",
        "cpus_per_task": 8,
        "gpus": 1,
        "gres": None,            # raw override, e.g. "gpu:a100:1"
        "max_parallel": 10,      # array throttle (%N)
        "modules": [],
        "setup_commands": [],    # e.g. ["source /opt/gromacs/bin/GMXRC"]
        "python": "python3",
        "extra_sbatch": [],
    },
    "analysis": {
        "unit": "kJ",            # kJ | kCal | kT
        "bins": 200,
        "bootstrap": 50,         # number of bootstrap runs (0 = off)
        "begin_ps": None,        # first time (ps) of each production run given to gmx wham (-b)
        "end_ps": None,          # last time (ps) given to gmx wham (-e); None = longest time
                                 # reached by ALL windows
        "skip_ps": 0.0,          # older name for begin_ps, used only if begin_ps is not set
        "use_force": False,      # use pullf instead of pullx (gmx wham -if)
        "zprof0": None,
        "zero": "end",           # end | start | min | none : where the PMF is set to 0
        "overlap_warn": 0.10,
        "convergence_blocks": 4, # 0 disables
    },
}

EXAMPLE_YAML = """\
# usgen configuration - umbrella sampling with GROMACS
# Relative paths are resolved relative to this file.
workdir: us_run

system:
  gro: equilibrated.gro
  top: topol.top
  ndx: index.ndx

groups:
  reference: Protein      # pull group 1 (index group name in the ndx file)
  pulled: LIG             # pull group 2
  # pbcatom_reference: 0  # set to a global atom number for large/elongated groups
  # pbcatom_pulled: 0

pull:
  geometry: distance      # distance | direction | direction-periodic
  dim: "Y Y Y"            # for geometry distance; e.g. "N N Y" to pull only along z
  # vec: "0 0 1"          # required for direction / direction-periodic
  k: 1000                 # kJ/mol/nm^2
  rate: 0.01              # nm/ps; negative values pull the groups closer
  length: 2.0             # nm travelled from the initial value
  nstout: 500
  # pbc_ref_prev_step_com: true   # for very large groups (sets pbcatom = -1)

md:
  dt: 0.002
  temperature: 300
  pressure: 1.0
  thermostat: V-rescale
  barostat: C-rescale     # "no" for NVT
  tc_grps: System
  tau_t: "1.0"
  rcoulomb: 1.0
  rvdw: 1.0
  # Force-field specific mdp settings go here and override everything above:
  extra_mdp: {}
  #   vdw-modifier: Force-switch
  #   rvdw-switch: 0.9

windows:
  spacing: 0.1            # nm
  # min: 0.4
  # max: 2.4
  # refine:               # denser windows where the PMF changes quickly
  #   - [0.4, 0.8, 0.05]
  tolerance: 0.05

equil:
  time_ps: 500
production:
  time_ns: 20

run:
  backend: local          # local | slurm
  gmx: gmx
  max_parallel: 1
  gpu_ids: []             # e.g. [0, 1]
  # mdrun_extra: "-nb gpu -pme gpu -bonded gpu -update gpu"
  # grompp_extra: "-maxwarn 1"

slurm:
  partition: null
  account: null
  time: "48:00:00"
  cpus_per_task: 8
  gpus: 1
  max_parallel: 10
  modules: []
  setup_commands: []      # e.g. ["source /opt/gromacs/bin/GMXRC"]

analysis:
  unit: kJ
  bins: 200
  bootstrap: 50
  begin_ps: 0             # WHAM uses simulation time begin_ps ... end_ps of every window
  # end_ps: 10000         # default: longest time reached by all windows
  zero: end               # PMF = 0 at the 'end' (separated state), 'start', 'min' or 'none'
  overlap_warn: 0.10
  convergence_blocks: 4
"""


def _deep_update(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict) and base[k]:
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path) -> AttrDict:
    path = Path(path).resolve()
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    user = yaml.safe_load(path.read_text()) or {}
    return build_config(user, base_dir=path.parent, cfg_path=path)


def build_config(user: dict, base_dir, cfg_path=None) -> AttrDict:
    base_dir = Path(base_dir)
    raw = _deep_update(copy.deepcopy(DEFAULTS), user)
    for sec, val in DEFAULTS.items():
        if isinstance(val, dict) and not isinstance(raw.get(sec), dict):
            raise ConfigError(f"section '{sec}' must be a mapping")
    cfg = _wrap(raw)

    def resolve(p):
        p = Path(str(p)).expanduser()
        return str((p if p.is_absolute() else base_dir / p).resolve())

    cfg["workdir"] = resolve(cfg["workdir"])
    for key in ("gro", "top", "ndx"):
        if cfg.system[key] is None:
            raise ConfigError(f"system.{key} is required")
        cfg.system[key] = resolve(cfg.system[key])
    cfg["_cfg_path"] = str(cfg_path) if cfg_path else None
    cfg["_dir"] = str(base_dir)
    validate(cfg)
    return cfg


def validate(cfg: AttrDict, check_files: bool = True) -> None:
    for key in ("gro", "top", "ndx"):
        if check_files and not Path(cfg.system[key]).exists():
            raise ConfigError(f"system.{key} not found: {cfg.system[key]}")
    for key in ("reference", "pulled"):
        if not cfg.groups[key]:
            raise ConfigError(f"groups.{key} is required")
    if check_files:
        names = {n.lower() for n in read_ndx_groups(cfg.system.ndx)}
        for key in ("reference", "pulled"):
            if str(cfg.groups[key]).lower() not in names:
                raise ConfigError(
                    f"index group '{cfg.groups[key]}' (groups.{key}) not found in {cfg.system.ndx}")
    geom = cfg.pull.geometry
    if geom not in ("distance", "direction", "direction-periodic"):
        raise ConfigError("pull.geometry must be distance, direction or direction-periodic")
    if geom.startswith("direction") and not cfg.pull.vec:
        raise ConfigError(f"pull.vec is required for geometry '{geom}'")
    if cfg.pull.k <= 0:
        raise ConfigError("pull.k must be > 0")
    if cfg.pull.rate == 0:
        raise ConfigError("pull.rate must be non-zero")
    if cfg.pull.length <= 0:
        raise ConfigError("pull.length must be > 0")
    if cfg.windows.spacing <= 0:
        raise ConfigError("windows.spacing must be > 0")
    for r in cfg.windows.refine or []:
        if len(r) != 3 or r[2] <= 0:
            raise ConfigError("windows.refine entries must be [lo, hi, spacing] with spacing > 0")
    if cfg.md.dt <= 0 or cfg.equil.time_ps < 0 or cfg.production.time_ns <= 0:
        raise ConfigError("md.dt, equil.time_ps and production.time_ns must be positive")
    if cfg.run.backend not in ("local", "slurm"):
        raise ConfigError("run.backend must be local or slurm")
    if int(cfg.run.max_parallel) < 1:
        raise ConfigError("run.max_parallel must be >= 1")
    if cfg.analysis.unit not in ("kJ", "kCal", "kT"):
        raise ConfigError("analysis.unit must be kJ, kCal or kT")
    if cfg.analysis.zero not in ("end", "start", "min", "none"):
        raise ConfigError("analysis.zero must be end, start, min or none")
    an = cfg.analysis
    for key in ("begin_ps", "end_ps", "skip_ps"):
        if an[key] is not None and an[key] < 0:
            raise ConfigError(f"analysis.{key} must be >= 0")
    if an.end_ps is not None and an.end_ps <= (an.begin_ps if an.begin_ps is not None else an.skip_ps):
        raise ConfigError("analysis.end_ps must be larger than analysis.begin_ps")
    n_tc = len(str(cfg.md.tc_grps).split())
    n_tau = len(str(cfg.md.tau_t).split())
    if n_tau not in (1, n_tc):
        raise ConfigError("md.tau_t must have one value or one per tc_grps entry")


def box_lengths(cfg) -> list[float]:
    return read_gro_box(cfg.system.gro)
