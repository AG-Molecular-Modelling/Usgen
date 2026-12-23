import json
import os

import numpy as np
import pytest

from usgen.cli import main
from usgen.layout import load_plan, window_status
from usgen.config import load_config


def test_full_pipeline_local(project, capsys):
    base, path = project
    c = ["-c", str(path)]
    assert main(["pull"] + c) == 0
    assert main(["windows"] + c) == 0
    plan = json.loads((base / "run" / "plan.json").read_text())
    assert len(plan["windows"]) == 11                      # 0.40 .. 1.40 nm
    assert not any(w["warn"] for w in plan["windows"])
    assert main(["windows"] + c) == 1                      # refuses to overwrite a plan
    assert main(["status"] + c) == 0
    assert main(["run"] + c) == 0
    cfg = load_config(path)
    assert all(window_status(cfg, w)["status"] == "done" for w in plan["windows"])
    assert main(["run"] + c) == 0                          # idempotent: nothing left
    assert "nothing to run" in capsys.readouterr().out
    assert main(["analyze"] + c) == 0
    adir = base / "run" / "03_analysis"
    for f in ("pmf.csv", "overlap.csv", "convergence.csv", "pmf.png", "histograms.png"):
        assert (adir / f).exists(), f
    ov = np.loadtxt(adir / "overlap.csv", delimiter=",", skiprows=1)[:, 4]
    assert len(ov) == 10 and ov.min() > 0.1
    pmf = np.loadtxt(adir / "pmf.csv", delimiter=",", skiprows=1, usecols=(0, 1))
    assert pmf.shape[1] == 2 and abs(pmf[-1, 1]) < 5


def test_window_inputs(project):
    base, path = project
    assert main(["pull", "-c", str(path)]) == 0
    assert main(["windows", "-c", str(path)]) == 0
    w = sorted((base / "run" / "02_windows").iterdir())[0]
    assert (w / "conf.gro").exists()
    eq = (w / "eq.mdp").read_text()
    assert "pull-coord1-init" in eq and "pull-coord1-rate" in eq
    assert "-I" + str(base) in eq


def test_resume_after_failure(project, monkeypatch, capsys):
    base, path = project
    c = ["-c", str(path)]
    main(["pull"] + c); main(["windows"] + c)
    monkeypatch.setenv("FAKE_FAIL", "prod")
    monkeypatch.chdir(base)
    # RETRY_OK is written in the cwd of the failing mdrun -> the window directory
    rc = main(["run", "--windows", "0"] + c)
    assert rc == 1
    cfg = load_config(path)
    w0 = load_plan(cfg)["windows"][0]
    assert window_status(cfg, w0)["status"] == "failed"
    rc = main(["run", "--windows", "0"] + c)
    assert rc == 0
    assert window_status(cfg, w0)["status"] == "done"


def test_dry_run_prints_commands(project, capsys):
    base, path = project
    c = ["-c", str(path)]
    assert main(["pull", "--dry-run"] + c) == 0
    out = capsys.readouterr().out
    assert "grompp" in out and "mdrun" in out and not (base / "run" / "01_pull" / "pull.tpr").exists()


def test_slurm_scripts(project, capsys):
    base, path = project
    c = ["-c", str(path)]
    main(["pull"] + c); main(["windows"] + c)
    assert main(["run", "--backend", "slurm", "--then-analyze"] + c) == 0
    s = (base / "run" / "us_win.sbatch").read_text()
    assert "--array=0-10%4" in s and "--partition=gpu" in s and "module load gromacs/2024" in s
    assert "run-window" in s and "$SLURM_ARRAY_TASK_ID" in s
    assert (base / "run" / "us_analyze.sbatch").exists()


def test_missing_pull_is_clean_error(project, capsys):
    base, path = project
    assert main(["windows", "-c", str(path)]) == 1
    assert "usgen pull" in capsys.readouterr().err


def _wham_commands(base):
    log = (base / "run" / "logs" / "wham_full.log").read_text()
    return [l for l in log.splitlines() if l.startswith("$")]


def test_wham_time_range(project, capsys):
    base, path = project
    c = ["-c", str(path)]
    main(["pull"] + c); main(["windows"] + c); main(["run"] + c)
    capsys.readouterr()
    # default: whole production run (0 ... last time of the windows, 20 ps here)
    assert main(["analyze"] + c) == 0
    assert "WHAM time range: 0 - 20 ps" in capsys.readouterr().out
    cmd = _wham_commands(base)[-1]
    assert " -b 0 -e 20" in cmd
    # explicit time range from the command line is passed to gmx wham and used by the blocks
    (base / "run" / "logs" / "wham_full.log").unlink()
    assert main(["analyze", "--begin-ps", "5", "--end-ps", "15"] + c) == 0
    assert "WHAM time range: 5 - 15 ps" in capsys.readouterr().out
    assert " -b 5 -e 15" in _wham_commands(base)[-1]
    blk = (base / "run" / "logs" / "wham_block0.log").read_text().splitlines()[-1]
    assert " -b 5 -e 10" in blk
    # same thing from the config file
    import yaml
    d = yaml.safe_load(path.read_text())
    d["analysis"].update({"begin_ps": 2, "end_ps": 12})
    path.write_text(yaml.safe_dump(d))
    (base / "run" / "logs" / "wham_full.log").unlink()
    assert main(["analyze"] + c) == 0
    assert " -b 2 -e 12" in _wham_commands(base)[-1]
