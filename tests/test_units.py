import numpy as np
import pytest

from usgen import mdp as M
from usgen.analysis import overlap_coefficients, shift_profile
from usgen.config import ConfigError, load_config
from usgen.slurm import compress_ranges
from usgen.stages import parse_index_spec
from usgen.windows import build_targets, check_half_box, default_range, select_frames


def test_build_targets_uniform():
    t = build_targets(0.4, 1.0, 0.1)
    assert t == pytest.approx([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


def test_build_targets_refine_replaces_interior():
    t = build_targets(0.4, 1.0, 0.1, refine=[[0.4, 0.6, 0.05]])
    assert t == pytest.approx([0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0])


def test_build_targets_empty_range():
    with pytest.raises(ValueError):
        build_targets(1.0, 0.5, 0.1)


def test_select_frames_nearest_and_flags():
    t = np.arange(0, 100.0)
    v = 0.4 + 0.01 * t
    sel = select_frames(t, v, [0.4, 0.75, 1.39, 3.0], tolerance=0.02)
    assert [s["target"] for s in sel] == [0.4, 0.75, 1.39]      # 3.0 outside range, dropped
    assert sel[1]["frame"] == 35 and not sel[1]["warn"]
    sel = select_frames([0, 1, 2], [0.4, 0.5, 0.9], [0.7], tolerance=0.05)
    assert sel[0]["warn"]                                        # gap in pulled coordinate


def test_default_range_rounding():
    lo, hi = default_range([0.4012, 1.2, 2.3987])
    assert (lo, hi) == (0.41, 2.39)


def test_half_box_check():
    assert check_half_box(2.4, [6, 6, 6], "Y Y Y", "distance") is None
    assert "half the box" in check_half_box(3.0, [6, 6, 6], "Y Y Y", "distance")
    assert check_half_box(5.0, [6, 6, 6], "N N Y", "direction") is None


def test_ranges_helpers():
    assert compress_ranges([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"
    assert parse_index_spec("0,3,5-7") == {0, 3, 5, 6, 7}
    assert parse_index_spec(None) is None


def test_overlap_and_shift():
    x = np.linspace(0, 1, 100)
    a = np.exp(-((x - 0.4) / 0.1) ** 2)
    b = np.exp(-((x - 0.45) / 0.1) ** 2)
    c = np.exp(-((x - 0.95) / 0.02) ** 2)
    o = overlap_coefficients(np.array([a, b, c]).T)
    assert o[0] > 0.6 and o[1] < 0.01
    y = np.linspace(5, 1, 100)
    assert shift_profile(x, y, "end")[-1] == pytest.approx(0, abs=0.1)
    assert shift_profile(x, y, "min").min() == 0


def test_mdp_pull_and_window(project):
    _, path = project
    cfg = load_config(path)
    p = M.parse_mdp(M.render_mdp(M.build_options(cfg, "pull", nsteps=1000)))
    assert p["pull-coord1-rate"] == "0.01" and p["pull-coord1-start"] == "yes"
    assert p["pull-group1-name"] == "Protein" and p["pull-group2-name"] == "LIG"
    w = M.parse_mdp(M.render_mdp(M.build_options(cfg, "prod", nsteps=1000, target=1.23456789)))
    assert w["pull-coord1-rate"] == "0.0" and w["pull-coord1-init"] == "1.23457"
    assert w["continuation"] == "yes" and w["gen-vel"] == "no"
    e = M.parse_mdp(M.render_mdp(M.build_options(cfg, "eq", nsteps=10, target=1.0)))
    assert e["gen-vel"] == "yes" and e["continuation"] == "no"


def test_extra_mdp_overrides_and_pbc_prev(project, tmp_path):
    base, path = project
    import yaml
    d = yaml.safe_load(path.read_text())
    d["md"] = {"extra_mdp": {"vdw_modifier": "Force-switch", "rvdw-switch": 0.9}}
    d["pull"]["pbc_ref_prev_step_com"] = True
    path.write_text(yaml.safe_dump(d))
    cfg = load_config(path)
    o = M.build_options(cfg, "prod", nsteps=10, target=1.0)
    p = M.parse_mdp(M.render_mdp(o))
    assert p["vdw-modifier"] == "Force-switch" and p["rvdw-switch"] == "0.9"
    assert p["pull-group1-pbcatom"] == "-1"
    assert sum(1 for k in o if k.lower().replace("_", "-") == "vdw-modifier") == 1


def test_config_validation(project):
    base, path = project
    import yaml
    d = yaml.safe_load(path.read_text())
    d["groups"]["pulled"] = "NOPE"
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError, match="not found"):
        load_config(path)
    d["groups"]["pulled"] = "LIG"
    d["pull"]["geometry"] = "direction"
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError, match="vec"):
        load_config(path)


def test_time_range_resolution(project):
    import yaml
    from usgen.analysis import resolve_time_range
    base, path = project
    cfg = load_config(path)
    # nothing set: begin 0, end = shortest window
    assert resolve_time_range(cfg, [10000.0, 9000.0]) == (0.0, 9000.0)
    # old skip_ps still works as begin
    cfg.analysis["skip_ps"] = 2000
    assert resolve_time_range(cfg, [10000.0]) == (2000.0, 10000.0)
    # begin_ps/end_ps in config beat skip_ps; command-line values beat config
    cfg.analysis["begin_ps"], cfg.analysis["end_ps"] = 1000, 8000
    assert resolve_time_range(cfg, [10000.0]) == (1000.0, 8000.0)
    assert resolve_time_range(cfg, [10000.0], begin_ps=3000, end_ps=6000) == (3000.0, 6000.0)
    with pytest.raises(RuntimeError, match="invalid"):
        resolve_time_range(cfg, [10000.0], begin_ps=9000, end_ps=6000)
    # config validation
    d = yaml.safe_load(path.read_text())
    d["analysis"].update({"begin_ps": 5000, "end_ps": 4000})
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError, match="end_ps"):
        load_config(path)
