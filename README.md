# usgen - automated GROMACS umbrella sampling

Pipeline: **pull -> windows -> equilibration + production (per window) -> WHAM**, driven by one YAML file.

## Install
    pip install -e .            # needs numpy, pyyaml (matplotlib optional, for plots)
    # or run without installing:  PYTHONPATH=/path/to/usgen_tool python -m usgen ...

## Quick start
    usgen init -o us.yaml       # edit: gro/top/ndx, the two index groups, k, rate, spacing, times
    usgen pull     -c us.yaml   # 1. constant-velocity pull of group 2 away from group 1
    usgen windows  -c us.yaml   # 2. pick frames every `windows.spacing` nm, write eq/prod inputs
    usgen run      -c us.yaml   # 3. equilibrate + produce every window (resumable)
    usgen analyze  -c us.yaml   # 4. gmx wham, bootstrap errors, overlap + convergence checks
    usgen status   -c us.yaml   # progress per window
    usgen all      -c us.yaml   # 1-4 locally in one go

Every stage accepts `--dry-run` (prints the gmx commands only).

## SLURM
    usgen pull -c us.yaml --backend slurm --submit
    usgen run  -c us.yaml --backend slurm --submit --then-analyze
`run` writes `us_win.sbatch` (an array job, one task per unfinished window, throttled by
`slurm.max_parallel`) and, with `--submit`, calls `sbatch`. Without `--submit` it only writes the
scripts. Set `slurm.modules` / `slurm.setup_commands` (e.g. `source .../GMXRC`) in the config.
Array tasks call `python -m usgen run-window`, so usgen must be importable on the compute nodes.

## Local GPUs
`run.max_parallel: 4` and `run.gpu_ids: [0, 1]` run four windows at once, round-robin over GPUs
(via `CUDA_VISIBLE_DEVICES`); CPU threads are split automatically. Add `run.mdrun_extra:
"-nb gpu -pme gpu -bonded gpu -update gpu"` as appropriate.

## Layout of `workdir`
    01_pull/        pull.mdp/tpr/xtc, pullx.xvg
    02_windows/     win_NNN_dX.XXX/{conf.gro, eq.*, prod.*}
    03_analysis/    pmf.csv, pmf.png, histograms.png, overlap.csv, convergence.csv, wham files
    logs/           one log per gmx call (and slurm output)
    plan.json       chosen windows (target, source frame, deviation)

## Choosing the simulation time used by WHAM
`gmx wham -b/-e` is set for you from the config or the command line (times in ps, counted from the
start of the production run; equilibration is never included):

    analysis:
      begin_ps: 2000     # ignore the first 2 ns of every window
      end_ps: 10000      # stop at 10 ns (default: longest time reached by ALL windows)

    usgen analyze -c us.yaml --begin-ps 2000 --end-ps 10000     # one-off override

The convergence blocks split exactly this range. The exact `gmx wham` command is printed and
stored in `logs/wham_full.log`. (`skip_ps` from older configs still works as `begin_ps`.)

## Resuming
Status is derived from files (`eq.gro`, `prod.gro`, checkpoints). Re-running `usgen run` skips
finished windows and continues interrupted ones from their `.cpt`. A failed window leaves a
`FAILED` file with the error; other windows keep running.

## What it checks for you
* index groups exist in the ndx; distance windows stay below half the box
* window start frames within `windows.tolerance` of the target (flagged otherwise)
* adjacent-window histogram overlap (warns below `analysis.overlap_warn`, suggests `windows.refine`)
* convergence: PMF from `convergence_blocks` independent time blocks vs. the full PMF
* bootstrap error bars via `gmx wham -bsres`

## Notes / assumptions
* Force-field specific settings (e.g. CHARMM `vdw-modifier = Force-switch`) go in `md.extra_mdp`.
* Window start frames come from the pull xtc (3-decimal precision, no velocities), so each window
  generates velocities in equilibration; production continues from `eq.gro`.
* PMF is set to 0 in the last 5 % of the coordinate (`analysis.zero: end`). Check that region is
  really the bulk/unbound state, and apply any entropic correction (e.g. 2kT ln r for a radial
  coordinate) yourself if needed.

## Tests
    pytest tests/       # unit tests + end-to-end run against tests/fake_gmx.py (no GROMACS needed)

## License
MIT - see [LICENSE](LICENSE). Copyright (c) 2026 AG Molecular Modelling.
