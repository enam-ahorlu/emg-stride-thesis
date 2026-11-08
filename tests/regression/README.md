# Regression check for the refactor

`run_regression.py` reruns a fixed set of cases and compares their outputs with a golden
reference captured from the unrefactored code (tag `refactor-base`, commit `008037b`), under the
precision rule in `precision.py` (summarised in `docs/CODEBASE_MAP.md`, section 2).

## Two environments

A golden reference is only comparable with checks run in the same environment, because what is being
tested is old code against new code. References are therefore kept per platform
(`_regress/golden/<platform>/`, and one section per platform in `golden_manifest.json`).

- **Sandbox (Linux), used day to day while the KC23 queue runs.** It is a fixed 4 GB virtual machine
  whose memory Windows has already reserved, so running checks there takes nothing from the queue.
  Its numerical libraries differ from the main venv, which is why its comparisons against the
  published files are informational. Commands there time out after three minutes, so cases are run a
  few at a time with `--cases`, after one `sandbox` run to build the mirror:

  ```
  export REGRESS_SANDBOX=$HOME/regress_sandbox     # local disk, not the mount
  python3 tests/regression/run_regression.py sandbox
  python3 tests/regression/run_regression.py check --tier quick
  python3 tests/regression/run_regression.py check --skip-mirror --cases ensemble_v2_combine,critique_stats
  ```

- **Main venv (Windows), the environment of record.** Once the queue has finished, capture there from
  a checkout of `refactor-base`, then check the refactored code, before merging.

## Use

Run from the repository root with the main checkout's virtual environment:

```
C:\dev\emg-stride-thesis\.venv\Scripts\python.exe tests/regression/run_regression.py check --tier quick
C:\dev\emg-stride-thesis\.venv\Scripts\python.exe tests/regression/run_regression.py check --tier standard
C:\dev\emg-stride-thesis\.venv\Scripts\python.exe tests/regression/run_regression.py check --cases unit_stats,ensemble_v2_combine
```

Each run writes `_regress/runs/<time>_<mode>/report.md` and `results.csv`. A check exits 1 if any
comparison with the golden reference is `FAIL`, `BOUNDARY` or `ERROR`. Every `WITHIN_RULE` result
must be entered in `docs/REFACTOR_LOG.md` before the change is committed.

`capture` records the golden reference. It belongs to the unrefactored code only; to recapture
(or to capture a case that was skipped), check out `refactor-base` in a separate worktree and run
`capture` there, or run it here before any change to `src/` is made.

One exception, logged in `docs/REFACTOR_LOG.md`: after the deliberate stable-sort change to the
label alignment (block 5, 8 November 2026), `preprocess_s1to3` was recaptured from the changed code,
which reproduces the published archive. Its original reference is kept beside it in
`_regress/golden/linux/preprocess_s1to3__refactor-base/`. A deliberate change of output gets the
same treatment: log it, keep the old reference, recapture only the affected cases.

A case too long for one sandbox command (`p9_attenuation_stats` before block 7) can be captured
outside the runner, from `refactor-base`, and registered with `register_golden.py`, which writes the
same manifest fields as `capture`. How the p9 reference was made is in `docs/REFACTOR_LOG.md` (block 7).
`--cases` only selects within the tier, so a `full` case needs `--tier full`.

## Tiers and cases

| Tier | Cases | Cost |
|---|---|---|
| `quick` | `unit_stats` (every copy of the duplicated statistics helpers), `unit_preprocess` (filter design, filtering, envelope, windowing, label rules on a synthetic trial), `unit_features` (each feature function and four feature configurations on 256 real windows), `unit_classical` (loading, label encoding, normalization modes, feature selection, the alignment ladder), `unit_torch` (3D normalization, every augmentation mode, every architecture's forward pass, two epochs of `train_fold`) | minutes, under 1 GB |
| `standard` | quick, plus six statistics and ensemble scripts run end to end (`window_ablation_stats`, `recompute_unified_fdr_v8`, `_v9`, `ensemble_v2_combine`, `critique_stats`, `optimization_statistical_tests`), plus four SVM LOSO folds, one case each (per-subject norm, subjects 1 to 3; global norm, subject 1) | about 12 minutes, up to 1.3 GB |
| `full` | standard, plus `p9_attenuation_stats`, `p2_rank_transfer_stats` and `p8_informativeness_stats` (each under a minute since blocks 7 and 8) and two full extractions from the 250 ms window archive: Freq-72 (`extract_freq72`, with its Base-36 output) and Ext-54 (`extract_ext54`) | about 2.5 GB |

## Courtesy to a running queue

The runner lowers its own priority to below normal (child processes inherit it), hides the GPU,
runs single-threaded BLAS, and skips any case whose memory need plus a 0.5 GB margin exceeds the
headroom when it would start (`SKIPPED_LOWMEM`). On Windows the headroom is the smaller of free RAM
and free commit less a 3 GB reserve for the queue, since running out of commit makes allocations
fail outright. Skipped cases can be run later with `--cases`.

## How it was verified (7 November 2026)

- Rerunning on unchanged code: every case identical to its golden reference, including two epochs
  of CNN training on CPU.
- Planted changes, each reverted byte for byte afterwards: `feat_rms` scaled by 1.001 fails with the
  worst value named; scaled by 1 + 1e-12 it is absorbed by float32 and passes as identical; the
  Holm step of `recompute_unified_fdr_v8` scaled by 1 + 1e-15 is reported `WITHIN_RULE` (exit 0, to
  be logged); scaled by 1 + 1e-5 it fails (exit 1).

## What it touches

- Reads the untracked window archive from `--data-root` (default: the main checkout) and never
  writes there.
- Script cases run in a sandbox: a mirror of the worktree's data, results and figures plus a fresh
  copy of `src/`. Whatever a case writes there is copied to the run folder and then restored from
  the worktree. The worktree itself is never written by a case.
- Everything else goes to `_regress/` (gitignored, partly derived from the raw dataset).

## Interface contract

`unit_cases.py` imports functions by their current module names (for example
`train_cnn_loso.per_subject_zscore_3d`). If the refactor moves a function, the old import path
keeps working, or `unit_cases.py` is updated in the same commit and the move is recorded in
`docs/REFACTOR_LOG.md`.
