# Refactor log

Every change on the `refactor` branch that alters an output, however slightly, is recorded here,
together with moves of functions between modules. See `docs/CODEBASE_MAP.md`, section 2, for the
precision rule and `tests/regression/` for the check that enforces it.

Baseline: tag `refactor-base` = commit `008037b` (7 November 2026).

## Output differences

| Date | Commit | Case and file | Column or key | Before | After | Cause |
|---|---|---|---|---|---|---|

## Function moves

| Date | Commit | Function | From | To | Old import path kept |
|---|---|---|---|---|---|

## Baseline notes

Differences between the golden reference (unrefactored code, run on 7 November 2026) and the
published files, recorded at capture time. These describe the environment, not the refactor.

Captured in the sandbox environment (Linux; Python 3.10.12, numpy 2.2.6, scikit-learn 1.7.2,
torch 2.14.1 CPU) on 7 November 2026, from `src/` identical in content to `refactor-base`.

| Case | Output | Against published | Reading |
|---|---|---|---|
| `svm_loso_per_subject_s1` to `_s3`, `svm_loso_global_s1` | SVM nested LOSO subjectwise rows | identical on the 9 shared columns | The current trainer adds two columns (`feat_sel`, `n_features_used`) that the published files predate. Every score reproduces to all stored digits, under a different scikit-learn. |
| `recompute_unified_fdr_v8`, `_v9` | whole-thesis FDR families | identical | |
| `critique_stats`, `optimization_statistical_tests` | FDR and effect-size tables | identical | |
| `ensemble_v2_combine` | `ensemble_v2_subjectwise.csv` | within rule | One cell, SVM+RF+CNN soft vote, subject row 2: 0.905356476576248 -> 0.9053564765762481 (16th decimal; numerical library). The summary file is identical. |
| `window_ablation_stats` | CSV and JSON outputs | identical | |
| `window_ablation_stats` | `fig_window_ablation.png` | differs | 1 to 4 pixels larger; the sandbox's matplotlib and fonts. Not a code effect; to be confirmed in the main venv. |
| `window_ablation_stats` | `window_ablation_verdict.md` | differs | The committed verdict predates the 30 September restructure: the code now writes `docs/plans/EXPERIMENT_PLAN_WINDOW_LENGTH.md` where the committed file says `EXPERIMENT_PLAN_WINDOW_LENGTH.md`. The committed file is stale; the code is right. |
| `unit_features` (fixture) | Freq-72 features of 256 real windows | identical | Checked separately against the published Freq-72 matrix rows for the same windows: byte-identical. |

Finding for the refactor: the two bootstrap-CI families give different intervals on the same data. On
the per-subject against global SVM differences (n = 40), the fixed-seed copies (`kc23_stats_common`,
`window_ablation_stats`) give [0.054852, 0.083419] and the data-hash-seeded copies (12 others) give
[0.055329, 0.083648]. They differ at the fourth decimal, so the copies cannot be merged into one
function without each call site keeping its own seeding and clamp.

Not yet captured: `p9_attenuation_stats` and `extract_freq72` (full tier; longer than the sandbox's
three-minute command limit), and every case in the main Windows venv (deferred while the KC23 queue
holds the machine's memory).

