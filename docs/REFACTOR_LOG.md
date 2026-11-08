# Refactor log

Every change on the `refactor` branch that alters an output, however slightly, is recorded here,
together with moves of functions between modules. See `docs/CODEBASE_MAP.md`, section 2, for the
precision rule and `tests/regression/` for the check that enforces it.

Baseline: tag `refactor-base` = commit `008037b` (7 November 2026).

## Output differences

| Date | Commit | Case and file | Column or key | Before | After | Cause |
|---|---|---|---|---|---|---|

## Speed changes

| Date | Commit | What | Before | After | Output |
|---|---|---|---|---|---|
| 7 Nov 2026 | block 4 | `extract_features.extract_features`: Freq-72, full SIAT 250 ms set (26,347 windows) | 15.5 s | 3.6 s | byte-identical |
| 7 Nov 2026 | block 4 | the same, Ext-54 (default configuration, wavelet energy) | 7.8 s | 2.7 s | byte-identical |
| 7 Nov 2026 | block 4 | the same, everything on (entropy, wavelet, frequency) | 44.0 s | 23.0 s | byte-identical |

Timings are from the sandbox (2 cores), extraction step only, excluding reading the archive and
writing the outputs.

Block 4 notes. Feature extraction now computes each chunk of 2,048 windows at once, and MNF, MDF and
spectral power share one FFT instead of computing it three times per channel. The per-window feature
functions are unchanged and remain the reference definitions; the batched path lives beside them
(`extract_features_batch` and its `_batch_*` helpers). Exactness rests on three points, written into the
code: reductions run along the same contiguous time axis, so numpy sums every row in the same order;
the MDF index is the count of cumulative-power values below the half-power point, which equals
`searchsorted`'s left index on a non-decreasing array; and `log1p` is applied value by value, as the
per-window code applies it. When the time axis is not contiguous (a transposed input), the original
per-window loop runs instead, since numpy may sum a strided row in a different order. Entropy, which
no published feature set uses, is still computed per window, because `np.histogram` has no exact
batched form.

Verification: byte-identical to the original code on the full set for six configurations (Freq-72 at
2000 and 1920 Hz, Ext-54, everything on, an off-default 1000 Hz configuration with other thresholds
and wavelet level 3, and float64 input), for a transposed input (fallback path), a strided selection
and a chunk boundary. Regression check: `unit_features`, `extract_freq72` and `extract_ext54` identical
to the golden reference, and the full Base-36, Ext-54 and Freq-72 outputs identical to the published
matrices. The golden references for the two full extraction cases were captured in this block, on
`extract_features.py` as it stood at `refactor-base`, before the change.

## Function moves

| Date | Commit | Function | From | To | Old import path kept |
|---|---|---|---|---|---|
| 7 Nov 2026 | block 3 | `bca_ci_fixedseed` (was `bca_ci`) | `kc23_stats_common` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `bca_ci_fixedseed_noguard` (was `bca_ci`) | `window_ablation_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `bca_ci_hashseed` (was `bca_ci`) | `run_deepcoral_d1`, `run_deepcoral_d2_analysis`, `run_featureset_loso_analysis`, `run_filter_phase345` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `bca_ci_hashseed_dropnan` (was `bca_ci`) | `run_aonly_ensemble`, `run_causal_smoothing` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `bca_hashseed_np` (was `bca`) | `compare_cnn_calibration_schedules`, `compare_external_validation`, `critique_stats`, `g8_resnet_se_augmentation_stats`, `stats_july2_experiments`, `stats_new_experiments` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `cohen_dz` (was `cohen_dz`) | `run_aonly_ensemble` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `cohen_dz_dropnan` (was `cohen_dz`) | `run_causal_smoothing` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `cohen_dz_of_diff` (was `cohen_dz`) | `run_deepcoral_d1`, `run_deepcoral_d2_analysis`, `run_featureset_loso_analysis`, `run_filter_phase345` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `cohens_d_paired_nan_if_flat` (was `cohens_d_paired`, `d_paired`) | `critique_stats`, `run_alignment_ladder_loso` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `cohens_d_paired_zero_if_flat` (was `cohens_d_paired`) | `kc23_stats_common` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `cohens_d_paired_zero_if_flat_raw` (was `cohens_d_paired`) | `window_ablation_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `d_paired_unguarded` (was `d_paired`) | `compare_coral_baseline`, `compare_external_validation`, `g1_ext_stats`, `g8_resnet_se_augmentation_stats`, `g9_chandrop_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm2` (was `holm2`) | `p5_subset_stats`, `p6_ladder_stats`, `p7_divergence_stats`, `p8_informativeness_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm2_primary_secondary` (was `holm2`) | `p3_external_cd_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_array` (was `holm`) | `recompute_unified_fdr_v8`, `run_aonly_ensemble`, `run_deepcoral_d1`, `run_deepcoral_d2_analysis`, `run_featureset_loso_analysis`, `run_filter_phase345` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_array_accumulate` (was `holm`) | `recompute_unified_fdr_v9` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_array_cap_last` (was `holm`) | `d2c_analysis`, `d2e_analysis` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_array_pvals` (was `holm`) | `run_causal_smoothing` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_dict` (was `holm`) | `p1_coupling_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_list` (was `holm`) | `p10_ceiling_stats`, `p6_extension_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_rows` (was `holm`) | `kc23_stats_common` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_rows_p` (was `holm`) | `g3_occlusion_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `holm_rows_p_raw` (was `holm`) | `window_ablation_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `paired_test_basic` (was `paired_test`) | `window_ablation_stats` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `paired_test_full` (was `paired_test`) | `kc23_stats_common` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `wilcoxon_dict` (was `wilcoxon_signed_rank`) | `optimization_statistical_tests` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `wilcoxon_dict_wplus` (was `wilcoxon_signed_rank`) | `freq72_analysis` | `src/stats_lib.py` | yes |
| 7 Nov 2026 | block 3 | `wilcoxon_tuple` (was `wilcoxon_signed_rank`) | `run_all_analyses` | `src/stats_lib.py` | yes |

Block 3 notes. The 55 copies of the statistics helpers became 28 functions in `src/stats_lib.py`, one per
behavioural variant. Copies were merged only when they were the same code up to local variable names,
docstrings and type hints; each variant's body was copied verbatim, and each script now imports its
variant under the old name, so every call site behaves exactly as before and every old import path
(including `from kc23_stats_common import paired_test`) still works. Inside the library the two
`paired_test` variants call the bootstrap and effect-size variants their home modules used.

Verification: the regression check's `unit_stats` group (every call site, on fixed inputs) and the six
statistics script cases are identical to the golden reference; the KC23 tests that exercise the changed
modules pass (479 tests in 28 files). The one exception is a `statsmodels` test in
`test_kc23_d1_mixedlm.py` that also fails on the pre-block code in the sandbox, which has no
statsmodels (the main machine keeps it in `.venv_stats`).

Regression harness change (interface contract): `tests/regression/unit_cases.py` now resolves a helper
either from a `def` in the script or from a `from stats_lib import ... as <name>` line, and its safe
loader executes `stats_lib` imports. The golden keys are unchanged.

Not done in block 3, deliberately: unifying variants that differ (for example the two bootstrap
families), and removing imports the scripts no longer need (`hashlib`, `norm`); both change more than
location and belong to separate, logged decisions.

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

Not yet captured: `p9_attenuation_stats` (full tier; longer than the sandbox's three-minute command
limit), and every case in the main Windows venv (deferred while the KC23 queue holds the machine's
memory). `extract_freq72` and `extract_ext54` were captured in block 4, before its change, and match
the published matrices exactly.

Preprocessing baseline (block 5 preparation, 7 November 2026). Re-windowing subjects 1 to 3 from the
raw recordings with the unmodified code gives 1,805 windows; the published 250 ms archive has 1,804 for
those subjects. All 1,804 published windows are reproduced; the extra one is subject 1, DNS, `t_start`
10.371875 s, with label confidence exactly 0.6, the `min_label_conf` threshold (a window is dropped only
below it). Under investigation; reported to Enam. The refactor is checked against the golden
reference, which is unaffected.

