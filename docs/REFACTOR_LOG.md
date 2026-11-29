# Refactor log

Every change on the `refactor` branch that alters an output, however slightly, is recorded here,
together with moves of functions between modules. See `docs/CODEBASE_MAP.md`, section 2, for the
precision rule and `tests/regression/` for the check that enforces it.

Baseline: tag `refactor-base` = commit `008037b` (7 November 2026).

## Output differences

| Date | Commit | Case and file | Column or key | Before | After | Cause |
|---|---|---|---|---|---|---|
| 8 Nov 2026 | block 5, stable sort | `preprocess_s1to3`, `w.npz` and `w_meta.csv` (sandbox) | windows | 1,805 | 1,804 | Stable sort in the label alignment (see the block 5 stable-sort notes). The window dropped is Sub01 DNS, `t_start` 10.371875 s. Now equal to the published archive. |
| 8 Nov 2026 | block 5, stable sort | `preprocess_s1to3`, `w_meta.csv` (sandbox) | `confidence` | 49 windows off by one or two samples' worth (for example Sub01 DNS 10.246875 s: 0.9) | as published (0.9041666666666667) | The same. Every other column and both arrays are unchanged apart from the dropped row. |

## Speed changes

| Date | Commit | What | Before | After | Output |
|---|---|---|---|---|---|
| 7 Nov 2026 | block 4 | `extract_features.extract_features`: Freq-72, full SIAT 250 ms set (26,347 windows) | 15.5 s | 3.6 s | byte-identical |
| 7 Nov 2026 | block 4 | the same, Ext-54 (default configuration, wavelet energy) | 7.8 s | 2.7 s | byte-identical |
| 7 Nov 2026 | block 4 | the same, everything on (entropy, wavelet, frequency) | 44.0 s | 23.0 s | byte-identical |
| 8 Nov 2026 | block 5 | `preprocess_emg.window_trial`: subjects 1 to 3, four movements, 250 ms windows (1,805 windows) | 2.12 s | 0.61 s | byte-identical |
| 8 Nov 2026 | block 6 | one BCa bootstrap CI, each of the five variants in `stats_lib` (n = 40, 10,000 draws) | 105 to 118 ms | 5.2 to 5.9 ms | byte-identical |
| 8 Nov 2026 | block 7 | `p9_attenuation_stats.py`, whole script (four transfer tests, each with two 10,000-draw shuffle nulls, a 10,000-draw subject-swap test and a 5,000-draw bootstrap) | about 13 min (about 15 min wall time in pieces) | 35 s in the regression harness | byte-identical |
| 8 Nov 2026 | block 7 | one within-subject shuffle null (10,000 draws) | 49 s | 2.0 s | byte-identical |
| 8 Nov 2026 | block 7 | one subject-swap test (10,000 draws) | 53 s | 2.1 s | byte-identical |
| 8 Nov 2026 | block 8 | `p2_rank_transfer_stats.py`, whole script | 152 s | 10 s in the regression harness | byte-identical |
| 8 Nov 2026 | block 8 | `p8_informativeness_stats.py`, whole script | 43 s | 11 s in the regression harness | byte-identical |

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

Block 5 timings are the windowing step alone, best of three runs, on frames already filtered and
enveloped. Over 40 subjects the saving is roughly 20 to 25 s per full preprocessing run.

Block 5 notes. `window_trial` now converts the filtered and envelope EMG columns to float32 once per
trial and slices those arrays per window, instead of slicing the two DataFrames with `.iloc` and
converting each slice. The cast is elementwise, so the values are the same either way. The label vote
(`majority_label_with_conf`) still runs on a slice of the Status Series, so `mode` and its
tie-breaking are unchanged. What remains of the time is that vote. Reading the CSVs is left as it is,
because a faster parser can round a float differently in the last bit.

Verification: all 12 trials of subjects 1 to 3 byte-identical to the original function in memory
(both arrays, dtype, shape and every meta field); regression check `unit_preprocess` and
`preprocess_s1to3` identical to the golden reference. Against the published archive,
`preprocess_s1to3` still shows the known 1,805 against 1,804 windows (baseline notes below).

Block 5, stable sort. `align_labels_to_data_by_time` now sorts both frames with `kind="stable"`.
The recordings repeat a timestamp at label transitions (31 pairs per subject) and `merge_asof` takes
whichever duplicate comes first; the default quicksort ordered those ties differently on different
numpy builds, so the sandbox moved some transitions by two samples (baseline notes below). A stable
sort keeps file order, which is what the Windows builds of the January and September archives did.
This is a deliberate change of output, not a refactor, and is committed on its own.

Verification: for all 40 subjects, the windows and label counts produced by the committed code equal
the published 250 ms archive (26,347 windows, none extra or missing, no count different). For
subjects 1 to 3 through the regression harness: `w_meta.csv` identical to the published archive;
both arrays identical to the old golden reference with the dropped row removed; `unit_preprocess`
(synthetic trial, no repeated timestamps) identical. The arrays differ from the published archive in
float32's last bit (5,217 of 7.8 million `X_raw` values, at most 7.5e-09; 161 `X_env` values, at most
3.7e-09), within the precision rule. That was already so before this change (the old golden reference
differs from the archive in exactly the same values) and comes from the sandbox's filtering, not from
the labels. It stays to be confirmed in the main venv.

Golden reference. The `preprocess_s1to3` reference was recaptured after this change, since the change
is intended. The original reference (captured 7 November from code identical to `refactor-base`,
`src_sha256` 1862563a...) is kept in `_regress/golden/linux/preprocess_s1to3__refactor-base/` with
its manifest entry. No other case runs the alignment.

Not changed: `plot_emg_gait.py` and `make_demo_sessions.py` have their own copies of the alignment,
with the same default sort. Neither feeds a published number (`make_demo_sessions` is on the
unreferenced list); they belong to the later clean-up of duplicated helpers.

Block 6 timings are the best of five calls per variant. Most of what remains is the jackknife and
the quantiles. Scripts that compute hundreds of CIs gain about a tenth of a second per CI.

Block 6 notes. The five bootstrap variants in `src/stats_lib.py` (`bca_hashseed_np`,
`bca_ci_fixedseed`, `bca_ci_fixedseed_noguard`, `bca_ci_hashseed`, `bca_ci_hashseed_dropnan`) drew
their 10,000 resamples one `rng.choice` call at a time. They now share one helper, `_boot_means`,
which draws the resamples as one array of shape (n_boot, n), in chunks of at most two million values,
and takes the mean of each row. Each variant keeps its own seeding, clamp and quantile rule; only the
line that drew the resamples changed.

Why the random stream is unchanged. A numpy `Generator` draws bounded integers from one continuous
stream: the spare 32-bit half of each 64-bit word is kept in the bit generator's state, not in the
call, and a rejected draw simply takes the next value. So one draw of shape (k, n) yields the same
indices, in the same order, as k draws of size n, for odd and even n alike. The mean of each
contiguous row is summed in the same order as the mean of a 1-D copy (the same point block 4 relied
on). Below two values the helper runs the original loop, so degenerate inputs behave exactly as before.

Verification: before the change, 450 combinations of sample size (2 to 2,047, odd and even) and seed
gave byte-identical bootstrap means from the loop, from one draw and from uneven chunks; for integer
ranges where Lemire's method rejects often, 5,000 draws of 7 equalled one draw of 35,000. After the
change, old and new `stats_lib` agree in all 872 comparisons (every variant, sizes 0 to 100 plus 257
and 1,000, float64, float32 and integer input, NaNs, a pandas Series, other seeds and levels, 1, 7 and
1,001 draws, and forced chunk sizes of 40 to 39,999 values to test chunk boundaries; errors and their
types included). Regression check: `unit_stats` (every call site) and the six statistics and ensemble
script cases identical to the golden reference. KC23 tests: 626 passed and 11 skipped
in 45 files; two queue tests fail in the sandbox because they need Windows (`.venv/Scripts/python.exe`
and a Windows-only psutil priority constant) and do not touch the statistics code; the `statsmodels`
test file was left out as in block 3.

Exactness depends on how numpy's `Generator` draws bounded integers. That has been stable since numpy
1.17, but the main venv runs numpy 2.4.1, so `unit_stats` there is the deciding check.

Not changed in block 6: other resampling loops that do more per resample than take a mean
(`kc23_c1_nested_selection.bootstrap_optimism`, `p9_attenuation_stats` with its permutation loops and
`boot_ratio_ci`, `investigate_e1_icc_finding`), and the `scipy.stats.bootstrap` calls in `d2c_analysis`
and `d2e_analysis`. `p9_attenuation_stats` stays a block of its own.

Block 7 notes. `p9_attenuation_stats.py` spent nearly all its time in three loops that call
`mean_pairwise_spearman` (scipy's `spearmanr` on a 40 by 9 matrix) once per draw: each call took about
2.6 ms, of which `np.corrcoef` is 44 microseconds, and the shuffle null and the bootstrap also re-ranked
the whole matrix each time (2.0 ms). Two exact identities remove that work: ranking a row whose values
were permuted or resampled gives the permuted or resampled ranks, so the matrix is ranked once and its
ranks indexed; and `spearmanr` ranks each row again, which leaves a row of ranks unchanged (ties keep
the same average rank), so its statistic is `np.corrcoef` of the rank matrix. A new helper,
`_mean_pairwise_corr_of_ranks`, does the latter. It is used in the shuffle null, the subject-swap loop
and the bootstrap of the un-augmented arm's agreement; `mean_pairwise_spearman` itself is unchanged and
still used for the single observed values and in the shrink control (200 draws, about 1 s). No random
draw changed: the permutations, swaps and resampling indices are drawn by the same calls, in the same
order, as before.

Verification. The unchanged script's 20 heavy calls (four transfer tests, each with two shuffle nulls,
a swap test and a shrink control) were cached from a run of the `refactor-base` source; the changed
script then ran `main()` with each of those calls compared, bit for bit, against the cached result for
the same inputs: all 20 identical (every null array, every p-value, every result dictionary, including
the bootstrap interval). Its three output files are byte-identical to the unchanged script's, and the
regression check (`p9_attenuation_stats` against its golden reference, and `unit_stats`) is identical.

Golden reference for `p9_attenuation_stats` (captured 8 November 2026, block 7). The unchanged script
takes about 13 minutes here, and the sandbox stops every command after about three, with no surviving
background process. It was therefore run in pieces from a `git archive` of `refactor-base`: a driver
(kept outside the repository) wraps the script's four heavy functions with a disk cache, each result
computed by the script's own function and pickled (floats round-trip exactly); `main()` is rerun until
nothing remains to compute, and the final run writes the outputs. Since every random generator in the
script is local and seeded from fixed values (there is no global random state), the outputs are those
of one uninterrupted run. Six commands, about 15 minutes in all. The outputs were registered with a
new helper, `tests/regression/register_golden.py`, which writes the same manifest fields as `capture`
(the source fingerprint is that of the `refactor-base` source).

Block 8 notes. `p2_rank_transfer_stats.py` and `p8_informativeness_stats.py` had the same
`spearmanr`-per-draw loops as `p9_attenuation_stats` and get the same two identities (block 7): rank
the matrix once and permute or resample its ranks, and take `np.corrcoef` of a rank matrix instead of
calling `spearmanr` on it. Each script gets its own `_corr_of_ranks`, as the scripts are run on their
own and import nothing from each other; joining the three copies is left to the near-duplicates
clean-up. Changed: in `p2`, the within-subject shuffle null and the subject-swap test; in `p8`, the
within-subject shuffle null (whose input is F1 values, so it is ranked with
`np.apply_along_axis(rankdata, 1, .)`, as `spearmanr` does) and `perm_spearman`, which correlated two
vectors 10,000 times. There both vectors are ranked once and the ranks of y are permuted with the same
`rng.permutation` call that used to permute y: the shuffle does not look at the values, so it draws
the same permutation. Unchanged: both shrink controls (200 draws), the LDA matrix, and every single
observed statistic.

Verification, old against new on the real inputs: `p2`'s two shuffle nulls (10,000 values each) and
the 10,000 per-draw differences of its swap test byte-identical, and the swap p-value equal to the
published one; `p8`'s shuffle null (10,000 values) byte-identical, and `perm_spearman` identical in
eight calls (its three real calls at two seeds, plus tied data), with the 10,000 per-draw statistics
byte-identical for n = 40 and n = 9, with and without ties. Regression check: both new cases identical
to their golden references.

Golden references for the two new cases (`p2_rank_transfer_stats`, `p8_informativeness_stats`, both
in the `full` tier) were captured on 8 November 2026 from a `git archive` of `refactor-base`, run
whole (152 s and 43 s), and registered with `register_golden.py`.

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
| 8 Nov 2026 | block 10 | `mean_pairwise_corr_of_ranks` (was `_corr_of_ranks`, `_mean_pairwise_corr_of_ranks`) | `p2_rank_transfer_stats`, `p8_informativeness_stats`, `p9_attenuation_stats` | `src/stats_lib.py` | yes |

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

Block 10 notes (near-duplicate scripts). A survey of the families listed in the map (shared lines
counted with `difflib`) found most of them are separate pieces of work with similar names, not copies:
`make_new_result_figs`, `2` and `3` share 12% of their lines, `recompute_unified_fdr_v8` and `_v9` 7%,
`make_frontier_figs` and `_cd` 38%, `run_classcond_probe_ladder` and `_v2` 33%, the five KC23 job
generators about 30%. Merging those would change script names or outputs that `REPRODUCE.md`, the job
tables and recorded results refer to, so they stay. The older member of each versioned pair is the one a
recorded result came from (`rescore_streaming_buffer` and `_v2` are both in `REPRODUCE.md`, as is
`recompute_unified_fdr_v8`, the FDR family of record). The inertness gates keep their own `fingerprint`
helpers, since a gate should not depend on shared code that a later change could alter. The remaining
identical helper copies (12 groups that could move safely, 28 copies, 1 to 16 lines each, about 80 lines
in all) were left in place: a shared module for them would couple scripts that are otherwise independent,
for little gain.

Two changes were made:

1. The two global-normalization orchestrators became thin wrappers. `run_classical_featsel_globnorm_loso`
   (89% of its lines shared with `run_classical_featsel_loso`) and `run_cnn_aug_globnorm_loso` (84% shared
   with `run_cnn_augmentation_loso`) differed from their siblings only in the normalization flag, a
   `_globnorm` suffix on the output folder, a few printed labels and, for the CNN pair, the absence of the
   `combined` condition. Each base script's `main()` and `run_condition()` now take those as parameters,
   with defaults equal to the base script's own run, and each `_globnorm` script keeps its header and
   calls the base `main()` with the global settings. Script names, flags and output folders are
   unchanged. Verification: old and new scripts run with `subprocess.run` replaced by a recorder, for 19
   flag combinations (including `--help`, unknown condition names and padded lists), each with the
   trainer returning 0 and 3: all 38 runs identical in every printed line and in all 44 launched commands.
2. The three copies of the rank-correlation helper written in blocks 7 and 8 moved to `stats_lib` as
   `mean_pairwise_corr_of_ranks`, copied verbatim (the three bodies were the same three lines); each
   script imports it under its old name. Regression check: `p2_rank_transfer_stats`,
   `p8_informativeness_stats`, `p9_attenuation_stats`, `unit_stats`, `window_ablation_stats` and
   `critique_stats` identical to the golden references.

## Script moves

| Date | Commit | Script | From | To | Why |
|---|---|---|---|---|---|
| 8 Nov 2026 | block 9 | `analyze_subject_metadata.py` | `src/` | `archive/scripts/` | referenced nowhere; its outputs (`results/loso_light/error_analysis/metadata/`) exist in neither folder; the thesis has no subject-metadata or sex analysis |
| 8 Nov 2026 | block 9 | `dataset_balance_analysis.py` | `src/` | `archive/scripts/` | referenced nowhere; its per-subject class-balance outputs exist in neither folder; the thesis's Table 3.1 is the dataset-level distribution, not this per-subject breakdown |
| 8 Nov 2026 | block 9 | `compare_easy_hard_confusion.py` | `src/` | `archive/scripts/` | referenced nowhere; its confusion matrices exist in neither folder; the thesis's confusion matrices (Figures C.1, C.2) come from `make_frontier_figs` and `compare_external_validation` |

Block 9 notes. The 29 scripts the map lists as referenced nowhere were checked against every text file in
both folders, `main`'s newer commits, the outputs each script writes, and the thesis (`MSc Thesis
v2.docx`, 27 September 2026, the latest version in `01_Thesis`). For the thesis, each of its 20 embedded
images was compared byte for byte with every committed image (18 match a committed file), and its text
was searched for what each candidate computed. Only the three scripts above have no surviving output and
no trace in the thesis; they moved with `git mv`, so their history follows them, and nothing imported
them. The other 26 stay (grouped in `docs/CODEBASE_MAP.md`, section 6.3). At least two of them feed the
final thesis directly, and neither is named in `REPRODUCE.md`: `plot_window_comparison.py` writes
Figure A.2 (`figures/report_figs/window_comparison_bar.png`, byte-identical to the embedded image), and
`compare_feature_sets_4way.py` writes the table behind Appendix A.2's four-way comparison (Freq-72 0.874
against Combined-81 0.873 for the SVM; Combined-81 0.848 against Freq-72 0.845 for the RF). Adding the 26
to `REPRODUCE.md` is left to Enam, since it changes what that document claims.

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

Not yet captured: every case in the main Windows venv (deferred while the KC23 queue holds the machine's
memory). `extract_freq72` and `extract_ext54` were captured in block 4, before its change, and match
the published matrices exactly.

Preprocessing baseline (block 5 preparation, 7 November 2026). Re-windowing subjects 1 to 3 from the
raw recordings with the unmodified code, in the sandbox, gives 1,805 windows; the published 250 ms
archive has 1,804 for those subjects. The extra one is subject 1, DNS, `t_start` 10.371875 s, with label
confidence exactly 0.6, the `min_label_conf` threshold (a window is dropped only below it). The
refactor is checked against the golden reference, which is unaffected. (The note first written here
said every other window matched. The signal arrays do, but 82 of the 1,804 shared windows have a
different `confidence` in the meta file; the harness compares the meta file as a whole, so the row
count difference hid them.)

Cause (investigated 8 November 2026). The raw recordings repeat a timestamp at label transitions.
Every subject has 31 such pairs across the four movements, at the same rows in the data file and the
label file: for example rows 20112 and 20113 of Sub01 DNS, both at 10.471874998546875 s, labelled 2
then 1. `align_labels_to_data_by_time` sorts both frames with `sort_values`, whose default quicksort
is not stable, and `merge_asof` with `nearest` then gives both data rows the label of whichever
duplicate comes first after the sort. The sandbox's numpy (2.2.6, Linux, no AVX-512 visible) orders
these ties differently from the Windows builds that made the archives, so at some transitions both rows
take the later label instead of the earlier one and the transition moves by two samples. For the window
at 10.371875 s this turns 286 of 480 into 288 of 480, which is exactly 0.6 and passes. The threshold
itself behaves the same everywhere: the archive keeps 35 windows at exactly 0.6.

Evidence. With a stable sort (`kind="mergesort"`) in place of the default, the sandbox reproduces the
published archive's windows and label counts for all 40 subjects: 26,347 windows, none extra or
missing, every label count the same. With the code as written, the sandbox gives 6 extra and 6
missing windows (subjects 1, 7, 8, 10, 26, 30, 32, 33, 35 and 38) and 693 windows whose label count
differs by one or two samples. The 3 September A-only archive, built on Windows with the committed
code, agrees with the 15 January archive on all 11,661 shared non-STDUP windows, every confidence
bit-identical, and it also drops the Sub01 DNS window. `preprocess_emg.py` has had no change to the
alignment, the majority vote or the sample counts since the first commit (17 March 2026); the January
archive predates that commit, but the September rebuild shows the code that built it behaves the same.

Correction (8 November 2026, later the same day). A first version of this note reported a second
difference: 40 confidences that differed from the archive in the last bit of the float. There is no
such difference. The investigation scripts read the archive's meta CSV with pandas' default float
parser, which misreads the last bit of 40 of these values; read with `float_precision="round_trip"`,
or compared as text, the archive holds exactly what the code computes (469/480 is written as
0.9770833333333333). The regression harness compares the meta file correctly and shows it identical.

Reading. No published number is affected: the models were trained on the archive, and the Windows
environment rebuilt it identically in September. The sensitivity is in rebuilding the archive
elsewhere: on another platform or numpy build, the unmodified preprocessing can move about a dozen
of the 26,347 windows. The sort was made stable later in block 5 (notes above; Enam left the decision to Claude), so
the output is now the same as the archive on every platform tested.

`p9_attenuation_stats` baseline (8 November 2026). Against the published files in `results/locus/`:
`p9_attenuation_thresholds.csv` identical; `p9_outcome.json` and `p9_verdict.md` differ only in the arm
labels, which the published files spell `results_p9_atten_...` and the code now writes as
`results/p9_atten_...`. With that one substitution both are identical (every number, every line). The
published copies were last changed by the 30 September restructure (`b7b7dd1`), so the committed
outputs are stale in their labels only, like the window-ablation verdict above. The code is right.

`p2_rank_transfer_stats` and `p8_informativeness_stats` baseline (8 November 2026). Against the published
files: the CSVs identical; in each `*_outcome.json` one null mean differs in its 16th significant digit
(`p2` `cd_null_mean` -9.498931623931626e-05 to -9.498931623931624e-05; `p8` `testA.null_mean`
0.0002522628205128206 to 0.0002522628205128205), within the rule, from the sandbox's numerical
libraries; the verdicts are identical in text but are reported as differing, because the worktree's
checked-out copies have CRLF line endings and the scripts write LF (the harness compares Markdown
line by line with the endings included). Nothing to change.

## Main-venv baseline (13 November 2026, block R0)

The environment of record: `C:\dev\emg-stride-thesis\.venv`, Python 3.14.0, numpy 2.4.1, pandas 2.3.3, scipy 1.17.0,
scikit-learn 1.8.0, torch 2.10.0+cu126 (CPU only for the harness). The KC23 queue was paused (task Disabled, no project
Python running), so nothing under `C:\dev\emg-stride-thesis` was written; the data archives were read only.

Capture. A temporary worktree of `refactor-base` (`C:\dev\emg-stride-thesis-base`, detached at `008037b`) with
`tests/regression` copied in, because the tag predates the harness. `run_regression.py capture --tier full`, with the
low-memory cases rerun one group at a time once memory was free. All 21 cases captured; the references are in
`_regress/golden/win32/` and the `win32` section of `tests/regression/golden_manifest.json` (the `linux` section is unchanged).
`p9_attenuation_stats` took 864 s unrefactored in this venv (a normal capture, no pieces needed).

Check. `run_regression.py check --tier full` on `refactor` at `ece64fe`: every comparison against the golden reference
is IDENTICAL (40 of 40), including the four SVM LOSO folds, both full extractions and `preprocess_s1to3`.

- `unit_stats` (block 6): identical. numpy 2.4.1 draws bounded integers from one continuous stream, as 2.2.6 did, so the
  one-array bootstrap is exact here too.
- `preprocess_s1to3` (block 5): identical to the unrefactored output. The stable sort changes nothing on Windows, as
  expected: the Windows builds already broke the label-alignment ties in file order.

Against the published files, the unrefactored code in this venv gives the same picture as the refactored code:

- `extract_freq72`: BOUNDARY against the published Freq-72 matrix. 30,915 values differ, 25 of them flip at four decimals,
  maximum difference 9.54e-07. The unrefactored capture shows the same, so it comes from the numerical libraries (the
  published matrix was built earlier, with other library versions), not from the refactor.
- `ensemble_v2_combine`: one value differs in its last digit (0.905356476576248 against 0.9053564765762481), within the rule.
- `p9_attenuation_stats` outcome and verdict and the window-ablation verdict: the stale-label and stale-path differences
  already recorded above (the committed text spells the pre-restructure paths). The numbers are identical.
- The sandbox's 16th-digit null-mean differences in the `p2` and `p8` outcomes do not appear in this venv.

KC23 tests (`python -m pytest tests/kc23`, main venv, on `ece64fe`): 639 passed, 8 skipped, 0 failed; the run took 616 s.
pytest is not in the main venv and nothing may be installed there, so it was installed into a separate folder
(`C:\dev\_pytest_tmp`) and put on `PYTHONPATH`; the venv itself is unchanged. The first run showed one failure,
`test_run_gate_end_to_end_crash_script_returns_nonzero` (`[WinError 2]`): `kc23_queue.PYTHON` is `ROOT/.venv/Scripts/python.exe`
and the worktree has no `.venv`, so the gate subprocess could not start. With a directory junction `.venv` in the worktree
pointing at the main venv (gitignored, a link only, nothing copied or installed) all 28 queue tests pass, including the two
that need Windows. The count is 639 plus 8 skipped, not the 554 the map gave on 7 November, because `main`'s later commits
added test files.

## Restructure block R2: shared libraries into `src/common/` (13 November 2026)

Moved `stats_lib`, `cnn_architectures`, `kc23_stats_common`, `kc23_run_loader`, `kc23_invariance_common` and
`run_config_dump` into `src/common/` with `tools/restructure/apply_map.py` (plan: `docs/RESTRUCTURE_PLAN.md`; folder map:
`docs/restructure/file_map_proposed.csv`). 91 files changed. Every importing script differs by its import line (and any
`src/<name>.py` path in a comment); the moved scripts also had `parents[1]` changed to `parents[2]` where they locate the
repository root (`run_config_dump`). Package folders have an empty `__init__.py`.

Harness changes recorded as its interface contract requires: `tests/regression/unit_cases.py` scans `src` recursively
(`rglob`), treats the role folders as project packages when deciding which imports to skip, and recognizes
`from common.stats_lib import`; `run_regression.py` hashes `src` recursively. `tests/kc23/test_kc23_c3_grid.py` puts
`src/common` on `PYTHONPATH` for its subprocesses, because its "old script" comparison runs a copy of
`train_classical_loso.py` from before commit `d613a06`, which imports `run_config_dump` by its flat name.

Checks: `tools/restructure/check_refs.py` reports 0 broken references and no root idiom off the repository root.
Regression `standard` tier in the main venv: 26 of 26 comparisons against the golden references identical, none skipped;
the comparisons with the published files are the same as in block R0. KC23 tests: 639 passed, 7 skipped, 1 failed, the
failure being the git-HEAD comparison above; after the `PYTHONPATH` change `test_kc23_c3_grid.py` passes (6 of 6).

## Restructure block R3: remaining scripts into role folders, and block R4 reference rewrite (13 November 2026)

Moved the other 198 scripts into `src/data`, `train`, `experiments`, `stats`, `compare`, `figures`, `checks`, `tools`, `deploy` and
`kc23/queue`, `kc23/jobgen`, `kc23/stats` (204 scripts in total across the thirteen folders; map in
`docs/restructure/file_map_proposed.csv`, reviewed once before the move: 18 placements changed). Moves, import rewrites,
`parents[n]` changes, the one-line `sys.path` bootstrap for scripts run directly, and every `src/<path>.py` reference in `src`, `tests`,
`jobs`, `scripts`, `REPRODUCE.md` and `docs` were done by `tools/restructure/apply_map.py`, folder by folder, with
`tools/restructure/check_refs.py` run after each folder. Final state: 0 broken references, 0 ambiguous bare names, 0 root
idioms off the repository root. `docs/LAYOUT.md` describes the new folders. `scripts/kc23_queue_task.ps1` now points at
`src/kc23/queue/kc23_queue.py`; the `KC23Queue` scheduled task must be reinstalled from it after the merge into `main`.
Provenance strings inside committed `run_config.json` files keep the old paths, as they record what was run.

Checks in the main venv: 155 modules with a `__main__` guard import cleanly (the other 49 scripts compile and parse only, since
importing them would run them). Regression `full` tier: 40 of 40 comparisons against the golden references IDENTICAL; the
comparisons with the published files are the same as in block R0. Job CSVs regenerated with the moved generator equal the committed
ones in every row once the interpreter path is normalised. KC23 tests: 640 passed, 7 skipped, 0 failed. One test needed a change:
`test_kc23_queue_hardening.py` launches subprocesses whose embedded code imported `kc23_queue` by its flat name; it now imports
`kc23.queue.kc23_queue`. (The skip count moved from 8 to 7 against block R0 because one environment-dependent test ran this time.)

## Block R5: merges and shortening, verdict (13 November 2026)

Rechecked by parsing every function in `src` and comparing function bodies as syntax trees. Functions of eight or more lines
that are identical in more than one file: three pairs, 42 redundant lines in all (`build_search` in `run_coral_loso` and
`run_streaming_norm_loso`; `pick_first_existing_column` in `extract_features` and `train_classical_patched`; `fingerprint` in
`w3_inertness` and `w5_inertness`). The large duplication was the statistics helpers, already merged into `src/common/stats_lib.py`
in block 3, plus the near-duplicate families examined in block 10 and left with reasons. No scripts were merged or shortened in
this restructure beyond those, because the long scripts are long for the reasons recorded in `docs/RESTRUCTURE_PLAN.md` (the
fail-closed queue logic, declarative job tables, straight-line analyses). The three exact pairs are left as they are: 42 lines is
not worth touching scripts whose outputs only a multi-hour regression run could vouch for.

## Block R6: `main` merged into `refactor` (13 November 2026)

`git merge main` was clean (the queue file's rename was followed, so the six KC23 commits applied to
`src/kc23/queue/kc23_queue.py`). Three paths then needed updating: the merged `test_kc23_queue_memory_guards.py` (import, a path built
from pieces, docstring) and `KC23_STATUS_NOTES.md` (new text still naming `src/kc23_queue.py` and `src/kc23_d6_advc_job_gen.py`).
`check_refs.py`: 0 broken. Note for after the merge into `main`: the status notes record the scheduled task's arguments as
`-u src/kc23_queue.py --redirect-output --cpu-slots 3 --min-free-gb 1.5`; reinstalling the task from `scripts/kc23_queue_task.ps1`
gives the new path, and the `--cpu-slots` and `--min-free-gb` arguments need adding back if you want them.
KC23 tests on the merged tree: 649 passed, 7 skipped, 0 failed (the nine new tests are the memory-guard file from `main`).

## Block R5, second pass: whole families, not exact functions (13 November 2026)

The first pass above compared identical functions only, which cannot see families of scripts that share a skeleton. A second pass compared all 204 scripts by overlapping four-line shingles of normalised source (32,920 lines in all). Only one pair is more than 50% alike: `make_deeptier_figs.py` and `make_deeptier_figs_cd.py`, 46 lines each, which differ in their hard-coded numbers and figure numbers because the second restates the first for the CD frontier. The three `make_new_result_figs` scripts overlap by 5% (different figure sets, 54 to 105 lines each); the pairs the names suggest as versions (`run_classcond_probe_ladder` and `_v2`, `rescore_streaming_buffer` and `_v2`, `w3_inertness` and `w5_inertness`) overlap by 11 to 32%, and `_v2` imports its parent in the probe-ladder case. Most scripts are short: the 21 figure scripts total 3,508 lines. The count of scripts therefore reflects one script per experiment, statistic or figure set, tied to plans and outputs, and not copy-paste.

The one repeated block that was worth one definition is the thesis plot theme (font size 11, top and right spines off, 200 dpi), set up by the same four keys in ten scripts. It is now `thesis_style()` in `src/common/plot_theme.py`, with the shared palette recorded beside it; the ten scripts call it. Checks: the rcParams after `thesis_style()` equal the old four-key update; the five scripts that run without result files (`make_deeptier_figs`, `_cd`, `make_frontier_figs`, `_cd`, `make_norm_replication_fig`) produce 12 PNGs byte-identical to the previous code's; the other five (`make_new_result_figs` 1 to 3, `make_causal_ensemble_fig`, `run_causal_smoothing`) compile and import and make the same call, but were not rendered. `check_refs.py`: 0 broken.

Left alone on purpose: the probe-ladder, buffer-rescore and inertness version pairs (referenced by plans and by each other), the `kc23` aggregate and job-generator families (7 to 11% overlap, each tied to a pre-registered stage). Not done, and worth knowing: `make_deeptier_figs*` and `make_norm_replication_fig` hard-code their plotted numbers instead of reading result files, so a changed result would not change those figures.

## Block R7: figure numbers read from the results, and superseded figure scripts archived (13 November 2026)

Five figure scripts carried their plotted numbers as typed-in lists. `src/common/headline_results.py` now holds a table that names, for each number, the result file and column it comes from (per-subject tables for the single models, summary tables for the ensembles and the calibration curve, the LOSO confusion matrices for the per-class bars), and `python src/common/headline_results.py` checks all 39 entries against the values that were typed in (tolerance 0.0006, exit 1 on a mismatch). `make_deeptier_figs_cd.py`, `make_norm_replication_fig.py` and `make_frontier_figs_cd.py` now read their numbers through it. Check: the 12 PNGs these three scripts write are pixel-for-pixel identical to what the typed-in versions wrote (zero differing pixels), and the tracked result files were not changed by the run.

Not read from the results, and why: (1) the 0.792 hard-vote step of the optimization-journey figure: no current summary table contains it (the 3-model hard vote is now 0.795), so it stays as a typed value with a comment; (2) `make_gap_figure.py`: its baseline gaps 0.166, 0.121, 0.222 and optimized 0.097, 0.070, 0.151 are the thesis's Table 4.5 values, and the result files give 0.165 (SVM) and 0.123 (RF) for the baseline, so the figure and the files disagree by 0.001 to 0.002; it is left as typed and flagged for Enam; (3) ResNet-SE+CD is 0.83949 in its per-subject table, which rounds to 0.839, while the summary table says 0.8395 and the thesis prints 0.840 (rounded twice); the figures read the summary table so they still print 0.840.

`make_deeptier_figs.py` and `make_frontier_figs.py` moved to `archive/scripts/`: each writes exactly the image files that its `_cd` successor writes, into the same folder, so whichever ran last decided the figure, and the `_cd` versions are the ones the current numbers belong to. Plans and the November code map still name them, as written.

### Family review, remaining families (13 November 2026)

Read in full or in part: the figure family (21 scripts, 3,508 lines), the experiment drivers (40), the statistics scripts (50, 10,098 lines), the loader-like functions across `src` (113 functions, 108 distinct bodies), the subprocess orchestrators (`run_norm_ablation_loso`, `run_cnn_norm_ablation_loso`, `run_cnn_augmentation_loso`, `run_classical_featsel_loso` and two thin globnorm wrappers). What the reading shows: each statistics script (`w4_gainjitter_stats` is typical) applies the decision rule that its plan fixed in advance (its own thresholds and outcome letters) to its own arms; what they share is the estimators (already in `stats_lib` and `window_ablation_stats`) and a short loader, and the loaders differ in file, column and checks. The experiment drivers differ by method (AdaBN, Deep CORAL, augmentation, calibration) on top of `train_cnn_loso`, which already acts as their library. The orchestrators are 27 to 134 lines each and differ in their condition tables. So the number of scripts follows the number of experiments (about 40) times the stages each has (run, statistics, figure), and not copy-paste. A smaller count would need a different design, an experiment registry with one generic runner and one generic statistics step driven by a table per experiment; that changes how every experiment is launched and would have to be checked experiment by experiment, so it is left as a decision for Enam and not started.

## R8. Remaining typed-in figure numbers read from result files

- `make_gap_figure.py` now computes the baseline gaps, optimized gaps, deltas and percentage reductions from the result files (keys `sd_f1_*`, `siat_global_*`, `gap_persubj_*`). Each term is rounded to 3 decimals before subtracting, as the thesis table does. Output is pixel-identical to the tracked figure.
- `make_frontier_figs_cd.py` journey figure reads all five steps from the registry. The hard-vote step (`ens_hard_svm_rf_cnn`) is 0.7948 in `ensemble_v2_summary.csv`, but the thesis and the old typed value say 0.792. Registered in `KNOWN_STALE` so `headline_results.py` exits 0 and reports STALE. The tracked `optimization_journey_815.png` was deliberately NOT regenerated (it would show 0.795). Needs a decision: update the thesis text to 0.795, or find which run produced 0.792.
- Verification: old (HEAD) and new `src` run in clean temp trees against the same results; 9 figures compared pixel by pixel. Only the journey figure differs, as above. An earlier comparison in this block was invalid (a failed path replace compared files with themselves) and was redone.

## R9. Generic experiment runner (`common/run_matrix.py`)

- The four orchestrators (`run_norm_ablation_loso`, `run_cnn_norm_ablation_loso`, `run_cnn_augmentation_loso`, `run_classical_featsel_loso`) repeated one loop: print a banner, launch the trainer, time it, print a summary. That loop is now `common/run_matrix.py`. Each script keeps its condition table (a list of dicts with a name and output folder), its argument template and its own flags. The two global-normalization wrappers are unchanged and still call `main()` of their siblings.
- Size: 512 lines in the four scripts became 284, plus 60 in the runner.
- Verification: old (HEAD) and new scripts were run with `subprocess.run` intercepted, over 21 flag combinations (defaults, skip/include flags, condition subsets, model lists, custom paths, an unknown condition) and two failure scenarios (all runs succeed; second run fails). The 61 commands, their working directories and the exit status were identical in every case.
- Deliberate differences: the progress messages are now one format across the four scripts (`[run]`, `[done]`, `[summary]`), and the closing hint on the two norm ablations moved into the final DONE line. Exit behaviour is kept per script: the two norm ablations exit 1 if any run failed (`strict=True`), the other two exit 0 as before.
- Not done: the other 36 experiment drivers (`run_*_loso`) each own real method code on top of `train_cnn_loso`, so they are not table-driven candidates; see the family review.

## R10. Shared paired-comparison step (`common/paired_stats.py`)

- What was copied: the Holm + Benjamini-Hochberg family table (inline in `stats_new_experiments` and `stats_july2_experiments`, including a hand-written BH loop), the BCa confidence-interval table (same two scripts), the one-comparison row helper `row()` (in `g1_ext_stats`, `g9_chandrop_stats`, `critique_stats`) and the subject-vector loaders. The numerical primitives were already shared in `stats_lib` (block 3), so this is the step one level above them.
- New module `common/paired_stats.py`: `subject_vector`, `paired_row`, `bh_array`, `family_table`, `ci_table`. A script declares its vectors and its list of (label, a, b) tests and calls these; the choice of which comparisons form a family or are descriptive stays in the script, because that is the pre-registered decision.
- Ported: the five scripts above. Net lines: 76 removed from them, 19 added, 70 in the new module, so the gain is one copy of the logic instead of up to three, not a large line count.
- Verification: HEAD and new versions of all five scripts were run against the same result files in clean temp trees. All 9 output CSVs are byte-identical, standard error is empty in both, and standard output is identical once the tree path is normalised (three scripts print the output path).
- Not ported, on purpose: `window_ablation_stats` and its `w*`/`g2`/`g3`/`p*` dependants, `d2c`/`d2e`, `run_deepcoral_d2_analysis`, `run_featureset_loso_analysis`, `optimization_statistical_tests`, `s1`, `parity_finalize`. They implement their own decision rules (gates, margins, equivalence tests, different Holm variants kept for byte-identity), so a single table would hide the rule that each pre-registration fixes. `g8_resnet_se_augmentation_stats` has the same ingredients but a different table layout, so it is left as is.

## R11. Second consolidation pass, and a restructure defect found on the way

- Measured, not guessed: every function of 6+ lines across all 219 scripts was compared (878 functions). 12 groups are exact duplicates across files (26 functions) and 37 pairs are near-duplicates (at least 60% shared five-token shingles, 8+ lines). Most of the near-duplicates are one cluster: the arm loader of the pre-registered statistics scripts.
- Done here: the nine copies of the arm loader (`p1`, `p3`, `p5`, `p6_ladder`, `p6_extension`, `p7`, `p10`, `g2`, `w4`) are one function, `load_subjectwise_f1`, in `common/paired_stats.py`; each script keeps its own checks as arguments (missing-file hint, duplicate check, expected count and whether a wrong count exits or warns). The `paired` and `one_sample` CI rows of `w2`/`w5` and the Deep CORAL loader and `paired` of `d2c`/`d2e` also moved there. 18 scripts that imported `bca_ci`, `cohens_d_paired`, `holm` from the `window_ablation_stats` script now import them from `common/stats_lib`, where they already lived, so a script is no longer used as a library by 16 others.
- Verification: HEAD and new versions of all 20 affected scripts were run against the same results and compared on exit status, standard output, standard error and every file written. 19 are identical. `verify_section_4_8_1` could not start at HEAD (see below), so it was run on the new version only and completes. Deliberate difference: the duplicate-subject error text of `g2` and `w4` now matches the other scripts ("a --resume double-appended").
- Defect found: seven runnable scripts imported `src` packages without putting `src` on the path (`check_rung4_robustness`, `diagnose_svm_proba_vs_predict`, `verify_section_4_8_1` (it added the repository root, not `src`), `w4_inertness`, `rescore_streaming_buffer`, `rescore_streaming_buffer_v2`, `make_feature_space_viz`). They worked while `src` was flat and failed with ModuleNotFoundError after the folders were introduced. `check_refs.py` and `import_smoke.py` could not see it because they add `src` themselves. Fixed with the standard bootstrap line, and added `tools/restructure/check_bootstrap.py`, which resolves each script's own path setup (105 scripts checked, 0 flagged). Two of these are named in `REPRODUCE.md` (`rescore_streaming_buffer*`), so this mattered for reproduction.
- Reviewed and left as is for now (candidates for a later block): exact duplicates that need a new home or care (`build_search`, `size_matched_subsample`, `pick_first_existing_column`, deploy `per_subject_zscore_2d`/`sha256`, `load_common`, `logits_feat`, the four kc23 aggregate `main` functions), the four inertness checks' fingerprint helpers, the `SimpleEMGCNN.__init__` that exists in both `train_cnn_loso` and `train_cnn_subjectdep`, `rescore_streaming_buffer` v1/v2, the kc23 job generators' `append_rows`, and the near-identical `main` of `run_adabn_cnn_loso`/`run_deep_coral_cnn_loso`.

### R11 addendum: regression result

The standard regression tier (46 comparisons) ran on the R11 tree: 25 of 26 cases identical to the golden reference; `unit_stats` failed only on the set of probe names (`<script>.<function>`), with all 216 shared probes equal. Cause: four scripts no longer define their own `bca`/`d_paired` (8 probes gone) and 18 scripts now import `bca_ci` from `common/stats_lib` (36 probes new). Every added and removed probe was checked equal to the probe of the same function in the golden file, then recorded with its justification in `tests/regression/accepted_key_changes.json`, which `precision.compare_npz` now applies. After that `unit_stats` is IDENTICAL. The only other note, against the published files, is the plan-path wording in `window_ablation_verdict.md` (predates this work).

## R12. Verbatim duplicates moved to common modules; one CNN class

- Moved, each copy replaced by an import of the same name so callers are unchanged: `pick_first_existing_column` and `_find_col` to `common/table_utils.py`; `build_search` to `common/classical_search.py` (`run_coral_loso`, `run_streaming_norm_loso`); `size_matched_subsample` to `common/subsampling.py` (the two class-conditional probe ladders); `sha256` and `per_subject_zscore_2d` to `common/deploy_utils.py` (the two deploy scripts, which had to stay identical so the OOD statistics describe what the served model sees); `logits_feat` to `common/cnn_architectures.py` (`run_deep_coral_cnn_loso`, `run_adv_align_loso`).
- `SimpleEMGCNN` existed twice, in `train_cnn_loso` and `train_cnn_subjectdep`; the second differed only in a `dropout` argument. There is now one class (in `train_cnn_loso`, `dropout` defaulting to the old fixed 0.25) and `train_cnn_subjectdep` imports it. Nothing in `src` saves or loads a pickled model (`torch.save`/`torch.load` do not occur), so moving the class cannot break a checkpoint.
- Verification: the AST of each of the 13 moved functions equals the HEAD version (docstring ignored); the merged class gives identical state dicts, eval outputs and seeded training-mode outputs to both HEAD classes for dropout 0.25, 0.1 and 0.5; 15 touched modules import in fresh processes; `check_refs` 0 broken; the quick regression tier is identical; the import smoke shows the same 11 known false failures as before (scripts that replace stdout on import).
- `check_bootstrap` flagged five scripts that now import `common` without the `src` path line; they were fixed before this commit (the check earned its place within an hour of being written).
- Deliberately left: the four `*_inertness` fingerprint helpers. Each check is an independent re-derivation that proves one specific change inert, so sharing code between them would weaken what they prove. `load_common` (`run_buffer_composition` / `run_causal_ensemble`) stays duplicated because sharing it would make `common` import the training package; and the four `kc23` aggregate `main` functions (6 lines each) are not worth a module.

## R13. Final review of what remained, and final checks (14 November 2026)

Reviewed and left as they are, with the reason:

- The four `kc23_*_job_gen` `append_rows` variants. Two append to the CSV and two rewrite it, the fieldname defaults differ (one includes `light`), the log prefixes differ, and the s3 variant also appends to a `depends_on` field. A shared helper would need a flag for each difference to save about 70 lines in scripts that generate the queue's job tables. `advc_rows` and `cdan_rows` differ in the command string and the expected-output column, so they stay separate too.
- The adabn and deep_coral CNN drivers, and `train_fold` against `train_model`: showing the outputs identical needs GPU training, and the KC23 queue is paused.
- `analyze_movement_errors` against `freq72_analysis`: the shared helpers are small and the two scripts write different tables.

Final checks on the R12 tree: full-tier regression 40 of 40 identical to the golden references (against the published files: 28 identical, 1 within the precision rule, 1 boundary at 9.5e-07 in a Freq-72 feature, 3 stale-text FAILs already listed as open decisions); KC23 pytest 649 passed, 7 skipped; `check_refs` 0 broken; `check_bootstrap` 0 flagged of 111; `import_smoke` 145 imported, the same 11 known false failures from scripts that replace stdout.

Docs updated: `REFACTOR_HANDOFF.md` (block table through R12, what comes next), `LAYOUT.md` (shared modules), `CODEBASE_MAP.md` (pointer to the current layout and counts).


## R14. Stale outputs refreshed, the unreferenced scripts resolved, GitHub brought up to date (29 November 2026)

- Stale outputs regenerated: `results/locus/p9_outcome.json` and `p9_verdict.md` (arm labels now `results/p9_atten_...`), `results/window_ablation/window_ablation_verdict.md` (plan path), and `figures/report_figs/new_experiments/frontier/optimization_journey_815.png` (hard-vote step from the result file, 0.795). The numbers in the p9 and window-ablation files did not change. The other five frontier figures re-render pixel-identical; their PNG bytes differ only in encoding, so the committed ones were kept.
- `REPRODUCE.md`: the hard-vote ensemble entry reads 79.5 (the result file gives 0.7948; the thesis text still printed 79.2 on this date and is to be updated by Enam). Section, table and figure numbers in `REPRODUCE.md` follow an earlier structure of the thesis and are to be re-synced once the thesis text is final.
- The 26 unreferenced scripts were checked against the thesis (`MSc Thesis v2.docx`, read only): embedded images compared byte for byte with the repository's figures, output-table numbers searched in the text, and each script's topic searched. 21 are listed in a new `REPRODUCE.md` section. Five have no trace in the thesis, in any document under `docs/`, or in any other script, and were moved out of the repository: `analyze_classical_compute` and `analyze_hyperparam_behavior` (exploratory subject-dependent sweeps; the thesis's own compute and tuning numbers come from other runs), `batch_save_plot` (raw-EMG plots, regenerable, gitignored), and `compute_ood_stats` and `make_demo_sessions` (MyoLens app preparation). Their output folders (`results/classical/compute_analysis`, `results/classical/hparam_analysis`) and the 182 MB of raw plots went with them. Everything is in `C:\dev\_pruned_from_emg_stride_thesis`, and the tag `pre-prune-2026-11-29` restores the repository state before the move.
- Found on the way: the thesis still embeds the old journey figure (to be updated by Enam), and `feature_set_comparison_bar.png` has no generating script in the repository (removed in `c48d62f`, 26 March 2026).
