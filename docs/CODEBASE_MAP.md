# Codebase map

The starting point for the refactor. Written on 7 November 2026 from commit `008037b` (`main`), by static
analysis of every file in `src/` (imports, definitions, CLI arguments, file paths) and by reading the core
modules. Counts are as of that commit; re-run the analysis before relying on a count that matters.

> Update, 14 November 2026: this map is the starting snapshot. After blocks R2 to R14 `src/` holds 219 scripts in
> role folders (`common` 15, `data` 8, `train` 7, `experiments` 41, `stats` 49, `compare` 14, `figures` 19,
> `checks` 12, `tools` 6, `deploy` 2, `kc23` 46). The 26 scripts left unreferenced in section 6.3 were resolved in R14: 21 are now in `REPRODUCE.md`, 5 were moved out of the repository. Sections 3 to 6 describe the flat layout and the duplication as found;
> `docs/LAYOUT.md` has the current layout and `docs/REFACTOR_LOG.md` what was merged since.

---

## 1. Where the work happens

| Folder | Branch | Role |
|---|---|---|
| `C:\dev\emg-stride-thesis` | `main` | The live repository. The KC23 queue runs from here. **Do not edit anything in it while the queue runs.** |
| `C:\dev\emg-stride-thesis-refactor` | `refactor` | A git worktree of the same repository, created from `008037b`. All refactor work happens here. |

The two folders share one `.git` (the worktree's history lives in the main repository), so the `refactor`
branch can be merged into `main` once the queue has finished and its results are committed. The worktree
holds only tracked files: the windowed `.npz` arrays, the raw recordings and the virtual environments are
not in it.

When the queue finishes, the plan is to come back, compare the refactor against what the queue produced,
and decide what to adjust before merging.

## 2. Ground rules for the refactor

**Precision.** Numbers must stay as close as possible to the version of record (v1.2.0) and to the outputs
already in `results/`.

- A value stored or reported to 3 or 4 decimal places must reproduce **exactly**.
- A value carried to 6 or more decimal places may differ **only in its last one or two digits**, and only
  if it still matches exactly once rounded to 4 decimal places and to the precision the thesis reports it at.
- A value stored to 5 decimal places is treated as exact.
- Any allowed difference must also be within 0.01% of the value, so small numbers (p-values, tiny
  variances) cannot change in a leading digit. A number written in scientific notation counts the
  decimals of its mantissa, so `1.5e-07` must reproduce exactly.
- "Stored to N decimals" is judged per CSV column. pandas writes floats at full precision using the
  shortest digits that round-trip, so a short-looking value such as `2.12e-10` can be a full-precision
  number. A column is full precision when any of its values shows 12 or more significant digits, and is
  then judged like a binary array (next point). Otherwise the column was rounded on purpose and the
  decimal rules above apply, at the most decimals any of its values shows.
- Full-precision values and arrays stored in binary (`.npz`, in-memory results) are judged by significant
  digits: agreement to about six significant digits, and the same 4-decimal rounding check.
- The rule is implemented in `tests/regression/precision.py`, which is the authority if this
  summary and the code ever disagree.
- Every difference that does occur is recorded in `docs/REFACTOR_LOG.md` with the file, the column, the old
  and new values, and the cause.
- No figure or reported number may move to a meaningful degree. If a change cannot meet this, it is not made.

**Byte-identity where the code already demands it.** The inertness gates (`w3_inertness`, `w4_inertness`,
`w5_inertness`, `p5p6_inertness`, `kc23_d0_inertness`) and the `--grid default` path of
`train_classical_loso.py` assert byte-identical output. They keep that standard.

**Interfaces stay put.** Script names, their CLI flags and their output file names are referenced by the job
CSVs in `jobs/`, the shell runners in `scripts/`, `REPRODUCE.md` and the test suite. A refactor moves logic
behind those entry points; it does not rename or remove them without a mapping recorded here.

**Environment.** Use the existing `.venv` in the main folder to run code; do not install or upgrade anything
in it. The GPU belongs to the queue while it runs, so verification runs are CPU-only and kept light.

**Commits** on the `refactor` branch are authored by Enam Ahorlu alone, with no co-author or session lines.

**Workflow.** One block at a time: do the block, report, tick it off, wait for the go-ahead.

---

## 3. Size and shape

- `src/`: 206 Python scripts, about 46,000 lines, flat on purpose because scripts import each other as siblings.
- `tests/kc23/`: 554 tests (`python -m pytest tests/kc23`). They cover the KC23 queue, gates and job generators only.
- `results/`: one folder per experimental arm (285 tracked in the worktree, 351 in the live folder).
- `data/windows/`: windowed arrays of about 450 MB each (not tracked); `data/features_out*/`: feature matrices (tracked).
- `REPRODUCE.md`: maps 55 of the scripts to thesis numbers.

| Role | Scripts | Lines |
|---|---|---|
| Data preparation (preprocessing, features, ENABL3S adapter) | 6 | 2.1k |
| Core trainers | 5 | 2.8k |
| Experiment drivers (`run_*`, `b8_*` and similar) | 58 | 13.8k |
| Statistics and analysis | 93 | 19.5k |
| Figures | 19 | 3.1k |
| Orchestration (queue, job builders, memory guards) | 15 | 3.6k |
| Inertness and verification checks | 10 | 1.2k |

Largest files: `kc23_queue.py` (903), `kc23_build_job_csvs.py` (835), `train_classical_loso.py` (748),
`preprocess_emg.py` (744), `train_classical_patched.py` (718), `train_cnn_loso.py` (636),
`freq72_analysis.py` (628), `run_full_pipeline.py` (608).

## 4. Data flow

```
data/raw/ (SIAT-LLMD, ENABL3S)
  -> preprocess_emg.py         bandpass 20-450 Hz, rectify, 50 ms envelope, 250 ms windows at 50% overlap,
                               60% label-purity rule  ->  data/windows/*.npz (X_raw, X_env) + meta CSV
  -> extract_features.py       Base-36 / Ext-54 / Freq-72 / Combined-81  ->  data/features_out/*.npz + meta
     (adapt_external_dataset.py does the same job for ENABL3S)
  -> trainers
       train_classical_loso.py   SVM / RF / HGB / KNN nested LOSO; inner GroupKFold; norm modes none,
                                 global, per_subject, robust; RFE / MI feature selection; --save-proba refit
       train_classical_patched.py  subject-dependent (5-fold) classical trainer
       train_cnn_loso.py         SimpleEMGCNN, plus most shared deep-learning utilities
       run_cnn_arch_loso.py      ResNet-SE and other architectures; train_fold; channel-occlusion instrumentation
       train_cnn_subjectdep.py   subject-dependent CNN
  -> experiment drivers        CORAL, AdaBN, Deep CORAL, adversarial alignment, causal / streaming normalization,
                               ensembles, alignment ladder, probes; they import trainer internals
  -> results/<arm>/            *_subjectwise.csv per model, proba/{MODEL}_sub{K:02d}.npz, run_config.json
  -> statistics scripts        Wilcoxon, paired Cohen's d, BCa CIs, Holm, the whole-thesis BH family
                               (recompute_unified_fdr_v8.py of record, v9 after it)
  -> figure scripts            figures/report_figs/, figures/rework/
```

Orchestration: `kc23_queue.py` is a resumable two-lane runner (one GPU job, one or two CPU jobs) that reads
`jobs/kc23_jobs_{gpu,cpu}.csv`, generated by `kc23_build_job_csvs.py`. Gates report through exit codes
(0 continue, 10 report, 20 escalate; anything else fails closed). `run_full_pipeline.py` is the older master
orchestrator for the original pipeline.

## 5. How scripts connect

1. **Sibling imports.** Scripts import functions from other scripts directly, which is why `src/` is flat.
2. **Subprocess by name.** The queue, `run_full_pipeline.py` and the orchestrators run `src/<name>.py` as strings.
3. **File contracts.** `results/<arm>/*_subjectwise.csv` (one row per held-out subject, `f1_macro`),
   probability files `{MODEL}_sub{K:02d}.npz` with keys `proba` and `y_true`, and the fixed label order
   `[DNS, STDUP, UPS, WAK]`. 119 scripts find the repository root with `Path(__file__).resolve().parents[1]`.

### Modules that act as libraries

| Module | Importers | What they take |
|---|---|---|
| `train_cnn_loso` | ~20 | `LABELS`, `WindowsDataset`, `normalize_label_to_str`, `choose_val_subjects`, `per_subject_zscore_3d`, `augment_batch`, `evaluate`, `compute_train_norm`, `apply_norm`, `class_weights_from_y` |
| `cnn_architectures` | 19 | `build_model`, `count_params` |
| `window_ablation_stats` | 18 | `bca_ci`, `cohens_d_paired`, `holm` (a statistics library inside a script named for one experiment) |
| `kc23_stats_common` | 17 | `write_no_outcome_verdict`, `print_gate_header`, `paired_test`, `require_complete`, `read_subjectwise` |
| `train_classical_loso` | 16 | `load_features_npz`, `encode_labels`, `per_subject_zscore` |
| `run_streaming_norm_loso` | 12 | `per_subject_transductive`, `normalise_test_subject`, `TIME_COL_CANDIDATES` |
| `analyze_between_subject_variance` | 8 | `load_data`, `LABELS`, `SEED`, `RUNGS`, the rung functions, `stratified_subsample`, `rbf_mmd2` |
| `run_cnn_arch_loso` | 8 | `train_fold`, `evaluate_with_proba`, `instrument_fold` |
| `run_config_dump` | 6 | `dump_run_config` (provenance, imported lazily) |
| `stats_lib` (new, block 3) | 34 | the 28 statistics-helper variants (BCa CIs, Holm, paired Cohen's d, Wilcoxon wrappers, `paired_test`), each imported under its old name |
| `kc23_run_loader` | 5 | `load_run`, `read_config` |

`cnn_architectures` and `train_cnn_loso` import each other (the second import is deferred inside a function).

### Scripts on the live KC23 path (64)

48 scripts are run directly by the job tables, and 16 more are pulled in through imports. Until the queue
finishes, these are the scripts whose `main` copies must not change:

adapt_external_dataset, analyze_between_subject_variance, b8_cnn_sd, b8_movement_blocked_sd,
check_rung4_robustness, cnn_architectures, ensemble_v2_combine, extract_features, kc23_c2_whitening_stats,
kc23_c3_merge_proba, kc23_c3_tuning_stats, kc23_c4_extract_rich, kc23_c4_feature_stats, kc23_c5_cnn_job_gen,
kc23_c5_leak_stats, kc23_c6_geometry, kc23_c6_ladder_stats, kc23_d1_aggregate, kc23_d1_ensemble,
kc23_d1_replicate_stats, kc23_d2_aggregate, kc23_d2_reliance_stats, kc23_d3_aggregate, kc23_d3_axis_stats,
kc23_d4_aggregate, kc23_d4_invariance_stats, kc23_d5_aggregate, kc23_d5_replication_stats,
kc23_d6_advc_job_gen, kc23_d6_aggregate, kc23_d6_cdan_job_gen, kc23_d6_retry_job_gen, kc23_d6_stage2_job_gen,
kc23_d6_stats, kc23_invariance_common, kc23_run_loader, kc23_s1_scripted_stats, kc23_s2_f0_feasibility,
kc23_s2_predictions, kc23_s2_transition_table, kc23_s2_transitions, kc23_s2b_window_trade, kc23_s3_benchmark,
kc23_s3_inventory, kc23_stats_common, run_adabn_cnn_loso, run_adv_align_loso, run_alignment_ladder_loso,
run_buffer_composition, run_causal_ensemble, run_classcond_probe_ladder_v2, run_cnn_arch_loso,
run_cnn_calibration_loso, run_config_dump, run_deep_coral_align_loso, run_deep_coral_cnn_loso, run_lda_loso,
run_nonlinear_probe_ladder, run_scripted_supervised, run_streaming_norm_loso, run_within_subject_baseline,
train_classical_loso, train_cnn_loso, train_cnn_subjectdep

On the `refactor` branch these can be changed freely; the constraint is on merging back.

---

## 6. Findings that shape the refactor

### 6.1 Duplication

- 116 function names are defined in more than one file; 61 of those copies are AST-identical.
- Statistics helpers were the worst case. Block 3 moved all 55 copies into `src/common/stats_lib.py` as 28
  behavioural variants (see `docs/REFACTOR_LOG.md`); the counts below describe the code before that:
  - `holm`: 16 copies in 11 variants; the two-test `holm2`: 5 more copies in 3 variants.
  - Bootstrap CIs (`bca_ci`, `bca`): 14 copies. Two seeding schemes coexist: a fixed seed (42, in
    `kc23_stats_common` and `window_ablation_stats`) and a seed derived from a hash of the data
    (`run_aonly_ensemble`, `run_causal_smoothing`, `compare_*`, `critique_stats` and others). The clamp on
    the bias-correction proportion also differs (`1/n_boot` against `1e-4`). Merging these into one function
    is only safe if each call keeps its own seeding and clamp, or if the shift is checked against the
    precision rule.
  - Paired Cohen's d (`cohens_d_paired`, `cohen_dz`, `d_paired`): about 15 copies.
  - Wilcoxon wrappers: 3 copies.
- Loader helpers repeated across scripts: `pick_first_existing_column`, `encode_labels`, `find_status_column`,
  `build_paths`, `load_classical_subjectwise`, `load_cnn_subjectwise`, `build_search`, `load_arm`.
- Two classical trainers (`train_classical_loso` for LOSO, `train_classical_patched` for subject-dependent)
  with parallel copies of the same helpers.
- Near-duplicate script families: `make_new_result_figs`, `2`, `3`; `make_frontier_figs` and `_cd`;
  `make_deeptier_figs` and `_cd`; `rescore_streaming_buffer` and `_v2`; `run_classcond_probe_ladder` and
  `_v2`; `recompute_unified_fdr_v8` and `_v9`; `run_classical_featsel_loso` and `_globnorm_loso`;
  `run_cnn_augmentation_loso` and `run_cnn_aug_globnorm_loso`; the four `*_inertness` scripts share a
  `fingerprint` helper in three variants; the four `kc23_*_job_gen` scripts share `append_rows` and `build_rows`.
- Block 10 (8 November 2026): most of these families turned out to be separate work with similar names
  (12% to 38% shared lines) and stay. The two `globnorm` orchestrators are now thin wrappers of their
  per-subject siblings; the rank-correlation helper of `p2`, `p8` and `p9` is in `stats_lib`. See
  `docs/REFACTOR_LOG.md`, block 10.

### 6.2 Performance hotspots

- `extract_features.extract_features` looped over every window in Python (about 26,000 windows by 9 channels)
  and computed the FFT three times per channel. Block 4 batched it (Freq-72 15.5 s to 3.6 s in the sandbox,
  byte-identical); entropy alone is still per window.
- `preprocess_emg.window_trial` sliced pandas frames with `.iloc` once per window, then converted to NumPy.
  Block 5 converts once and slices arrays (2.12 s to 0.61 s on subjects 1 to 3, byte-identical).
- Every bootstrap CI was a 10,000-iteration Python loop, repeated across hundreds of comparisons. Block 6
  draws them as one array of shape `(n_boot, n)`; `Generator.choice` gives the same stream either way
  (shown in `docs/REFACTOR_LOG.md`), and the results are byte-identical.
- Very long `main()` functions: `train_classical_loso.main` alone runs from line 251 to 743.

### 6.3 Clutter and hygiene

- 29 scripts are referenced nowhere (no document, test, job, shell runner or other source file):
  analyze_classical_compute, analyze_hyperparam_behavior, analyze_subject_difficulty, analyze_subject_metadata,
  b8_consolidate, batch_save_plot, compare_easy_hard_confusion, compare_feature_sets_4way,
  compare_feature_sets_loso, compute_ood_stats, d2e_analysis, dataset_balance_analysis, generate_gap_plots,
  generate_subject_line_plots, investigate_e1_icc_finding, make_alignment_ladder_fig, make_causal_ensemble_fig,
  make_deeptier_figs, make_demo_sessions, make_gap_figure, merge_plot_generalization, parity_finalize,
  plot_window_comparison, report_dataset, run_classical_featsel_globnorm_loso, run_cnn_aug_globnorm_loso,
  run_cnn_norm_ablation_loso, validate_npz, w5_inertness.
  "Referenced nowhere" is not the same as unused: some may have produced thesis outputs by hand. Each needs a
  check against `REPRODUCE.md`, the thesis and `docs/` before it moves to `archive/`.

  **Block 9 check (8 November 2026).** Rerun on `refactor` and on `main` (five KC23 commits later): still 29, and
  still named nowhere except this map, the generated `docs/Codebase_Documentation.html`, one provenance comment in
  `stats_lib` and one `.gitignore` comment. But most of them are the only record of how a committed output was made,
  so "referenced nowhere" mostly means "missing from `REPRODUCE.md`":

  | Group | Scripts | Evidence |
  |---|---|---|
  | Figures in `figures/report_figs/` (9) | compare_feature_sets_4way, compare_feature_sets_loso, generate_gap_plots, generate_subject_line_plots, make_alignment_ladder_fig, make_causal_ensemble_fig, make_deeptier_figs, make_gap_figure, plot_window_comparison | every figure they write is committed; `make_gap_figure` calls itself Results Figure 4.14; `alignment_ladder.png` is cited in `EXPERIMENT_PLAN_PROBE.md` |
  | Committed result files (9) | analyze_classical_compute, analyze_hyperparam_behavior, analyze_subject_difficulty, b8_consolidate, d2e_analysis, investigate_e1_icc_finding, merge_plot_generalization, parity_finalize, report_dataset | outputs present in `results/`; `PARITY_REPORT.md` (from `parity_finalize`) is cited in `REPRODUCE.md`, the `b8_sd` outputs in `RUN_QUEUE_REPORT.md`, `error_analysis/subjects` in `REPRODUCE.md` |
  | Experiment orchestrators (3) | run_classical_featsel_globnorm_loso, run_cnn_aug_globnorm_loso, run_cnn_norm_ablation_loso | their result folders exist (the four `loso_freq_*_globnorm` folders in the live folder only); `cnn_loso_norm_persubj` is cited in `REPRODUCE.md` |
  | Checks and tools (3) | w5_inertness, validate_npz, batch_save_plot | the W-5 inertness gate (its pass is cited in `EXPERIMENT_PLAN_CD_PARITY.md`); the window-archive checker; `.gitignore` says the 183 MB of raw-EMG plots regenerate from `batch_save_plot` |
  | MyoLens deployment (2) | compute_ood_stats, make_demo_sessions | write deployment artefacts outside the repository; siblings of `prepare_deployment_artifacts` and `verify_onnx_equivalence` |
  | No surviving output (3) | analyze_subject_metadata, dataset_balance_analysis, compare_easy_hard_confusion | their default output folders exist in neither folder and the thesis has no trace of them; **moved to `archive/scripts/` in block 9** |

  Checked against the thesis (`MSc Thesis v2.docx`): `plot_window_comparison` writes Figure A.2 and
  `compare_feature_sets_4way` the numbers of Appendix A.2, neither named in `REPRODUCE.md`. The other 26 stay;
  adding them to `REPRODUCE.md` is Enam's decision. `src/` now holds 203 scripts.
- 48 scripts have no `if __name__ == "__main__":` guard, so importing one runs it.
- `d2e_contrasts.py` begins with a UTF-8 byte-order mark; Python runs it, but `ast` and some tools reject it.
- `src/__pycache__/` (1.2 MB) sits in the source folder.

### 6.4 Test coverage

The 554 tests protect the KC23 layer (queue state, gates, job tables, fail-closed behaviour). Preprocessing,
feature extraction and the trainers have no unit tests; they are protected only by the inertness scripts.
The refactor therefore needs a regression harness first: a script that recomputes selected outputs with the
refactored code and compares them with the files already in `results/` and `data/features_out/` under the
precision rule.

---

## 7. Progress

## 7. Notes for merging back

- Line endings. The worktree was checked out by Windows git, so its files have CRLF endings, while the
  live folder's copies are LF (154 of the 206 scripts differ in this way only; none differs in content,
  checked on 7 November 2026). Python treats both the same and git normalizes on commit, so this is not a
  change to the code. Compare the two folders with line endings ignored.
- The live folder keeps receiving KC23 commits (status notes, job tables). Merge `main` into `refactor`
  before merging back, and rerun the regression check after that merge.

## 8. Progress

| Block | What | Status |
|---|---|---|
| 1 | Create the `refactor` worktree; write this map | done, 7 Nov 2026 |
| 2 | Regression check (`tests/regression/`); baseline captured from `refactor-base`; check verified against planted changes | done, 7 Nov 2026 |
| 3 | Statistics helpers: 55 copies into `src/common/stats_lib.py` as 28 variants, call sites import their own variant under the old name | done, 7 Nov 2026 |
| 4 | Feature extraction batched across windows, one shared FFT; byte-identical on the full set; full-extraction golden references captured first | done, 7 Nov 2026 |
| 5 | Windowing in `preprocess_emg.window_trial`: arrays converted once and sliced per window (2.12 s to 0.61 s on subjects 1 to 3, byte-identical); the 1,805 against 1,804 window finding explained (label alignment ties, see `docs/REFACTOR_LOG.md`) and fixed with a stable sort, so preprocessing reproduces the published archive's windows | done, 8 Nov 2026 |
| 6 | Bootstrap CIs: the five BCa variants in `stats_lib` draw their resamples as one array; random stream and results byte-identical; about 20 times faster per CI | done, 8 Nov 2026 |
| 7 | `p9_attenuation_stats`: golden reference captured in pieces; the shuffle-null, subject-swap and bootstrap loops rank once and use `np.corrcoef` on ranks (about 13 min to 35 s, byte-identical) | done, 8 Nov 2026 |
| 8 | `p2_rank_transfer_stats`, `p8_informativeness_stats`: regression cases and golden references added; same rank-once loops as block 7 (152 s to 10 s, 43 s to 11 s, byte-identical) | done, 8 Nov 2026 |
| 9 | The 29 unreferenced scripts: checked against both folders and the thesis (section 6.3); 3 with no surviving output moved to `archive/scripts/`, 26 kept | done, 8 Nov 2026 |
| 10 | Near-duplicate scripts: surveyed; the two `globnorm` orchestrators made thin wrappers (commands and output identical); rank-correlation helper into `stats_lib`; the other families are separate work and stay | done, 8 Nov 2026 |
