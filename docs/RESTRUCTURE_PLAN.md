# Restructure plan

Written 13 November 2026 for the `refactor` branch (worktree `C:\dev\emg-stride-thesis-refactor`). Nothing here
touches `C:\dev\emg-stride-thesis` (`main`). The merge back waits until KC23 has finished.

Enam asked for three things beyond the speed and duplication work of blocks 1 to 10: group the scripts into
subfolders, merge scripts that overlap, and shorten scripts that are longer than they need to be, each only
with a justification. Blocks 3, 9 and 10 did part of the second. Nothing has been done on the first or third.

## 1. What binds the flat layout (measured on `ece64fe`)

| Binding | Size | Consequence of moving a script |
|---|---|---|
| Sibling imports (`from stats_lib import ...`) | 38 modules are imported by other scripts; `stats_lib` 36 importers, `train_cnn_loso` 20, `cnn_architectures` 19, `window_ablation_stats` 18, `kc23_stats_common` 17 | the import line must change |
| Scripts named in job tables, shell runners, tests and `REPRODUCE.md` | 112 distinct scripts; 52 references in `jobs/`, 18 in `scripts/`, 54 in `tests/`, 55 in `REPRODUCE.md` | every reference must be rewritten |
| Repository root found as `Path(__file__).resolve().parents[1]` | 117 scripts | one more level of folder means `parents[2]` |
| `sys.path` edits | 17 scripts | each needs review |
| Script paths built as strings by generators and the queue (`{PY} src/<name>.py ...`) | the job generators and `kc23_queue.py` | the strings must change in the generator, then the CSVs be regenerated |
| `importlib` loading by file path | `kc23_d1_replicate_stats` loads `kc23_d1_mixedlm` | path constant must change |

The flat layout was a deliberate choice, not an accident: it is the cheapest way to let scripts import each other
and be run by name. The cost of leaving it is a folder nobody can read. The cost of changing it is the table above.
Because the merge waits for KC23, the cost is affordable: the live queue never sees a half-moved tree.

## 2. Target layout

`src/` keeps its name. Inside it, one folder per role, using the roles in `docs/CODEBASE_MAP.md` section 3.
First proposal for every script is in `docs/restructure/file_map_proposed.csv` (204 rows, rule-based; Enam reviews it
before block R3).

| Folder | Holds | Scripts |
|---|---|---|
| `src/common/` | pure libraries with no command line: `stats_lib`, `cnn_architectures`, `kc23_stats_common`, `kc23_run_loader`, `kc23_invariance_common`, `run_config_dump` | 6 |
| `src/data/` | preprocessing, feature extraction, the ENABL3S adapter, archive checks | 7 |
| `src/train/` | the four core trainers, `run_full_pipeline`, latency measurement | 6 |
| `src/experiments/` | the `run_*` and `b8_*` experiment drivers | 40 |
| `src/stats/` | statistics and analysis scripts (`p*`, `w*`, `g*`, `d2*`, `recompute_*`, `analyze_*`, `compute_*`, the `run_*_analysis` scripts) | 50 |
| `src/compare/` | `compare_*` and `rescore_*` | 13 |
| `src/figures/` | `make_*`, `plot_*`, `generate_*` | 21 |
| `src/checks/` | inertness gates (including the KC23 D0 pair), `verify_*`, `check_*` | 11 |
| `src/kc23/` | `queue/` (2), `jobgen/` (8), `stats/` (32) | 42 |
| `src/tools/` | memory guards, `status`, run manifest, best-parameter rebuild | 5 |
| `src/deploy/` | MyoLens artefacts, including `compute_ood_stats` | 3 |

Trainers that other scripts import as libraries (`train_cnn_loso` 20 importers, `train_classical_loso` 16,
`run_streaming_norm_loso` 12, `run_cnn_arch_loso` 12, `analyze_between_subject_variance` 9,
`window_ablation_stats` 18) stay in their role folder and are imported by package path
(`from train.train_cnn_loso import ...`). Splitting their library parts out is a block R5 candidate, not part of the move.

Map review (13 November 2026, adversarial pass over the first proposal): 18 placements changed.
The first proposal left libraries inside `kc23/stats`, `stats` and `train`, which contradicted section 3; it put the
D0 inertness pair and two general memory guards under `kc23/queue` although neither belongs to the queue; and it
filed analyses named `run_*` as experiments. The file `docs/restructure/file_map_proposed.csv` is the reviewed version.

Two folders deserve a second look in R3: `stats/` is the largest (49) and mixes per-experiment statistics with the
thesis-wide statistics (`recompute_unified_fdr_v8`, `window_ablation_stats`); `experiments/` could split by theme
(alignment, normalization, ensembles, probes). Splitting is cheap once the mechanism below works.

## 3. How imports and entry points keep working

Chosen mechanism: scripts stay runnable as `python src/<folder>/<name>.py`, so job tables, shell runners and
`REPRODUCE.md` keep their form and only the path inside them changes.

- Every script that imports another project module gets one bootstrap line that puts `src/` on `sys.path`, and its
  imports become package imports (`from common.stats_lib import holm`). About 110 scripts.
- `parents[1]` becomes `parents[2]` (`parents[3]` inside `src/kc23/<sub>/`). Mechanical, and checked by the reference checker.
- Rejected: `python -m` entry points (changes every command in 52 job rows and the generators), a `pip install -e`
  package (installing into the main venv is not allowed), and stub files left at the old paths (the flat folder stays).
- Rejected: leaving the old paths as compatibility stubs. The merge happens after KC23, so no consumer needs them.
  `docs/LAYOUT.md` gets an old-path to new-path table instead, because older handoffs name old paths.

## 4. Blocks

Each block ends with the reference checker clean, the regression check run, a log entry, and a stop for Enam's go-ahead.

| Block | What | Check |
|---|---|---|
| R0 | Main-venv baseline: golden references captured from `refactor-base` in the environment of record, then the refactored code checked against them | 30 cases identical or `WITHIN_RULE`, logged |
| R1 | Tooling only, no script moves: `check_refs.py` (every script reference in `src`, `jobs`, `scripts`, `tests`, `docs`, `REPRODUCE.md` resolves; reports dynamic references it cannot resolve), `apply_map.py` (dry run first), the reviewed file map | checker reports 0 broken on the current tree |
| R2 | `src/common/`: move the 6 pure libraries and rewrite every import of them | checker; regression `standard`; `python -m pytest tests/kc23` |
| R3 | Move one folder per sub-step, easiest first: `deploy`, `figures`, `compare`, `checks`, `data`, `train`, `stats`, `experiments`, `kc23` last | after each: checker, import smoke test (every script compiles and every import resolves), regression |
| R4 | Rewrite references outside `src` (job generators then regenerated CSVs, shell runners, tests, `REPRODUCE.md`, `docs/`), `docs/LAYOUT.md` old-to-new table | regenerated job CSVs equal the old ones except for the path column; KC23 tests |
| R5 | Justified merges and shortening, one candidate at a time (section 5) | per-candidate evidence in the log |
| R6 | Merge `main` into `refactor`; rerun everything; then the merge back, after KC23 | full regression in the main venv |

R1 to R4 move no logic, so the regression check is a guard against broken wiring, not against changed numbers.
Moving a file changes no byte of its code except import and path lines; each block's diff is checked to show only those lines.

Limits stated plainly: the regression harness imports functions by module name, so `unit_cases.py` is updated
in R2 (recorded in the log, per its interface contract). Scripts without a `__main__` guard (48 of them) run when
imported, so the import smoke test uses `ast` and `compileall`, not `import`. Paths assembled at run time from
pieces cannot be found by a text search; the checker lists them and each is read by hand.

## 5. Long scripts: what the investigation found

Method: for the 22 longest files, function count, longest function, lines duplicated in another file (AST-identical
bodies of 8 or more lines), argument count. Verdict for now is from structure alone; a candidate gets a
line-level read before any edit, and an edit needs its evidence in the log first.

| Script | Lines | What makes it long | Preliminary verdict |
|---|---|---|---|
| `kc23_queue` | 902 | 36 functions, longest 117 lines, 69-line docstring; fail-closed runner logic, no duplication | stays whole; live KC23 path |
| `kc23_build_job_csvs` | 834 | about 560 code lines of declarative arm tables (6 functions, none over 8 lines); its docstring says the table is code on purpose, so every job row is auditable | stays whole; grouped only |
| `preprocess_emg` | 750 | `build_full_dataset` 177, `main` 157, `window_trial` 83; no duplication | stays; splitting `main` is readability only and optional |
| `train_classical_loso` | 747 | one 493-line `main` (nested LOSO loop, normalization modes, feature selection, saving) around 12 helpers | candidate: split `main` into stages, no line saved. Covered by the four SVM fold cases. Justified only as readability; Enam decides |
| `train_classical_patched` | 717 | `eval_subject_dependent_cv` 190, `main` 251; repeats `pick_first_existing_column`, confusion saving and loaders of `train_classical_loso` | candidate for a real merge: shared helpers into `common/`. Justified by duplication |
| `train_cnn_loso` | 635 | `main` 325, `augment_batch` 104; also acts as a library for about 20 importers | candidate: library functions into `common/cnn_core`, trainer script keeps `main`. Justified by the 20 importers |
| `freq72_analysis` | 614 | straight-line analysis at module level, five small functions; importing it runs it | stays; wrapping in `main()` is hygiene, no length change |
| `run_full_pipeline` | 607 | old master orchestrator, `phase6_compare` 143 | read first: check whether anything still calls it |
| `plot_emg_gait` | 590 | `plot_emg_with_gait` 149, `get_status_and_colours` 85 | plotting detail; stays |
| `compare_all_optimizations` | 574 | three plot builders of 124 to 137 lines, six loaders that repeat loaders in other scripts | candidate: shared results loaders into `common/results_io`. Justified by duplication |
| `run_cnn_arch_loso` | 494 | `instrument_fold` 220; imported by 8 | stays; instrumentation is the content |
| the rest of the top 22 | 450 to 540 | one long `main` each, no duplicated bodies | stay |

So the evidence supports a small number of real merges (shared loaders, shared trainer helpers, the two libraries hiding
inside trainers) and no across-the-board shortening. Most of the length is content. I will not shorten a script
to hit a number.

## 6. Risks found in review

- `tests/kc23` inserts `src` on `sys.path` and imports modules by bare name; those imports change in R2 and R4.
- `scripts/kc23_queue_task.ps1` and the `KC23Queue` scheduled task name a queue path. After the merge the task's command
  line must be checked and reinstalled by Enam; the plan does not touch the live task.
- Run-time provenance strings in `results/*/run_config.json` name old script paths. They are history and stay.
- Package names (`common`, `data`, `stats`, `train`) sit on `sys.path[0]` with the script's own folder first; each is
  checked against installed packages by the import smoke test.

## 7. What this plan will not do

- Rename a script, change a CLI flag or change an output file name. Folders change; names stay.
- Touch `C:\dev\emg-stride-thesis` or any KC23 output.
- Change `results/`, `figures/` or `data/` contents.
- Claim a block is done without the checker, the regression run and a log entry.
