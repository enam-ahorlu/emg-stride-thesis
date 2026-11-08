# Refactor handoff

Written 8 November 2026, at a pause in block 5, so the refactor can continue in a new session.
Read this first, then `docs/CODEBASE_MAP.md` (ground rules in section 2, progress at the end),
`docs/REFACTOR_LOG.md` and `tests/regression/README.md`.

## Where things are

| What | Where |
|---|---|
| Refactor worktree (all work happens here) | `C:\dev\emg-stride-thesis-refactor`, branch `refactor` |
| Live repository (KC23 queue runs from it; do not edit) | `C:\dev\emg-stride-thesis`, branch `main`; it was at `008037b` when the refactor began and keeps receiving KC23 status commits (`d01566f` on 8 November) |
| Baseline tag | `refactor-base` = `008037b` |
| Golden references | `_regress/golden/linux/` in the worktree (gitignored); manifest `tests/regression/golden_manifest.json` |

Commits on `refactor` so far: `97e3cc8` (map), `abc34c5` (regression check), `369af04` (block 3,
statistics helpers into `src/stats_lib.py`), `77f7c2a` (block 4, batched feature extraction), and the
commit that adds this file (block 5 preparation).

## Working rules carried over

- One block at a time: do it, report, tick it off, wait for Enam's go-ahead.
- No em dashes in anything written, documents or chat.
- Commits authored by Enam Ahorlu alone, with no co-author or session lines.
- Run git with the native Windows git (PowerShell on the machine), never over the Linux mount: git
  over the mount leaves lock files it cannot delete. Read-only use (`git rev-parse`) is harmless.
- Deleting files over the mount is not permitted; the harness was written so it never needs to.
- Do not touch `C:\dev\emg-stride-thesis` while the KC23 queue runs. Read its untracked data only.
- Precision rule and verification standard: `docs/CODEBASE_MAP.md` section 2; enforced by
  `tests/regression/precision.py`. Every change so far has been byte-identical.

## How the checks are run

The checks run in the Linux sandbox, because the Windows machine's commit charge is nearly full while
the queue runs (38 of 42 GB on 7 November). The sandbox is a fixed 4 GB VM whose memory is already
reserved, so it costs the queue nothing. Constraints learned the hard way:

- Each sandbox command is cut off after about three minutes, and background processes die when a
  command ends. Run cases a few at a time with `--cases`; the manifest is saved after every case.
- The golden references were captured with these sandbox versions: numpy 2.2.6, scipy 1.15.3,
  pandas 2.3.3, scikit-learn 1.7.2, PyWavelets 1.8.0, torch 2.14.1+cpu (CPU wheel from
  `https://download.pytorch.org/whl/cpu`), Python 3.10.12. A new session's sandbox may not have
  them. Install exactly these (`pip install --user ...==...`), or, if that is not possible, recapture
  the golden references from a checkout of `refactor-base` before checking any refactored code.
  Comparing code captured under one set of versions with code run under another is not a valid check.
- Sandbox setup used on 7 November (all on the sandbox's local disk, which may not persist):
  - `export REGRESS_SANDBOX=$HOME/regress_sandbox`, then
    `python3 tests/regression/run_regression.py sandbox` repeated until it reports completion (the
    mirror is about 440 MB and copies over the mount in several passes). After that use `--skip-mirror`.
  - Raw recordings for subjects 1 to 3 copied to `$HOME/rawsub/Sub0{1,2,3}/{Data,Labels}/` (224 MB)
    from `C:\dev\emg-stride-thesis\data\raw\SIAT_LLMD20230404`, and `export REGRESS_RAW_SIAT=$HOME/rawsub`.
- The final check in the main Windows venv (the environment of record) is deferred until the queue
  has finished: capture there from `refactor-base`, then check the refactored code, before merging.

## Block 5: where it stopped

Goal: speed up `preprocess_emg.window_trial`, which slices pandas frames once per window.

Done:
- Profile, one subject, four movements: `window_trial` 1.01 s, reading the CSVs 0.77 s, label
  alignment 0.08 s, bandpass and envelope 0.11 s. Over 40 subjects that is about 40 s of windowing per
  full preprocessing run. CSV reading is left alone on purpose: faster parsers can round a float
  differently in the last bit.
- New regression case `preprocess_s1to3`: re-windows subjects 1 to 3 from the raw recordings with the
  published 250 ms archive's settings, and compares with those subjects' rows of the published archive
  (streamed out of it, never loaded whole). Harness additions: `{RAW_SIAT}` placeholder
  (`REGRESS_RAW_SIAT`), `stream_rows`, `published_subset`, and output folders created for explicit cases.
- Golden reference captured for `preprocess_s1to3` on `preprocess_emg.py` identical to `refactor-base`.

Finding explained (8 November 2026; details in `docs/REFACTOR_LOG.md`, baseline notes): duplicated
timestamps at label transitions plus the non-stable default sort in `align_labels_to_data_by_time`. A
stable sort reproduces the archive exactly for all 40 subjects. No published number is affected.
Reported to Enam, who left the call to Claude; the sort was made stable in its own commit and the
`preprocess_s1to3` golden reference recaptured (old one kept). The original note follows.

Open finding (report to Enam before going further; it concerns the published data, not the refactor):
the unmodified code produces 1,805 windows for subjects 1 to 3 where the published archive has 1,804.
The one extra window is subject 1, DNS, `t_start` 10.371875 s, label confidence exactly 0.6, which is
the `min_label_conf` threshold; the code keeps a window unless confidence is below 0.6. Every other
window matches. Likely causes to check: the confidence for that window coming out marginally below 0.6
when the archive was built (a different pandas or numpy version in the label alignment or the
majority count), or a different alignment of one sample's label at a boundary. Next step: recompute
that window's label counts under the sandbox and, once the queue allows, under the main venv. This does
not block the refactor itself, because the refactor is checked against the golden reference
(unmodified code, same environment), not against the published archive.

Decision (Enam, 8 November): investigate the finding first, then do the windowing change. Plan:
1. Recompute subject 1 DNS at `t_start` 10.371875 s step by step in the sandbox: the aligned Status
   values in the window, the majority count, and the confidence as a float (`repr`, to see whether it is
   0.6 exactly or 0.6 plus or minus one unit in the last place). Do the same for every window of subjects
   1 to 3 whose confidence lies within 1e-9 of 0.6, to see whether this is the only knife-edge case.
2. Find which step could tip it in the environment that built the archive (15 January 2026, per the
   archive's file date): the label alignment (`merge_asof` with nearest and a half-sample tolerance),
   `majority_label_with_conf`, or the time-based sample count. Check the git history of
   `preprocess_emg.py` for changes to these since January.
3. When the queue allows, repeat step 1 in the main Windows venv, which is likely closer to the
   environment that built the archive.
4. Report the cause to Enam with the evidence, and say whether any thesis number could be affected
   (one window out of 26,347 at the threshold; the trained models used the published archive, so their
   numbers stand as published either way). Escalate rather than decide anything that changes a claim.

Then the windowing change (done 8 November 2026, see `docs/REFACTOR_LOG.md`):
1. Rewrite `window_trial` to convert the filtered and envelope frames to float32 arrays once and slice
   arrays per window, keeping `majority_label_with_conf` on the Status Series slice so its tie-breaking
   is unchanged. The float32 cast is elementwise, so whole-array conversion then slicing gives the same
   values.
2. Require `preprocess_s1to3` and `unit_preprocess` identical to the golden reference; time before and
   after; log in `docs/REFACTOR_LOG.md`; update the map; commit.

## Sandbox state on 8 November

The sandbox's local disk was empty at the start of the 8 November session. Reinstalled: scipy 1.15.3,
scikit-learn 1.7.2, PyWavelets 1.8.0 (numpy 2.2.6 and pandas 2.3.3 were present). Raw recordings for
subjects 1 to 3 copied to `$HOME/rawsub` again. Later the same day: torch 2.14.1+cpu and pytest installed,
and the regression mirror rebuilt (the mount is slow per file; copying in parallel with `xargs -P 16 cp`
is much faster than `run_regression.py sandbox`).

## Still deferred

- Every case in the main Windows venv, after the queue.
- Merging back: merge `main` into `refactor` first (the queue keeps committing), rerun the check, then
  merge. Worktree files have CRLF endings and the live copies LF; content is identical (see the map).
- Possible later blocks (bootstrap loops done in block 6, `p9_attenuation_stats` in block 7; `p2_rank_transfer_stats`
  and `p8_informativeness_stats` have the same `spearmanr`-per-draw pattern): the 29 unreferenced scripts
  (each checked before archiving), and the near-duplicate script families listed in the map.
