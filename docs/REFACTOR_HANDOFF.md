# Refactor handoff

Rewritten 13 November 2026, after block 10, so the work can continue in a new session. Every block the
map planned is done; what remains is checking in the main Windows venv and merging back. Read this
first, then `docs/CODEBASE_MAP.md` (ground rules in section 2, progress table at the end),
`docs/REFACTOR_LOG.md` (every change, every check, every baseline finding) and `tests/regression/README.md`.

## Where things are

| What | Where |
|---|---|
| Refactor worktree (all work happens here) | `C:\dev\emg-stride-thesis-refactor`, branch `refactor`, last commit `9e5dffd` |
| Live repository | `C:\dev\emg-stride-thesis`, branch `main`, at `134c2ec` on 13 November (six KC23 commits after `refactor-base`) |
| Baseline tag | `refactor-base` = `008037b` |
| Golden references (sandbox) | `_regress/golden/linux/` in the worktree (gitignored); manifest `tests/regression/golden_manifest.json` |
| The thesis | `C:\Users\enama\OneDrive\Desktop\Documents\MSc CS\FInal Project\01_Thesis\MSc Thesis v2.docx` (27 September 2026, the latest version); a session needs folder access to `01_Thesis` to read it |

KC23 queue state on 13 November: paused since 8 November at 22:12 on Enam's instruction. The
`KC23Queue` scheduled task is Disabled, no project Python process is running, and commit charge is
27.4 of 40.9 GB. The pause note in `docs/kc23/KC23_STATUS_NOTES.md` (commit `134c2ec`) says what was
kept, what was lost, and how to resume (including raising the two SVM jobs to Normal by hand and
restarting the memory logger). Resuming is Enam's decision, not the refactor's.

## Blocks done

| Block | Commit(s) | What |
|---|---|---|
| 1 | `97e3cc8` | worktree and codebase map |
| 2 | `abc34c5` | regression harness (`tests/regression/`), baseline captured from `refactor-base` |
| 3 | `369af04` | 55 statistics-helper copies into `src/common/stats_lib.py` as 28 variants |
| 4 | `77f7c2a` | feature extraction batched (Freq-72 15.5 s to 3.6 s) |
| 5 | `9463f24`, `6f02298` | `window_trial` slices arrays (2.12 s to 0.61 s); label alignment sort made stable, so preprocessing now reproduces the published archive's windows for all 40 subjects |
| 6 | `afe9665` | bootstrap CIs drawn as one array (about 20 times faster per CI) |
| 7 | `3cae91d` | `p9_attenuation_stats` rank-once loops (about 13 min to 35 s); its golden reference captured in pieces |
| 8 | `93554d9` | the same for `p2_rank_transfer_stats` (152 s to 10 s) and `p8_informativeness_stats` (43 s to 11 s); both added as regression cases |
| 9 | `dc9d859`, `08de015` | the 29 unreferenced scripts checked against both folders and the thesis; 3 archived, 26 kept |
| 10 | `9e5dffd` | near-duplicates: the two `globnorm` orchestrators made thin wrappers; one rank-correlation helper in `stats_lib`; the other families left, with reasons |

Every change is byte-identical to the golden reference in the sandbox except the deliberate stable sort
(block 5), whose output now equals the published archive. Details and evidence are in the log.

## Working rules

- One block at a time: do it, report, tick it off, wait for Enam's go-ahead.
- No em dashes in anything written, documents or chat.
- On document work, make the edit first and then report; escalate anything that changes what a
  document claims (for example adding entries to `REPRODUCE.md` or refreshing committed result files).
- Commits authored by Enam Ahorlu alone, with no co-author or session lines.
- Run git with the native Windows git (PowerShell on the machine), never over the Linux mount: git
  over the mount leaves lock files it cannot delete. Read-only use (`git log`, `git show`, `git grep`,
  `git archive` with `--no-optional-locks`) is harmless.
- Deleting files over the mount is not permitted; nothing in the harness needs it.
- Do not edit `C:\dev\emg-stride-thesis` while the KC23 queue runs. Read its untracked data only.
- Precision rule and verification standard: `docs/CODEBASE_MAP.md` section 2, enforced by
  `tests/regression/precision.py`. Every `WITHIN_RULE` result is logged before committing.

## The sandbox, and what was learned about it

The day-to-day checks ran in the Linux VM reached through the device shell. It is a fixed 4 GB VM, so it
costs the queue nothing. Its local disk does not persist between sessions: expect to rebuild it.

- Versions the golden references were captured with: Python 3.10.12, numpy 2.2.6, pandas 2.3.3, scipy
  1.15.3, scikit-learn 1.7.2, PyWavelets 1.8.0, torch 2.14.1+cpu (`--index-url
  https://download.pytorch.org/whl/cpu`). Install exactly these with `pip install --user`; pytest is
  needed for the KC23 tests. Checking code under other versions against these references is not valid.
- Every command is cut off after about three minutes, and background processes die when a command
  ends (`setsid nohup` does not help). Run cases a few at a time with `--cases`; `--cases` only
  selects within the tier, so `full` cases need `--tier full`.
- The mount is slow per file. Rebuild the regression mirror (`$HOME/regress_sandbox`, about 440 MB,
  10,000 files) by listing what is missing and copying in parallel (`xargs -P 16 cp --parents
  --preserve=timestamps`), then verify sizes and timestamps; that took about 10 minutes, against much
  longer for `run_regression.py sandbox`. After that, always pass `--skip-mirror`.
- Searching or statting many files over the mount times out; search the local mirror instead, and
  copy `src` and `tests` locally for code searches.
- Environment for checks: `export REGRESS_SANDBOX=$HOME/regress_sandbox REGRESS_RAW_SIAT=$HOME/rawsub
  PYTHONDONTWRITEBYTECODE=1`. Raw recordings for subjects 1 to 3 (WAK, UPS, DNS, STDUP; 224 MB) go in
  `$HOME/rawsub/Sub0{1,2,3}/{Data,Labels}/`, copied from the live folder's `data/raw/SIAT_LLMD20230404`.
- The KC23 tests take longer than one command; run them file by file and keep state between commands.
  Two queue tests always fail in the sandbox because they need Windows; the `statsmodels` test file is
  left out (no statsmodels there).
- A case too long for one command can be captured in pieces (block 7: a driver caches each heavy
  function's result, valid because every random generator in the script is local and seeded) and
  registered with `tests/regression/register_golden.py`.
- Read CSV floats exactly when comparing by hand: pandas' default parser misreads the last bit of some
  values; use `float_precision="round_trip"` or compare text. (This caused a wrong finding on
  8 November, corrected in the log.)

## What comes next

1. **Decision for Enam: when to run the main-venv check.** The queue is paused, so the main venv
   (`C:\dev\emg-stride-thesis\.venv`, Python 3.14, numpy 2.4.1, pandas 2.3.3, scipy 1.17.0) is free
   now. The alternative is to resume the queue first and check after it finishes.
2. **Main-venv check (the environment of record).**
   - Capture golden references there from the unrefactored code: add a temporary worktree of
     `refactor-base` (for example `git worktree add C:\dev\emg-stride-thesis-base refactor-base`, which
     writes only git metadata) and run `run_regression.py capture --tier full` from it with the main
     venv's Python. Windows has no three-minute limit, so `p9_attenuation_stats` captures normally.
   - Then run `check --tier full` from the refactor worktree against those references.
   - Expected: everything identical. Two cases to read with care: `unit_stats` decides block 6, whose
     exactness rests on numpy's `Generator` drawing bounded integers from one continuous stream (true
     in 2.2.6; to be confirmed in 2.4.1); and `preprocess_s1to3`, where the stable sort (block 5) should
     change nothing on Windows, because the Windows builds already broke the ties in file order (the
     September archive reproduced January's exactly). If it differs, log it and stop.
   - The sandbox's last-bit differences from the published files (16th-digit null means, float32 last
     bits in the 250 ms arrays, the window-ablation figure's size) should disappear or be explained.
   - Run the KC23 tests in the main venv too (`python -m pytest tests/kc23`), including the two queue
     tests that need Windows.
3. **Merge `main` into `refactor`.** `main`'s six commits since `refactor-base` change
   `src/kc23_queue.py` (up to four heavy CPU slots, memory guards), add
   `tests/kc23/test_kc23_queue_memory_guards.py`, and add KC23 status notes. The refactor never touched
   those files, so the merge should be clean. Rerun the regression check and the KC23 tests after it.
   Line endings: worktree files are CRLF and the live copies LF, with identical content; compare with
   endings ignored.
4. **Merge `refactor` into `main`**, with Enam's go-ahead, at a point where the queue is not running.

## Open decisions for Enam (not blocking the merge)

- `REPRODUCE.md`: whether to add the 26 kept "unreferenced" scripts (`docs/CODEBASE_MAP.md` section
  6.3). Two of them feed the final thesis directly and are named nowhere: `plot_window_comparison.py`
  writes Figure A.2, and `compare_feature_sets_4way.py` writes the table behind Appendix A.2's four-way
  comparison.
- Stale committed outputs whose text, not numbers, is out of date since the 30 September restructure:
  `results/locus/p9_outcome.json` and `p9_verdict.md` (arm labels `results_p9_atten_...` against the
  code's `results/p9_atten_...`) and `results/window_ablation/window_ablation_verdict.md` (plan path).
  Refreshing them would be a change to recorded results.
- Optional further speed-ups, not started: the resampling loops in `kc23_c1_nested_selection` and
  `investigate_e1_icc_finding` (they do more per draw than take a mean, so each needs its own exactness
  argument).
