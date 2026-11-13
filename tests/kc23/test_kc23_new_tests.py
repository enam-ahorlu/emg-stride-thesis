"""src/kc23/stats/kc23_new_tests.py: assembling results/kc23_new_tests.csv from the stages' own persisted tables.

Covers the plan's column list, one adapter per stage table (built from the same writers where cheap), blanks instead of
back-fill, absent sources, --require, fail-closed on a bad source (nothing written), exact-duplicate handling, directories set
aside as invalid, determinism, and that the C4 change (persisting both paired tests) leaves the letters untouched."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "src")))
import kc23.stats.kc23_new_tests as nt
from kc23.stats.kc23_c4_feature_stats import classify_set, mark_norm_gain
from common.kc23_stats_common import paired_test

PLAN_COLUMNS = ["stage", "contrast", "n", "statistic", "raw_p", "dz", "BCa_lo", "BCa_hi", "subjects_improved", "source_dir"]
RNG = np.random.default_rng(11)


def _d(root: Path, name: str) -> Path:
    d = root / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _t(label, family="X", shift=0.02):
    a = 0.7 + RNG.normal(0, 0.02, 40) + shift
    b = 0.7 + RNG.normal(0, 0.02, 40)
    return paired_test(a, b, label, family)


def _c2(root, name="kc23_c2_whitening_w250"):
    pd.DataFrame([_t("rung3_minus_4lw", "C2-W"), _t("4o_minus_rung3", "C2-M")]).to_csv(_d(root, name) / "C2_tests.csv", index=False)


def _d1(root, name="kc23_d1_stats"):
    rows = [{"contrast": f"C{i}", "letter": "x", "mean_diff_pp": 1.0 + i, "dz": 0.5, "bca_lo_pp": 0.1, "bca_hi_pp": 2.0,
             "n_improved": 30 + i, "p_raw": 0.001 * (i + 1), "p_bh": 0.01} for i in range(1, 4)]
    pd.DataFrame(rows).to_csv(_d(root, name) / "D1_contrasts_verdict.csv", index=False)


def test_plan_columns_come_first_and_in_order(tmp_path):
    _c2(tmp_path)
    tests, _ = nt.collect(tmp_path, set())
    assert list(tests.columns)[:10] == PLAN_COLUMNS
    assert list(tests.columns)[10:] == ["test", "statistic_unit"]


def test_c2_rows_carry_the_stage_values(tmp_path):
    _c2(tmp_path)
    src = pd.read_csv(tmp_path / "results/kc23_c2_whitening_w250/C2_tests.csv")
    tests, _ = nt.collect(tmp_path, set())
    assert len(tests) == 2 and set(tests["stage"]) == {"C2"}
    r = tests.iloc[0]
    assert r["contrast"] == "rung3_minus_4lw" and r["n"] == 40
    assert r["raw_p"] == pytest.approx(src.loc[0, "p_raw"]) and r["statistic"] == pytest.approx(src.loc[0, "delta_pp"])
    assert r["dz"] == pytest.approx(src.loc[0, "cohens_dz"]) and r["BCa_lo"] == pytest.approx(src.loc[0, "bca_lo_pp"])
    assert r["subjects_improved"] == src.loc[0, "n_improved"]
    assert r["source_dir"] == "results/kc23_c2_whitening_w250" and r["test"] == "paired_wilcoxon" and r["statistic_unit"] == "pp"


def test_d1_n_comes_from_the_adapter_default_and_is_said_so(tmp_path):
    _d1(tmp_path)
    tests, src = nt.collect(tmp_path, set())
    assert list(tests["n"]) == [40, 40, 40]
    row = src[(src["stage"] == "D1") & (src["status"] == "included")].iloc[0]
    assert bool(row["n_from_default"]) is True


def test_c4_persists_both_tests_and_the_letters_are_unchanged():
    f1_new, f1_glob, f1_72 = (0.735 + RNG.normal(0, 0.003, 40), 0.70 + RNG.normal(0, 0.003, 40), 0.72 + RNG.normal(0, 0.003, 40))
    r = classify_set(f1_new, f1_glob, f1_72)
    ref_gain, ref_norm = paired_test(f1_new, f1_72), paired_test(f1_new, f1_glob)
    assert r["delta_vs_freq72_pp"] == ref_gain["delta_pp"] and r["norm_gain_pp"] == ref_norm["delta_pp"]     # the old keys
    assert r["set_letter"] == "gain_1_2pt"
    assert r["gain_vs_freq72_p_raw"] == ref_gain["p_raw"] and r["norm_gain_p_raw"] == ref_norm["p_raw"]
    assert r["gain_vs_freq72_n"] == 40 and r["norm_gain_n_improved"] == ref_norm["n_improved"]


def test_c4_rows_two_tests_per_set_and_reading(tmp_path):
    rows = []
    for reading in ("SVM-X", "LDA"):
        res = mark_norm_gain({f: classify_set(0.74 + RNG.normal(0, 0.01, 40), 0.70 + RNG.normal(0, 0.01, 40),
                                              0.72 + RNG.normal(0, 0.01, 40)) for f in ("TDPSD-54", "Rich-126")})
        rows += [{"reading": reading, "feature_set": f, **r} for f, r in res.items()]
    pd.DataFrame(rows).to_csv(_d(tmp_path, "kc23_c4_features") / "C4_tests.csv", index=False)
    tests, _ = nt.collect(tmp_path, set())
    assert len(tests) == 8 and set(tests["stage"]) == {"C4"}
    assert sum("new set minus freq72" in c for c in tests["contrast"]) == 4
    assert tests["raw_p"].between(0, 1).all() and tests["dz"].notna().all()


def test_c3_row_without_a_p_value_is_counted_not_listed(tmp_path):
    rows = [_t("resnet_cd_minus_best_classical", "C3-P"), _t("svm", "C3-N"),
            {"family": "C3-E", "comparison": "ensemble_vs_published", "delta_pp": 0.1, "mean_a": 0.8}]
    pd.DataFrame(rows).to_csv(_d(tmp_path, "kc23_c3_tuning") / "C3_tests.csv", index=False)
    tests, src = nt.collect(tmp_path, set())
    assert len(tests) == 2
    assert src[(src["stage"] == "C3") & (src["status"] == "included")].iloc[0]["rows_without_p"] == 1
    assert tests["contrast"].iloc[0] == "C3-P: resnet_cd_minus_best_classical"


def test_d2_factor_rows_use_the_factor_unit_and_leave_dz_blank(tmp_path):
    pd.DataFrame([{"comparison": "permutation reliance, R2 vs R1", "factor_mean": 6.1, "wilcoxon_p": 1e-6,
                   "n_subjects_ref_higher": 38}]).to_csv(_d(tmp_path, "kc23_d2_reliance") / "D2_detail.csv", index=False)
    tests, _ = nt.collect(tmp_path, set())
    r = tests.iloc[0]
    assert r["statistic_unit"] == "factor" and r["statistic"] == 6.1 and r["subjects_improved"] == 38 and pd.isna(r["dz"])


def test_d4_and_d6_page_trend_rows_have_no_invented_statistic(tmp_path):
    pd.DataFrame([{"letter": "T1", "probe_page_p_raw": 0.001, "perm_page_p_raw": 0.02, "f1_wilcoxon_p": 0.003,
                   "gap_to_highest_pp": 2.5}]).to_csv(_d(tmp_path, "kc23_d4_invariance") / "D4_detail.csv", index=False)
    pd.DataFrame([{"item": "manipulation_adv", "letter": "G-PASS", "domain_p_raw": 0.01, "subject_p_raw": 0.2},
                  {"item": "mechanism", "letter": "C1", "wilcoxon_p": 0.04}]).to_csv(
        _d(tmp_path, "kc23_d6_manipulation") / "D6_gates.csv", index=False)
    tests, _ = nt.collect(tmp_path, set())
    pages = tests[tests["test"] == "page_trend"]
    assert len(pages) == 4 and pages["statistic"].isna().all() and (pages["statistic_unit"] == "").all()
    assert not tests["contrast"].str.contains("mechanism").any()                       # mechanism comes from D6_mechanism.csv
    assert tests[tests["stage"] == "D4"].iloc[2]["statistic"] == 2.5


def test_d6_mechanism_and_secondary(tmp_path):
    d = _d(tmp_path, "kc23_d6_mechanism")
    pd.DataFrame([{"lambda_max": 0.5, "advc_minus_adv_pp": 3.0, "wilcoxon_p": 0.001, "dz": 0.7, "n_improved": 30}]).to_csv(
        d / "D6_mechanism.csv", index=False)
    pd.DataFrame([{"contrast": "X5", "mean_diff_pp": -1.0, "wilcoxon_p": 0.2, "dz": -0.1, "bca_lo_pp": -2.0, "bca_hi_pp": 0.2,
                   "n_improved": 18}]).to_csv(_d(tmp_path, "kc23_d6_secondary") / "D6_secondary_contrasts.csv", index=False)
    tests, _ = nt.collect(tmp_path, set())
    assert sorted(tests["contrast"]) == ["X5", "advc minus adv at lambda_max 0.5"]
    assert set(tests["n"]) == {40}


def test_s1_exact_duplicate_is_listed_once_and_said_so(tmp_path):
    d = _d(tmp_path, "kc23_s1_gate")
    t = _t("supervised_minus_l0", "S1")
    pd.DataFrame([{"best_supervised_arm": "S-ens1", **t}]).to_csv(d / "S1_tests.csv", index=False)
    pd.DataFrame([{"K": 25, "arm": "S-ens1", "delta_pp": t["delta_pp"], "p_raw": t["p_raw"], "n_improved": t["n_improved"]},
                  {"K": 25, "arm": "S-ens2", "delta_pp": 2.0, "p_raw": 1e-4, "n_improved": 30}]).to_csv(d / "S1_k_curve.csv", index=False)
    tests, src = nt.collect(tmp_path, set())
    assert len(tests) == 2 and "S-ens2 minus L0 at K=25" in set(tests["contrast"])
    note = src[src["file"].str.endswith("S1_k_curve.csv")].iloc[0]["note"]
    assert "S-ens1 minus L0 at K=25" in note and "supervised_minus_l0" in note


def test_absent_sources_are_reported_and_none_by_design_is_stated(tmp_path):
    _c2(tmp_path)
    _, src = nt.collect(tmp_path, set())
    assert (src["status"] == "absent").sum() >= 5
    nbd = src[src["status"] == "none_by_design"]
    assert set(nbd["stage"]) == set(nt.NONE_BY_DESIGN) and nbd["note"].str.len().gt(10).all()


def test_require_fails_when_a_stage_has_no_source(tmp_path):
    _c2(tmp_path)
    with pytest.raises(nt.SourceError, match="--require D1"):
        nt.collect(tmp_path, {"C2", "D1"})
    with pytest.raises(nt.SourceError, match="no source is registered"):
        nt.collect(tmp_path, {"D3"})
    nt.collect(tmp_path, {"C2"})


def test_unreadable_or_incomplete_source_fails_closed_and_writes_nothing(tmp_path):
    _c2(tmp_path)
    pd.DataFrame([{"contrast": "C1", "mean_diff_pp": 1.0}]).to_csv(_d(tmp_path, "kc23_d1_stats") / "D1_contrasts_verdict.csv", index=False)
    out = tmp_path / "out"
    assert nt.run(tmp_path, out, set()) == 1
    assert not (out / "kc23_new_tests.csv").exists() and not (out / "kc23_new_tests_sources.csv").exists()


def test_a_failed_rerun_leaves_the_previous_output_untouched(tmp_path):
    _c2(tmp_path)
    out = tmp_path / "out"
    assert nt.run(tmp_path, out, set()) == 0
    before = (out / "kc23_new_tests.csv").read_bytes()
    (tmp_path / "results/kc23_c2_whitening_w250/C2_tests.csv").write_text("comparison,p_raw\nx,7\n")
    assert nt.run(tmp_path, out, set()) == 1
    assert (out / "kc23_new_tests.csv").read_bytes() == before


def test_p_outside_unit_interval_and_empty_file_fail(tmp_path):
    pd.DataFrame([{"family": "f", "comparison": "c", "p_raw": 1.5, "n": 40}]).to_csv(
        _d(tmp_path, "kc23_c2_whitening_w250") / "C2_tests.csv", index=False)
    with pytest.raises(nt.SourceError, match="outside"):
        nt.collect(tmp_path, set())
    (tmp_path / "results/kc23_c2_whitening_w250/C2_tests.csv").write_text("comparison,p_raw\n")
    with pytest.raises(nt.SourceError, match="no rows"):
        nt.collect(tmp_path, set())


def test_directories_set_aside_are_ignored(tmp_path):
    _c2(tmp_path)
    _c2(tmp_path, "kc23_c2_whitening_w250__ABSGAMMA_INVALID")
    _c2(tmp_path, "kc23_c2_old")
    (tmp_path / "results/kc23_c2_old/SUPERSEDED.md").write_text("old")
    tests, _ = nt.collect(tmp_path, set())
    assert set(tests["source_dir"]) == {"results/kc23_c2_whitening_w250"}


def test_two_directories_of_one_stage_both_appear_and_do_not_clash(tmp_path):
    _c2(tmp_path, "kc23_c2_whitening_w250")
    _c2(tmp_path, "kc23_c2_whitening_w400")
    tests, _ = nt.collect(tmp_path, set())
    assert len(tests) == 4 and tests.groupby("source_dir").size().tolist() == [2, 2]


def test_run_is_deterministic_and_idempotent(tmp_path):
    _c2(tmp_path)
    _d1(tmp_path)
    out = tmp_path / "out"
    assert nt.run(tmp_path, out, set()) == 0
    first = (out / "kc23_new_tests.csv").read_bytes(), (out / "kc23_new_tests_sources.csv").read_bytes()
    assert nt.run(tmp_path, out, set()) == 0
    assert (out / "kc23_new_tests.csv").read_bytes() == first[0] and (out / "kc23_new_tests_sources.csv").read_bytes() == first[1]
    back = pd.read_csv(out / "kc23_new_tests.csv")
    assert list(back.columns)[:10] == PLAN_COLUMNS and len(back) == 5


def test_inputs_are_never_modified(tmp_path):
    _c2(tmp_path)
    p = tmp_path / "results/kc23_c2_whitening_w250/C2_tests.csv"
    before = p.read_bytes()
    nt.run(tmp_path, tmp_path / "out", set())
    assert p.read_bytes() == before


def test_cli_entry_point(tmp_path, capsys):
    _c2(tmp_path)
    assert nt.main(["--root", str(tmp_path), "--require", "C2"]) == 0
    assert (tmp_path / "results/kc23_new_tests.csv").exists()
    assert "2 tests written" in capsys.readouterr().out
