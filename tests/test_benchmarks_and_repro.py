from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from brain_rewire.benchmarks.parcellation import build_schaefer200_to_100_mapping
from brain_rewire.benchmarks.suite_a import _assert_pre_only_paths
from brain_rewire.data.atlas import VolumetricSchaefer200Atlas


def test_suite_a_pre_only_anti_leakage_guard() -> None:
    _assert_pre_only_paths([Path("sub-01_ses-0_rest_schaefer200.npy")])
    _assert_pre_only_paths([Path("sub-01_ses-1_schaefer200.npy")], allow_ds007022_ses0=True)
    for bad in (
        "sub-01_ses-2_rest_schaefer200.npy",
        "sub-01_restpost_schaefer200.npy",
        "sub-01_sleep_deprived_schaefer200.npy",
        "sub-01_run-02_schaefer200.npy",
        "sub-01_ses-1_schaefer200.npy",
    ):
        with pytest.raises(RuntimeError, match="Anti-leakage"):
            _assert_pre_only_paths([Path(bad)])


def test_schaefer200_to_100_homotopic_mapping() -> None:
    atlas = VolumetricSchaefer200Atlas()
    P, groups, names = build_schaefer200_to_100_mapping(atlas)
    assert P.shape == (100, 200)
    assert len(groups) == 100 and len(names) == 100
    assert np.allclose(P.sum(axis=1), 1.0)
    flat = [idx for g in groups for idx in g]
    assert len(flat) == 200 and len(set(flat)) == 200
    assert all(all(i < 100 for i in g) for g in groups[:50])
    assert all(all(i >= 100 for i in g) for g in groups[50:])


def test_locked_v8_and_benchmark_headline_assertions() -> None:
    e0 = json.loads(Path("results/v8/e0/v8_e0_audit_report.json").read_text(encoding="utf-8"))
    e05 = json.loads(Path("results/v8/e05/v8_e05_nondegeneracy_report.json").read_text(encoding="utf-8"))
    e1 = json.loads(Path("results/v8/e1/v8_e1_benchmark_report.json").read_text(encoding="utf-8"))
    e2 = json.loads(Path("results/v8/e2/v8_e2_adapters_report.json").read_text(encoding="utf-8"))
    e3 = json.loads(Path("results/v8/e3/v8_e3_joint_inversion_report.json").read_text(encoding="utf-8"))
    e4 = json.loads(Path("results/v8/e4/v8_e4_loio_controls_report.json").read_text(encoding="utf-8"))
    e5 = json.loads(Path("results/v8/e5/v8_e5_untouched_external_validation_report.json").read_text(encoding="utf-8"))
    sa = json.loads(Path("results/benchmarks/suite_a_vbt_baselines.json").read_text(encoding="utf-8"))
    pr = json.loads(Path("results/benchmarks/parcellation_robustness.json").read_text(encoding="utf-8"))

    assert e0["gates_summary"]["all_v8_e0_gates_pass"] is True
    assert e05["gates_summary"]["all_v8_e05_gates_pass"] is True
    assert e1["summary"]["gate_pass"] is True and e1["summary"]["exact_nested_recovery"] == "8/8"
    assert e2["gates_summary"]["all_v8_e2_gates_pass"] is True
    assert e3["joint7_nested_inversion"]["winner_ebic"] == "M3_STC_Core"
    assert e3["joint11_nested_inversion"]["winner_ebic"] == "M3_STC_Core"
    assert e4["summary"]["controls_synaptic_false_alarms"] == "0/6"
    assert e4["summary"]["controls_total_false_alarms_incl_M1"] == "0/6"
    madrs = e5["behavioral_and_clinical_linkage"]["ds008064_madrs_clinical_zeroshot"]
    assert madrs["available"] is True and madrs["n_patients"] == 15
    assert sa["summary_25_arms"]["two_timescale_cayley_smith_mou"]["pass_rate_str"] == "25/25"
    assert sa["summary_25_arms"]["var1_diag_q"]["pass_rate_str"] == "0/25"
    assert pr["summary"]["all_4_coarse100_baselines_pass"] is True
    assert pr["summary"]["sham_cTBS_zero_synaptic_fa_100"] is True
