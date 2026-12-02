from __future__ import annotations

import gzip
import json
import math
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brain_rewire_v9.eeg_adapter import load_eeg_file_mne
from brain_rewire_v9.experiments.phase2_external import (
    combine_multiecho_t2star_optimal,
    get_ds003823_autonomic_circuit_parcels,
    get_ds008174_target_parcels,
    linear_tdcs_dose_kappa,
    run_phase2_external_evaluation,
)
from brain_rewire_v9.guards import (
    ExternalFirewallError,
    assert_phase2_authorized,
    is_valid_prereg_doi,
    seal_v9_freeze,
)
from brain_rewire_v9.lyapunov import mou_sample_at_dt


def _write_synthetic_nifti1_gz(path: Path, data_4d: np.ndarray, tr_sec: float = 2.0, affine: np.ndarray | None = None) -> None:
    arr = np.asarray(data_4d, dtype=np.float32)
    assert arr.ndim == 4
    sx, sy, sz, st = arr.shape
    aff = np.eye(4, dtype=np.float64) if affine is None else np.asarray(affine, dtype=np.float64)
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 4, sx, sy, sz, st, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 16)
    struct.pack_into("<h", hdr, 72, 32)
    struct.pack_into("<8f", hdr, 76, 1.0, 2.0, 2.0, 2.0, float(tr_sec), 1.0, 1.0, 1.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<ff", hdr, 112, 1.0, 0.0)
    struct.pack_into("<h", hdr, 254, 1)
    struct.pack_into("<4f", hdr, 280, *[float(x) for x in aff[0]])
    struct.pack_into("<4f", hdr, 296, *[float(x) for x in aff[1]])
    struct.pack_into("<4f", hdr, 312, *[float(x) for x in aff[2]])
    hdr[344:348] = b"n+1\x00"
    payload = bytes(hdr) + arr.tobytes(order="F")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, compresslevel=1))


def _write_synthetic_brainvision(vhdr_path: Path, data_t_ch: np.ndarray, sfreq_hz: float, ch_names: list[str]) -> None:
    vhdr_path.parent.mkdir(parents=True, exist_ok=True)
    eeg_name = vhdr_path.with_suffix(".eeg").name
    arr = np.asarray(data_t_ch, dtype=np.float32)
    arr.tofile(vhdr_path.parent / eeg_name)
    s_int_us = 1.0e6 / float(sfreq_hz)
    lines = [
        "Brain Vision Data Exchange Header File Version 1.0",
        "[Common Infos]",
        f"DataFile={eeg_name}",
        "DataFormat=BINARY",
        "DataOrientation=MULTIPLEXED",
        f"NumberOfChannels={arr.shape[1]}",
        f"SamplingInterval={s_int_us:.4f}",
        "[Binary Infos]",
        "BinaryFormat=IEEE_FLOAT_32",
        "[Channel Infos]",
    ]
    for i, nm in enumerate(ch_names):
        lines.append(f"Ch{i + 1}={nm},,1.0,uV")
    vhdr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _simulate_stable_mou_timeseries(n_rois: int, n_t: int, tr_sec: float, rng: np.random.Generator) -> np.ndarray:
    d0 = rng.uniform(0.55, 0.85, size=n_rois)
    W0 = rng.normal(0.0, 0.05, size=(n_rois, n_rois))
    W0 = 0.5 * (W0 + W0.T)
    np.fill_diagonal(W0, 0.0)
    J = -np.diag(d0) + W0
    F = rng.normal(0.0, 0.25, size=(n_rois, n_rois))
    Q = F @ F.T + 0.8 * np.eye(n_rois)
    obs = mou_sample_at_dt(J, Q, tr_sec)
    M = obs["M_dt"]
    S0 = obs["Sigma0"]
    Qs = 0.5 * ((S0 - M @ S0 @ M.T) + (S0 - M @ S0 @ M.T).T)
    ev, V = np.linalg.eigh(Qs)
    L = (V * np.sqrt(np.maximum(ev, 1.0e-12))[None, :]) @ V.T
    X = np.zeros((n_t + 60, n_rois), dtype=np.float64)
    eps = rng.standard_normal((n_t + 60, n_rois))
    for t in range(1, len(X)):
        X[t] = X[t - 1] @ M.T + eps[t] @ L.T
    return X[60:]


def _embed_parcel_ts_in_4d_volume(ts: np.ndarray, labels_3d: np.ndarray, baseline_mean: float = 1000.0) -> np.ndarray:
    sx, sy, sz = labels_3d.shape
    n_t, n_rois = ts.shape
    vol = np.full((sx, sy, sz, n_t), baseline_mean, dtype=np.float32)
    for pid in range(1, n_rois + 1):
        mask = labels_3d == pid
        vol[mask, :] = (baseline_mean + 25.0 * ts[:, pid - 1])[None, :].astype(np.float32)
    return vol


def _locked_iter6_params_fixture() -> dict[str, Any]:
    return {
        "version": "LYCAST v9.0",
        "op_config": {
            "tau_z_days": 1.0 / 24.0,
            "tau_c_days": 7.0,
            "tau_g_days": 0.125,
            "tau_theta_days": 56.0,
            "coupling_mode": "hybrid",
            "hybrid_additive_weight": 0.45,
            "noise_invariant_sw": True,
            "bcm_mode": "log_weber",
            "delta_bound": 0.80,
            "capture_bound_cb": 0.18,
            "capture_eps": 1.0e-4,
            "lam_rec": 1.0,
            "g_min": 0.20,
            "g_max": 4.50,
            "hurwitz_margin": 0.05,
            "u_ext_min": 0.05,
            "gate_bcm_by_drive": False,
            "active_substeps": 2,
            "rest_geom_ratios": [0.025, 0.05, 0.1, 0.225, 0.6],
            "continuous_first_step_days": 0.04,
            "continuous_growth_ratio": 1.25,
            "continuous_max_substep_days": 1.0,
            "max_exact_cycles": 7,
            "max_days_per_macro": 10.0,
        },
        "atlas_config": {
            "kappa_0": 0.50,
            "structural_floor_eps": 0.05,
            "c_norm": 0.0,
            "rtm_target": "loo_cohort",
            "eb_shrinkage_power": 1.0,
            "spectral_parity": True,
            "focal_resolvent_damping": 0.0,
            "use_ds005598_task_map": False,
        },
        "rtm_calibration": {"gamma_rtm_used": 2.340587},
        "locked_models": {
            "M3_STC_Core": {"k": 3, "params": {"eta": 1.55, "alpha": 12.0, "beta": 0.0, "gamma": 4.0, "rho": 0.5}},
            "M_Lin2R": {
                "k": 3,
                "params": {
                    "eta": 2.2010943911742333,
                    "alpha": 0.6337142947164065,
                    "beta": 0.0,
                    "gamma": 2.0202840124813006,
                    "rho": 0.5,
                },
            },
        },
    }


def test_phase2_firewall_blocks_invalid_doi_and_hash_tamper(tmp_path: Path) -> None:
    assert is_valid_prereg_doi("10.5281/zenodo.1234567")
    assert is_valid_prereg_doi("10.17605/OSF.IO/AB12C")
    assert not is_valid_prereg_doi(None)
    assert not is_valid_prereg_doi("")
    assert not is_valid_prereg_doi("not-a-doi")
    assert not is_valid_prereg_doi("10.1000/not-zenodo-or-osf")

    dummy_mod = tmp_path / "src/brain_rewire_v9/dummy_core.py"
    dummy_mod.parent.mkdir(parents=True, exist_ok=True)
    dummy_mod.write_text("LOCKED_CONST = 42\n", encoding="utf-8")

    lp_rel = "results/v9_freeze/v9_locked_params.json"
    lp_path = tmp_path / lp_rel
    lp_path.parent.mkdir(parents=True, exist_ok=True)
    lp_path.write_text(json.dumps(_locked_iter6_params_fixture(), indent=2), encoding="utf-8")

    seal_v9_freeze(
        tmp_path,
        locked_params=_locked_iter6_params_fixture(),
        summary_metrics={"gate_a": True},
        git_commit="0123456789abcdef",
        locked_files=("src/brain_rewire_v9/dummy_core.py", lp_rel),
    )

    with pytest.raises(ExternalFirewallError):
        assert_phase2_authorized(tmp_path, None, require_all_core_files=False)
    with pytest.raises(ExternalFirewallError):
        assert_phase2_authorized(tmp_path, "10.1000/generic.123", require_all_core_files=False)

    m_zen = assert_phase2_authorized(tmp_path, "10.5281/zenodo.9876543", require_all_core_files=False)
    assert m_zen["doi"] == "10.5281/zenodo.9876543"
    m_osf = assert_phase2_authorized(tmp_path, "10.17605/OSF.IO/XYZ99", require_all_core_files=False)
    assert m_osf["doi"] == "10.17605/OSF.IO/XYZ99"

    dummy_mod.write_text("LOCKED_CONST = 43\n", encoding="utf-8")
    with pytest.raises(ExternalFirewallError, match="SHA-256 mismatch"):
        assert_phase2_authorized(tmp_path, "10.5281/zenodo.9876543", require_all_core_files=False)

    dummy_mod.write_text("LOCKED_CONST = 42\n", encoding="utf-8")
    lp_path.write_text(lp_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ExternalFirewallError, match="SHA-256 mismatch"):
        assert_phase2_authorized(tmp_path, "10.5281/zenodo.9876543", require_all_core_files=False)


def test_multiecho_t2star_combination_and_linear_dose_scaling() -> None:
    tes = [0.015, 0.034, 0.053]
    rng = np.random.default_rng(77)
    s0 = np.full((4, 4, 4), 1000.0, dtype=np.float64)
    t2_true = 0.042
    sig = rng.normal(0.0, 1.0, size=(4, 4, 4, 40))
    echoes = [
        (s0[..., None] * np.exp(-te / t2_true) * (1.0 + 0.02 * te * sig)).astype(np.float32)
        for te in tes
    ]
    comb, t2_est = combine_multiecho_t2star_optimal(echoes, tes)
    assert comb.shape == (4, 4, 4, 40)
    assert float(np.median(np.abs(t2_est - t2_true))) < 0.005

    assert math.isclose(linear_tdcs_dose_kappa(2.0, 0.50), 0.50, abs_tol=1e-12)
    assert math.isclose(linear_tdcs_dose_kappa(0.3, 0.50), 0.075, abs_tol=1e-12)
    assert math.isclose(linear_tdcs_dose_kappa(0.0, 0.50), 0.00, abs_tol=1e-12)


def test_mne_loader_supports_all_four_bids_eeg_extensions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    called: list[str] = []

    class _FakeRaw:
        def __init__(self, tag: str) -> None:
            self.info = {"sfreq": 250.0}
            self.ch_names = ["F3", "F4", "C3", "C4"]
            self._tag = tag

        def pick_types(self, eeg: bool = True, exclude: str = "bads") -> None:
            return None

        def get_data(self) -> np.ndarray:
            return np.zeros((4, 500), dtype=np.float64)

    def _mk_reader(tag: str):
        def _rd(path: str, preload: bool = True, verbose: bool = False) -> _FakeRaw:
            called.append(tag)
            return _FakeRaw(tag)
        return _rd

    fake_io = types.SimpleNamespace(
        read_raw_eeglab=_mk_reader("set"),
        read_raw_brainvision=_mk_reader("vhdr"),
        read_raw_edf=_mk_reader("edf"),
        read_raw_bdf=_mk_reader("bdf"),
        read_raw_fif=_mk_reader("fif"),
    )
    fake_mne = types.SimpleNamespace(io=fake_io)
    monkeypatch.setitem(sys.modules, "mne", fake_mne)

    for ext in (".set", ".vhdr", ".edf", ".bdf"):
        p = tmp_path / f"sub-01_task-rest_eeg{ext}"
        p.write_bytes(b"stub")
        data, sf, chs = load_eeg_file_mne(p, allow_phase2_authorized=True)
        assert data.shape == (500, 4)
        assert sf == 250.0
        assert len(chs) == 4
    assert called == ["set", "vhdr", "edf", "bdf"]


def test_phase2_full_synthetic_bids_end_to_end_dryrun(tmp_path: Path) -> None:
    rng = np.random.default_rng(202609)

    repo_tmp = tmp_path / "repo"
    lp_rel = "results/v9_freeze/v9_locked_params.json"
    lp_path = repo_tmp / lp_rel
    lp_path.parent.mkdir(parents=True, exist_ok=True)
    lp_path.write_text(json.dumps(_locked_iter6_params_fixture(), indent=2), encoding="utf-8")
    seal_v9_freeze(
        repo_tmp,
        locked_params=_locked_iter6_params_fixture(),
        summary_metrics={"gate_a": True, "gate_i1": True, "gate_i2": True, "gate_i3": True, "gate_i4": False},
        git_commit="deadbeefcafebabe",
        locked_files=(lp_rel,),
    )

    n_rois = 12
    labels_3d = np.zeros((4, 3, 2), dtype=np.int32)
    pid = 1
    for ix in range(4):
        for iy in range(3):
            labels_3d[ix, iy, :] = pid
            pid += 1
    atlas_aff = np.eye(4, dtype=np.float64)
    C0 = np.abs(rng.normal(0.5, 0.2, size=(n_rois, n_rois)))
    C0 = 0.5 * (C0 + C0.T)
    np.fill_diagonal(C0, 0.0)

    ext_root = tmp_path / "synthetic_external"

    d81 = ext_root / "ds008174"
    d81.mkdir(parents=True, exist_ok=True)
    rows81 = ["participant_id\tarm"]
    for s_idx, (sid, arm) in enumerate([("sub-01", "active"), ("sub-02", "active"), ("sub-03", "active"), ("sub-04", "sham"), ("sub-05", "sham"), ("sub-06", "sham")]):
        rows81.append(f"{sid}\t{arm}")
        ts_pre = _simulate_stable_mou_timeseries(n_rois, 120, 2.0, rng)
        ts_post = _simulate_stable_mou_timeseries(n_rois, 120, 2.0, rng)
        space_tag = "_space-MNI152NLin2009cAsym_desc-preproc" if s_idx % 2 == 0 else ""
        for ses, ts in (("ses-pre", ts_pre), ("ses-post", ts_post)):
            vol = _embed_parcel_ts_in_4d_volume(ts, labels_3d)
            fp = d81 / sid / ses / "func" / f"{sid}_{ses}_task-rest{space_tag}_bold.nii.gz"
            _write_synthetic_nifti1_gz(fp, vol, tr_sec=2.0, affine=atlas_aff)
            fp.with_name(fp.name.replace(".nii.gz", ".json")).write_text(json.dumps({"RepetitionTime": 2.0}), encoding="utf-8")
    (d81 / "participants.tsv").write_text("\n".join(rows81) + "\n", encoding="utf-8")

    d38 = ext_root / "ds003823"
    d38.mkdir(parents=True, exist_ok=True)
    tes = [0.015, 0.034, 0.053]
    rows38 = ["participant_id\tgroup"]
    for sid, arm in [("sub-01", "active"), ("sub-02", "active"), ("sub-03", "active"), ("sub-04", "active"), ("sub-05", "control"), ("sub-06", "control"), ("sub-07", "control")]:
        rows38.append(f"{sid}\t{arm}")
        for ses in ("ses-pre", "ses-post"):
            ts = _simulate_stable_mou_timeseries(n_rois, 120, 2.0, rng)
            base_4d = _embed_parcel_ts_in_4d_volume(ts, labels_3d)
            for ei, te in enumerate(tes, start=1):
                echo_vol = (base_4d * float(np.exp(-te / 0.045))).astype(np.float32)
                fp = d38 / sid / ses / "func" / f"{sid}_{ses}_task-rest_echo-{ei}_space-MNI152NLin2009cAsym_bold.nii.gz"
                _write_synthetic_nifti1_gz(fp, echo_vol, tr_sec=2.0, affine=atlas_aff)
                fp.with_name(fp.name.replace(".nii.gz", ".json")).write_text(
                    json.dumps({"RepetitionTime": 2.0, "EchoTime": te}), encoding="utf-8"
                )
    (d38 / "participants.tsv").write_text("\n".join(rows38) + "\n", encoding="utf-8")

    d91 = ext_root / "ds009133"
    d91.mkdir(parents=True, exist_ok=True)
    ch_names = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
    sfreq = 250.0
    t_vec = np.arange(2500, dtype=np.float64) / sfreq
    rows91 = ["participant_id\tdose_arm"]
    for sid, arm in [
        ("sub-01", "active_2p0mA"), ("sub-02", "active_2p0mA"), ("sub-03", "active_2p0mA"),
        ("sub-04", "minimal_0p3mA"), ("sub-05", "minimal_0p3mA"), ("sub-06", "minimal_0p3mA"),
        ("sub-07", "sham_0p0mA"), ("sub-08", "sham_0p0mA"), ("sub-09", "sham_0p0mA"),
    ]:
        rows91.append(f"{sid}\t{arm}")
        for ses in ("ses-pre", "ses-post"):
            carrier = np.sin(2.0 * np.pi * 10.0 * t_vec)[:, None]
            mod = 1.0 + 0.3 * np.sin(2.0 * np.pi * 0.4 * t_vec[:, None] + rng.uniform(0, 6.28, size=(1, len(ch_names))))
            eeg = (mod * carrier + 0.5 * rng.standard_normal((len(t_vec), len(ch_names)))).astype(np.float32)
            vp = d91 / sid / ses / "eeg" / f"{sid}_{ses}_task-rest_eeg.vhdr"
            _write_synthetic_brainvision(vp, eeg, sfreq, ch_names)
    (d91 / "participants.tsv").write_text("\n".join(rows91) + "\n", encoding="utf-8")

    out_dir = tmp_path / "phase2_out"
    rep = run_phase2_external_evaluation(
        repo_root=repo_tmp,
        confirm_public_prereg_doi="10.5281/zenodo.1234567",
        external_data_dir=ext_root,
        out_dir=out_dir,
        atlas_override=(labels_3d, atlas_aff, n_rois, C0),
        require_all_core_files=False,
        n_swap_perm=50,
    )

    assert rep["zero_refit_verified"] is True
    assert rep["prereg_doi"] == "10.5281/zenodo.1234567"
    assert set(rep["cohorts"].keys()) == {"ds008174", "ds003823", "ds009133"}

    assert rep["cohorts"]["ds008174"]["gate_a_prescan_active"]["max_psd_clip"] == 0.0
    assert rep["cohorts"]["ds008174"]["gate_a_prescan_active"]["all_strict_hurwitz"] is True
    assert rep["cohorts"]["ds003823"]["gate_a_prescan_active"]["max_psd_clip"] == 0.0
    assert rep["cohorts"]["ds003823"]["gate_a_prescan_active"]["all_strict_hurwitz"] is True
    assert rep["cohorts"]["ds009133"]["gate_a_prescan"]["active_2p0mA"]["max_psd_clip"] == 0.0
    assert rep["cohorts"]["ds009133"]["gate_a_prescan"]["active_2p0mA"]["all_strict_hurwitz"] is True

    assert "did_tgt_pct_gain" in rep["cohorts"]["ds008174"]["did"]
    p38 = rep["cohorts"]["ds003823"]["active"]["personalization"]
    for key in ("wb_own_vs_swp", "wb_own_vs_grp", "tgt_own_vs_swp", "tgt_own_vs_grp", "cos_own_vs_swp", "cos_own_vs_grp"):
        assert key in p38
    dr91 = rep["cohorts"]["ds009133"]["dose_response"]
    assert dr91["kappa_scaling"] == {"active_2p0mA": 0.50, "minimal_0p3mA": 0.075, "sham_0p0mA": 0.0}
    assert dr91["pred_monotonic_2p0_gt_0p3_gt_0p0"] is True

    assert rep["verdict"]["verdict"] in ("OUTCOME_A_UNIVERSAL_LAW_CONFIRMED", "OUTCOME_B_OBSERVABILITY_LIMIT_OR_FALSIFIED")
    assert (out_dir / "PHASE2_EXTERNAL_VERDICT.json").exists()
    assert (out_dir / "PHASE2_EXTERNAL_REPORT.md").exists()
