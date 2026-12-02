from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from brain_rewire_v9.cohorts import V9AtlasBuildConfig, build_v9_internal_atlas
from brain_rewire_v9.guards import V9_CORE_LOCKED_FILES, assert_phase2_authorized, seal_v9_freeze
from brain_rewire_v9.operator import V9OperatorConfig, V9Parameters, V9TwoStageSTCOperator

REPO_ROOT = Path(__file__).resolve().parents[1]


def export_locked_params() -> dict[str, Any]:
    os.chdir(REPO_ROOT)
    iter6_rep = json.loads((REPO_ROOT / "results/v9_dev/iter6_report.json").read_text(encoding="utf-8"))
    ac = iter6_rep["atlas_config"]
    atlas_cfg = V9AtlasBuildConfig(
        kappa_0=ac["kappa_0"],
        structural_floor_eps=ac["structural_floor_eps"],
        c_norm=ac["c_norm"],
        rtm_target=ac["rtm_target"],
        eb_shrinkage_power=ac["eb_shrinkage_power"],
        spectral_parity=ac["spectral_parity"],
        focal_resolvent_damping=ac["focal_resolvent_damping"],
        use_ds005598_task_map=ac["use_ds005598_task_map"],
    )
    bundle = build_v9_internal_atlas(atlas_cfg)
    norm = bundle["normative"]

    obs14 = iter6_rep["gate_i1"]["atlas_14arm"]["observed_certified"]
    locked: dict[str, Any] = {
        "version": "LYCAST v9.0",
        "source_iteration": 6,
        "source_report": "results/v9_dev/iter6_report.json",
        "zero_refit_locked": True,
        "op_config": iter6_rep["op_config"],
        "atlas_config": iter6_rep["atlas_config"],
        "rtm_calibration": {
            "active_rtm_target": iter6_rep["rtm_calibration"]["active_rtm_target"],
            "gamma_rtm_used": iter6_rep["rtm_calibration"]["gamma_rtm_used"],
            "n_control_pairs": iter6_rep["rtm_calibration"]["pooled_loo_cohort"]["n_control_pairs"],
            "control_rtm_mse_pct_gain": iter6_rep["rtm_calibration"]["pooled_loo_cohort"]["control_rtm_mse_pct_gain"],
        },
        "locked_models": {
            "M0_RTM": obs14["M0_RTM"],
            "M1_Gain_Only": obs14["M1_Gain_Only"],
            "M2_Fast_Tag": obs14["M2_Fast_Tag"],
            "M3_STC_Core": obs14["M3_STC_Core"],
            "M_Lin2R": obs14["M_Lin2R"],
        },
        "normative_reference": {
            "n_healthy_subjects": int(norm.n_healthy_subjects),
            "gamma_rtm": float(norm.gamma_rtm),
            "nodal_strength_mean": np.round(norm.nodal_strength_mean, 8).tolist(),
            "nodal_strength_std": np.round(norm.nodal_strength_std, 8).tolist(),
            "fc0_norm_mean": np.round(norm.fc0_norm_mean, 6).tolist(),
        },
    }
    out_path = REPO_ROOT / "results/v9_freeze/v9_locked_params.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(locked, indent=2), encoding="utf-8")

    op = V9TwoStageSTCOperator(V9OperatorConfig(**locked["op_config"]), max_doubling_iters=24, tol=1.0e-10)
    m3_p = V9Parameters(**locked["locked_models"]["M3_STC_Core"]["params"])
    coh0 = bundle["active_arms"][0]
    t1 = op.rollout(coh0.baseline, coh0.segments, m3_p, obs_u_ext=coh0.obs_u_ext, sample_tr_sec=coh0.tr_sec)
    t2 = op.rollout(coh0.baseline, coh0.segments, m3_p, obs_u_ext=coh0.obs_u_ext, sample_tr_sec=coh0.tr_sec)
    assert np.array_equal(t1.FC0, t2.FC0), "Non-zero ULP drift in FC0!"
    assert np.array_equal(t1.ALFF, t2.ALFF), "Non-zero ULP drift in ALFF!"
    assert np.array_equal(t1.FC_lag_asym, t2.FC_lag_asym), "Non-zero ULP drift in FC_lag_asym!"
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(t1.FC0, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(t1.ALFF, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(t1.FC_lag_asym, dtype=np.float64).tobytes())
    det_sha = h.hexdigest()

    return {
        "locked_params": locked,
        "iter6_gate_summary": iter6_rep["gate_summary"],
        "determinism_checksum": f"0.0 ULP exact (ds002766_cast FC0+ALFF+LagAsym SHA-256: {det_sha})",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true", help="Only export v9_locked_params.json and verify 0.0 ULP.")
    parser.add_argument("--pytest-summary", type=str, default="")
    args = parser.parse_args()

    res = export_locked_params()
    print(f"[Freeze] Exported results/v9_freeze/v9_locked_params.json | {res['determinism_checksum']}")
    if args.export_only:
        return

    git_head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    seal_v9_freeze(
        REPO_ROOT,
        locked_params=res["locked_params"],
        summary_metrics=res["iter6_gate_summary"],
        git_commit=git_head,
        pytest_summary=args.pytest_summary,
        determinism_checksum=res["determinism_checksum"],
        locked_files=V9_CORE_LOCKED_FILES,
    )
    verified = assert_phase2_authorized(REPO_ROOT, "10.5281/zenodo.9999999", require_all_core_files=True)
    print(f"[Freeze] Sealed FREEZE_LOG_V9.md ({len(verified['locked_file_sha256'])} files verified 100% byte-for-byte, HEAD={git_head[:12]})")


if __name__ == "__main__":
    main()
