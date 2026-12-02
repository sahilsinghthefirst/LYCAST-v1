from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from brain_rewire.data.adapters import MOUBaseline
from brain_rewire.lyapunov.mou_cayley_smith import (
    continuous_lyapunov_vjp_numpy,
    max_real_eigenvalue,
    mou_sample_at_tr,
    solve_continuous_lyapunov_cayley_smith_numpy,
)

V8_NESTED_MODELS: tuple[str, ...] = (
    "M0_Null",
    "M1_Gain_Only",
    "M2_Fast_Tag",
    "M3_STC_Core",
    "M4_Unified_Sym_STC",
    "M5_Unified_Directed_STC",
)

V8_DEFAULT_TAU_Z_DAYS: float = 1.0 / 24.0
V8_DEFAULT_TAU_C_DAYS: float = 7.0
V8_DEFAULT_TAU_G_DAYS: float = 3.0 / 24.0
V8_DEFAULT_TAU_THETA_DAYS: float = 56.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(
        x_arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x_arr, -60.0, 60.0))),
        np.exp(np.clip(x_arr, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x_arr, -60.0, 60.0))),
    )


def _softplus(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.maximum(x_arr, 0.0) + np.log1p(np.exp(-np.abs(x_arr)))


def smooth_clip_with_grad(
    x: np.ndarray, lo: float, hi: float, beta: float = 40.0
) -> tuple[np.ndarray, np.ndarray]:
    z1 = beta * (x - lo)
    x1 = lo + _softplus(z1) / beta
    z2 = beta * (hi - x1)
    y = hi - _softplus(z2) / beta
    dy_dx = _sigmoid(z1) * _sigmoid(z2)
    return y, dy_dx


def smooth_clip(x: np.ndarray, lo: float, hi: float, beta: float = 40.0) -> np.ndarray:
    y, _ = smooth_clip_with_grad(x, lo, hi, beta=beta)
    return y


def _psi_ratio_and_deriv(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    small = np.abs(xa) < 1.0e-5
    x_safe = np.where(small, 1.0, xa)
    ex = np.exp(-np.clip(x_safe, -60.0, 60.0))
    f_big = (1.0 - ex) / x_safe
    df_big = ((x_safe + 1.0) * ex - 1.0) / (x_safe * x_safe)

    f_small = 1.0 - 0.5 * xa + (xa * xa) / 6.0 - (xa**3) / 24.0 + (xa**4) / 120.0
    df_small = -0.5 + xa / 3.0 - (xa * xa) / 8.0 + (xa**3) / 30.0
    return np.where(small, f_small, f_big), np.where(small, df_small, df_big)


def _etd_psi_and_deriv(c: float, h: float) -> tuple[float, float]:
    x = float(c * h)
    r, dr = _psi_ratio_and_deriv(np.array(x, dtype=np.float64))
    psi = float(h * r)
    dpsi_dc = float((h * h) * dr)
    return psi, dpsi_dc


def row_normalized_abs_weights(W0: np.ndarray) -> np.ndarray:
    W_abs = np.abs(np.asarray(W0, dtype=np.float64)).copy()
    np.fill_diagonal(W_abs, 0.0)
    n = W_abs.shape[0]
    row_sums = W_abs.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1.0e-12
    A_norm = np.zeros_like(W_abs)
    valid = ~zero_rows
    if np.any(valid):
        A_norm[valid] = W_abs[valid] / row_sums[valid]
    if np.any(zero_rows) and n > 1:
        A_norm[zero_rows] = 1.0 / float(n - 1)
        np.fill_diagonal(A_norm, 0.0)
    return A_norm


class V8Parameters(BaseModel):

    eta: float = Field(default=1.00, ge=0.0)
    alpha: float = Field(default=2.20, ge=0.0)
    beta: float = Field(default=0.90, ge=0.0)
    gamma: float = Field(default=0.80, ge=0.0)
    rho: float = Field(default=0.50, ge=0.0, le=1.0)
    lam_act: float = Field(default=0.0, ge=0.0)

    def is_null(self) -> bool:
        return self.eta == 0.0 and self.alpha == 0.0 and self.beta == 0.0 and self.gamma == 0.0


class V8OperatorConfig(BaseModel):

    tau_z_days: float = Field(default=V8_DEFAULT_TAU_Z_DAYS, gt=0.0)
    tau_c_days: float = Field(default=V8_DEFAULT_TAU_C_DAYS, gt=0.0)
    tau_g_days: float = Field(default=V8_DEFAULT_TAU_G_DAYS, gt=0.0)
    tau_theta_days: float = Field(default=V8_DEFAULT_TAU_THETA_DAYS, gt=0.0)

    r_min: float = Field(default=0.02, gt=0.0)
    r_max: float = Field(default=2.5, gt=1.0)
    g_min: float = Field(default=0.20, gt=0.0)
    g_max: float = Field(default=4.5, gt=1.0)
    clip_beta_r: float = Field(default=60.0, gt=0.0)
    clip_beta_g: float = Field(default=60.0, gt=0.0)

    active_gate_eps: float = Field(default=0.15, gt=0.0, lt=0.9)
    active_gate_ka: float = Field(default=25.0, gt=0.0)
    active_gate_kc: float = Field(default=15.0, gt=0.0)
    active_gate_dc: float = Field(default=0.02, ge=0.0)

    hurwitz_margin: float = Field(default=0.05, gt=0.0)
    u_ext_min: float = Field(default=0.05, gt=0.0)

    active_substeps: int = Field(default=2, ge=1)
    rest_geom_ratios: tuple[float, ...] = (0.025, 0.050, 0.100, 0.225, 0.600)
    continuous_first_step_days: float = Field(default=0.04, gt=0.0)
    continuous_growth_ratio: float = Field(default=1.22, gt=1.0)
    continuous_max_substep_days: float = Field(default=1.0, gt=0.0)
    max_exact_cycles: int = Field(default=7, ge=2)
    max_days_per_macro: float = Field(default=3.0, gt=1.0)


@dataclass
class V8SegmentSpec:

    duration_days: float
    u_ext_active: np.ndarray
    mode: str = "continuous"
    pulse_days: float = 0.0
    cycle_days: float = 1.0

    def is_zero_drive(self) -> bool:
        return bool(np.max(np.abs(self.u_ext_active - 1.0)) <= 1.0e-14)


def drive_to_u_ext(drive: np.ndarray, u_ext_min: float = 0.05) -> np.ndarray:
    return np.maximum(1.0 + np.asarray(drive, dtype=np.float64), u_ext_min)


def compute_linear_response_u_ext(
    baseline: MOUBaseline,
    b_stim: np.ndarray,
    kappa_stim: float = 0.55,
    u_ext_min: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(b_stim, dtype=np.float64)
    if b.shape != (baseline.n_rois,):
        raise ValueError(f"b_stim shape {b.shape} != ({baseline.n_rois},)")
    if float(np.max(np.abs(b))) <= 1.0e-14:
        return np.ones(baseline.n_rois, dtype=np.float64), np.zeros(baseline.n_rois, dtype=np.float64)
    dx = -np.linalg.solve(baseline.J0, b)
    max_abs = float(np.max(np.abs(dx)))
    dx_norm = dx / max(max_abs, 1.0e-12)
    u_ext = np.maximum(np.exp(float(kappa_stim) * dx_norm), u_ext_min)
    return u_ext, dx_norm


def build_v8_segment_schedule(
    n_rois: int,
    protocol: str,
    target_nodes: list[int] | np.ndarray,
    drive_amplitude: float,
    total_days: float,
    baseline: MOUBaseline | None = None,
    use_linear_response: bool = False,
    pulse_hours: float = 0.5,
    post_rest_hours: float = 0.25,
    u_ext_min: float = 0.05,
) -> tuple[list[V8SegmentSpec], list[np.ndarray]]:
    ones = np.ones(n_rois, dtype=np.float64)
    nodes = [int(i) for i in target_nodes]

    if use_linear_response:
        if baseline is None:
            raise ValueError("baseline required when use_linear_response=True")
        b_stim = np.zeros(n_rois, dtype=np.float64)
        b_stim[nodes] = np.sign(drive_amplitude) if abs(drive_amplitude) > 0 else 0.0
        u_act, _ = compute_linear_response_u_ext(
            baseline, b_stim, kappa_stim=abs(drive_amplitude), u_ext_min=u_ext_min
        )
    else:
        drv = np.zeros(n_rois, dtype=np.float64)
        drv[nodes] = float(drive_amplitude)
        u_act = drive_to_u_ext(drv, u_ext_min=u_ext_min)

    if protocol == "acute_single":
        segs = [
            V8SegmentSpec(duration_days=pulse_hours / 24.0, u_ext_active=u_act, mode="continuous"),
            V8SegmentSpec(duration_days=post_rest_hours / 24.0, u_ext_active=ones, mode="continuous"),
        ]
        return segs, [ones, ones, ones]

    if protocol == "daily_pulsed":
        segs = [
            V8SegmentSpec(
                duration_days=float(total_days),
                u_ext_active=u_act,
                mode="pulsed",
                pulse_days=pulse_hours / 24.0,
                cycle_days=1.0,
            )
        ]
        return segs, [ones, ones]

    if protocol == "continuous_cast":
        n_cast = max(int(round(total_days)), 1)
        segs = [V8SegmentSpec(duration_days=1.0, u_ext_active=u_act, mode="continuous") for _ in range(n_cast)]
        return segs, [ones] + [u_act for _ in range(n_cast)]

    raise ValueError(f"Unknown V8 protocol '{protocol}'")


def build_one_cycle_microsteps(
    u_ext_active: np.ndarray,
    pulse_days: float,
    cycle_days: float,
    cfg: V8OperatorConfig,
    refine_factor: int = 1,
) -> list[tuple[float, np.ndarray]]:
    rf = max(int(refine_factor), 1)
    n = u_ext_active.shape[0]
    ones = np.ones(n, dtype=np.float64)
    t_act = float(pulse_days)
    t_rest = max(float(cycle_days) - t_act, 0.0)
    out: list[tuple[float, np.ndarray]] = []
    n_a = max(int(cfg.active_substeps) * rf, 1)
    h_a = t_act / float(n_a)
    for _ in range(n_a):
        out.append((h_a, u_ext_active))
    if t_rest > 1.0e-12:
        ratios = np.asarray(cfg.rest_geom_ratios, dtype=np.float64)
        ratios = ratios / float(np.sum(ratios))
        for frac in ratios:
            d_sub = t_rest * float(frac)
            for _ in range(rf):
                out.append((d_sub / float(rf), ones))
    return out


def build_segment_plan(
    seg: V8SegmentSpec,
    cfg: V8OperatorConfig,
    exact_cycles: bool = False,
    refine_factor: int = 1,
) -> dict[str, Any]:
    dt = float(seg.duration_days)
    if dt <= 0.0:
        return {"kind": "empty"}
    rf = max(int(refine_factor), 1)

    def _cont_steps(d_tot: float, u_vec: np.ndarray) -> list[tuple[float, np.ndarray]]:
        if d_tot <= 0.0:
            return []
        h0 = cfg.continuous_first_step_days / float(rf)
        h_max = cfg.continuous_max_substep_days / float(rf)
        gr = cfg.continuous_growth_ratio ** (1.0 / float(rf))
        if d_tot <= h0 * 1.4 and rf == 1:
            return [(d_tot, u_vec)]
        hs: list[float] = []
        rem = d_tot
        h = min(h0, d_tot / float(max(rf, 1)))
        while rem > 1.0e-12:
            if rem <= 1.25 * h:
                hs.append(rem)
                break
            st = min(h, h_max, rem)
            hs.append(st)
            rem -= st
            h = min(h * gr, h_max)
        arr = np.asarray(hs, dtype=np.float64)
        arr *= d_tot / float(np.sum(arr))
        return [(float(x), u_vec) for x in arr]

    if seg.mode != "pulsed" or seg.pulse_days <= 0.0 or seg.pulse_days >= seg.cycle_days - 1.0e-9:
        return {"kind": "continuous", "microsteps": _cont_steps(dt, seg.u_ext_active)}

    n_cycles = max(int(round(dt / seg.cycle_days)), 1)
    cycle_steps = build_one_cycle_microsteps(
        seg.u_ext_active, seg.pulse_days, seg.cycle_days, cfg, refine_factor=rf
    )
    if exact_cycles or n_cycles <= cfg.max_exact_cycles:
        blocks = [1.0] * n_cycles
    else:
        mid_days = n_cycles - 2
        n_macro = max(int(np.ceil(float(mid_days) / float(cfg.max_days_per_macro))), 1)
        m_each = float(mid_days) / float(n_macro)
        blocks = [1.0] + [m_each] * n_macro + [1.0]
    return {
        "kind": "pulsed",
        "cycle_days": float(seg.cycle_days),
        "cycle_steps": cycle_steps,
        "blocks": blocks,
    }


def _etd_geom_sum(r: float, m: float) -> tuple[float, float]:
    rm = float(r**m)
    one_minus_r = 1.0 - float(r)
    if abs(one_minus_r) < 1.0e-12:
        return rm, float(m)
    return rm, (1.0 - rm) / one_minus_r


@dataclass
class V8MOUTrajectory:

    n_times: int
    tr_sec: float
    params: V8Parameters
    Sigma0: np.ndarray
    FC0: np.ndarray
    ALFF: np.ndarray
    FC_lag: np.ndarray
    FC_lag_asym: np.ndarray
    a_active: np.ndarray
    z: np.ndarray
    c: np.ndarray
    R: np.ndarray
    g: np.ndarray
    theta_M: np.ndarray
    phi: np.ndarray
    total_rk2_substeps: int = 0
    max_real_eig: np.ndarray | None = None
    min_sigma_eig: np.ndarray | None = None


@dataclass
class V8RolloutVJPResult:

    loss: float
    grad_eta: float
    grad_alpha: float
    grad_beta: float
    grad_gamma: float
    grad_rho: float
    grad_lam_act: float = 0.0


class V8TwoStageSTCOperator:

    def __init__(
        self,
        config: V8OperatorConfig | None = None,
        max_doubling_iters: int = 24,
        tol: float = 1.0e-12,
    ) -> None:
        self.cfg = config or V8OperatorConfig()
        self.max_doubling_iters = int(max_doubling_iters)
        self.tol = float(tol)

    def _get_theta_ref(self, baseline: MOUBaseline) -> np.ndarray:
        solver_key = (self.max_doubling_iters, self.tol)
        cache = baseline._theta_ref_by_solver
        if cache is None:
            cache = {}
            baseline._theta_ref_by_solver = cache
        cached = cache.get(solver_key)
        if cached is not None and cached.shape == (baseline.n_rois,):
            return cached
        n = baseline.n_rois
        ones_m = np.ones((n, n), dtype=np.float64)
        ones_v = np.ones(n, dtype=np.float64)
        J0, Q0, _, _, _, _ = self.build_system(baseline, ones_m, ones_v, ones_v, enforce_hurwitz=False)
        S0 = solve_continuous_lyapunov_cayley_smith_numpy(
            J0, Q0, max_iters=self.max_doubling_iters, tol=self.tol
        )
        th_ref = np.maximum(np.diag(S0), 1.0e-12)
        cache[solver_key] = th_ref
        return th_ref

    def _compute_R(self, z: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R_raw = 1.0 + z + c
        R, dR_draw = smooth_clip_with_grad(R_raw, self.cfg.r_min, self.cfg.r_max, beta=self.cfg.clip_beta_r)
        np.fill_diagonal(R, 1.0)
        np.fill_diagonal(dR_draw, 0.0)
        return R, dR_draw

    def build_system(
        self,
        baseline: MOUBaseline,
        R: np.ndarray,
        g: np.ndarray,
        u_ext: np.ndarray,
        enforce_hurwitz: bool = True,
        eff_hurwitz_margin: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        W_t = baseline.W0 * R
        np.fill_diagonal(W_t, 0.0)
        J_t = -np.diag(baseline.d0) + g[:, None] * W_t

        if enforce_hurwitz:
            margin = self.cfg.hurwitz_margin if eff_hurwitz_margin is None else float(eff_hurwitz_margin)
            off_abs = np.sum(np.abs(W_t), axis=1) * g
            if float(np.max(-baseline.d0 + off_abs)) >= -margin:
                absc = max_real_eigenvalue(J_t)
                if absc >= -margin:
                    excess = absc + margin
                    d_min = float(np.min(baseline.d0))
                    scale = max(0.05, 1.0 - excess / (absc + d_min + 1.0e-6))
                    J_t = -np.diag(baseline.d0) + (scale * g)[:, None] * W_t
                    absc2 = max_real_eigenvalue(J_t)
                    if absc2 >= -margin:
                        J_t = J_t - (absc2 + margin + 1.0e-3) * np.eye(baseline.n_rois)

        s_vec = g * u_ext
        L0_diag, L0_off = baseline.get_subtr_sqrt_factors()
        L_t = R * L0_off
        np.fill_diagonal(L_t, L0_diag)
        B_t = s_vec[:, None] * L_t
        Sigma_in_t = 0.5 * (B_t @ B_t.T + (B_t @ B_t.T).T)
        return J_t, Sigma_in_t, W_t, s_vec, L_t, B_t

    def _eval_rhs(
        self,
        baseline: MOUBaseline,
        A_norm: np.ndarray,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        thM: np.ndarray,
        u_ext: np.ndarray,
        params: V8Parameters,
        slow_mult: float = 1.0,
        record_tape: bool = False,
        enforce_hurwitz: bool = True,
        eff_hurwitz_margin: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
        R, dR_draw = self._compute_R(z, c)
        g = np.exp(ell)
        J_t, Q_in_t, W_t, s_vec, L_t, B_t = self.build_system(
            baseline, R, g, u_ext, enforce_hurwitz=enforce_hurwitz, eff_hurwitz_margin=eff_hurwitz_margin
        )
        Sigma_act = solve_continuous_lyapunov_cayley_smith_numpy(
            J_t, Q_in_t, max_iters=self.max_doubling_iters, tol=self.tol
        )
        diag_sig = np.maximum(np.diag(Sigma_act), 1.0e-12)
        theta_ref = self._get_theta_ref(baseline)
        a = np.sqrt(diag_sig / theta_ref)

        phi = np.tanh(a * (a - thM))
        Phi = (1.0 - params.rho) * (phi[:, None] * a[None, :]) + params.rho * (a[:, None] * phi[None, :])
        np.fill_diagonal(Phi, 0.0)

        s_R = np.sum(A_norm * R, axis=1)
        row_exc = g * s_R - 1.0
        H = row_exc[:, None] * R
        np.fill_diagonal(H, 0.0)

        sc = _sigmoid(self.cfg.active_gate_kc * (-c - self.cfg.active_gate_dc))
        sa = _sigmoid(self.cfg.active_gate_ka * (a - (1.0 - self.cfg.active_gate_eps)))
        gate = sc * (sa[:, None] * sa[None, :])
        lam_rec = 1.0 + params.lam_act * gate

        inv_tz = 1.0 / self.cfg.tau_z_days
        inv_tc = float(slow_mult) / self.cfg.tau_c_days
        inv_tg = 1.0 / self.cfg.tau_g_days
        inv_tth = float(slow_mult) / self.cfg.tau_theta_days

        dz = inv_tz * (params.eta * Phi - z)
        np.fill_diagonal(dz, 0.0)
        dc = inv_tc * (params.alpha * z - params.beta * H - lam_rec * c)
        np.fill_diagonal(dc, 0.0)
        dell = inv_tg * (-params.gamma * (a - 1.0) - ell)
        dthM = inv_tth * (a * a - thM)

        tape = None
        if record_tape:
            tape = {
                "z": z.copy(),
                "c": c.copy(),
                "ell": ell.copy(),
                "thM": thM.copy(),
                "R": R,
                "dR_draw": dR_draw,
                "g": g,
                "u_ext": u_ext,
                "slow_mult": float(slow_mult),
                "W_t": W_t,
                "J_t": J_t,
                "Q_in_t": Q_in_t,
                "s_vec": s_vec,
                "L_t": L_t,
                "B_t": B_t,
                "Sigma_act": Sigma_act,
                "theta_ref": theta_ref,
                "a": a,
                "phi": phi,
                "Phi": Phi,
                "s_R": s_R,
                "row_exc": row_exc,
                "H": H,
                "sc": sc,
                "sa": sa,
                "gate": gate,
                "lam_rec": lam_rec,
            }
        return dz, dc, dell, dthM, a, phi, tape

    def _backprop_rhs(
        self,
        st: dict[str, Any],
        bar_dz: np.ndarray,
        bar_dc: np.ndarray,
        bar_dell: np.ndarray,
        bar_dthM: np.ndarray,
        baseline: MOUBaseline,
        A_norm: np.ndarray,
        L0_off: np.ndarray,
        params: V8Parameters,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        z, c, R, dR_draw, g, thM = st["z"], st["c"], st["R"], st["dR_draw"], st["g"], st["thM"]
        a, phi, Phi, row_exc, H = st["a"], st["phi"], st["Phi"], st["row_exc"], st["H"]
        sc, sa, gate, lam_rec = st["sc"], st["sa"], st["gate"], st["lam_rec"]
        sm = float(st["slow_mult"])

        inv_tz = 1.0 / self.cfg.tau_z_days
        inv_tc = sm / self.cfg.tau_c_days
        inv_tg = 1.0 / self.cfg.tau_g_days
        inv_tth = sm / self.cfg.tau_theta_days

        bz = bar_dz.copy()
        bc = bar_dc.copy()
        np.fill_diagonal(bz, 0.0)
        np.fill_diagonal(bc, 0.0)

        bz_s = bz * inv_tz
        bc_s = bc * inv_tc
        be_s = bar_dell * inv_tg
        bt_s = bar_dthM * inv_tth

        dPhi_drho = (a[:, None] * phi[None, :]) - (phi[:, None] * a[None, :])
        np.fill_diagonal(dPhi_drho, 0.0)

        grads = {
            "eta": float(np.sum(bz_s * Phi)),
            "alpha": float(np.sum(bc_s * z)),
            "beta": float(-np.sum(bc_s * H)),
            "gamma": float(-np.sum(be_s * (a - 1.0))),
            "rho": float(params.eta * np.sum(bz_s * dPhi_drho)),
            "lam_act": float(-np.sum(bc_s * gate * c)),
        }

        bar_z = -bz_s + params.alpha * bc_s
        bar_c = -bc_s * lam_rec
        bar_ell = -be_s
        bar_a = -params.gamma * be_s + bt_s * (2.0 * a)
        bar_thM = -bt_s
        bar_R = np.zeros_like(R)
        bar_g_het = np.zeros_like(g)

        if params.lam_act != 0.0:
            bar_gate = -bc_s * c * params.lam_act
            bar_c = bar_c - (bar_gate * (sa[:, None] * sa[None, :])) * (
                self.cfg.active_gate_kc * sc * (1.0 - sc)
            )
            bar_sa_i = np.sum(bar_gate * sc * sa[None, :], axis=1)
            bar_sa_j = np.sum(bar_gate * sc * sa[:, None], axis=0)
            bar_a = bar_a + (bar_sa_i + bar_sa_j) * (self.cfg.active_gate_ka * sa * (1.0 - sa))

        if params.beta != 0.0:
            bar_H = -params.beta * bc_s
            bar_R = bar_R + bar_H * row_exc[:, None]
            bar_row_exc = np.sum(bar_H * R, axis=1)
            bar_g_het = bar_row_exc * st["s_R"]
            bar_R = bar_R + (bar_row_exc * g)[:, None] * A_norm

        if params.eta != 0.0:
            bar_Phi = params.eta * bz_s
            bar_phi = (1.0 - params.rho) * np.sum(bar_Phi * a[None, :], axis=1) + params.rho * np.sum(
                bar_Phi * a[:, None], axis=0
            )
            bar_a = (
                bar_a
                + (1.0 - params.rho) * np.sum(bar_Phi * phi[:, None], axis=0)
                + params.rho * np.sum(bar_Phi * phi[None, :], axis=1)
            )
            bar_arg_phi = bar_phi * (1.0 - phi * phi)
            bar_a = bar_a + bar_arg_phi * (2.0 * a - thM)
            bar_thM = bar_thM - bar_arg_phi * a

        bar_diag_sig = bar_a / (2.0 * np.maximum(a, 1.0e-12) * st["theta_ref"])
        bar_Sigma_act = np.diag(bar_diag_sig)
        bar_J_t, bar_Q_in_t = continuous_lyapunov_vjp_numpy(
            st["J_t"],
            st["Q_in_t"],
            st["Sigma_act"],
            bar_Sigma_act,
            max_iters=self.max_doubling_iters,
            tol=self.tol,
        )
        bar_B_t = 2.0 * (bar_Q_in_t @ st["B_t"])
        bar_s_vec = np.sum(bar_B_t * st["L_t"], axis=1)
        bar_L_t = st["s_vec"][:, None] * bar_B_t
        bar_g = bar_g_het + bar_s_vec * st["u_ext"] + np.sum(bar_J_t * st["W_t"], axis=1)
        bar_ell = bar_ell + bar_g * g
        bar_R = bar_R + bar_L_t * L0_off + (g[:, None] * bar_J_t) * baseline.W0
        np.fill_diagonal(bar_R, 0.0)

        bar_R_raw = bar_R * dR_draw
        bar_z = bar_z + bar_R_raw
        bar_c = bar_c + bar_R_raw
        np.fill_diagonal(bar_z, 0.0)
        np.fill_diagonal(bar_c, 0.0)
        return bar_z, bar_c, bar_ell, bar_thM, grads

    def _run_microsteps(
        self,
        microsteps: list[tuple[float, np.ndarray]],
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        thM: np.ndarray,
        baseline: MOUBaseline,
        A_norm: np.ndarray,
        params: V8Parameters,
        ell_lo: float,
        ell_hi: float,
        eff_margin: float,
        record_tape: bool = False,
        enforce_hurwitz: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[dict[str, Any]] | None]:
        cz = 1.0 / self.cfg.tau_z_days
        cc = 1.0 / self.cfg.tau_c_days
        cg = 1.0 / self.cfg.tau_g_days
        ct = 1.0 / self.cfg.tau_theta_days
        tape_list: list[dict[str, Any]] | None = [] if record_tape else None
        n_steps = 0

        for h, u_step in microsteps:
            n_steps += 1
            dz1, dc1, de1, dt1, _, _, st1 = self._eval_rhs(
                baseline, A_norm, z, c, ell, thM, u_step, params,
                slow_mult=1.0, record_tape=record_tape, enforce_hurwitz=enforce_hurwitz,
                eff_hurwitz_margin=eff_margin,
            )
            pz_h, _ = _etd_psi_and_deriv(cz, 0.5 * h)
            pc_h, _ = _etd_psi_and_deriv(cc, 0.5 * h)
            pg_h, _ = _etd_psi_and_deriv(cg, 0.5 * h)
            pt_h, _ = _etd_psi_and_deriv(ct, 0.5 * h)

            z_mid = z + pz_h * dz1
            np.fill_diagonal(z_mid, 0.0)
            c_mid = c + pc_h * dc1
            np.fill_diagonal(c_mid, 0.0)
            ell_mid, dclip_em = smooth_clip_with_grad(ell + pg_h * de1, ell_lo, ell_hi, beta=self.cfg.clip_beta_g)
            thM_mid_raw = thM + pt_h * dt1
            thM_mid = np.maximum(thM_mid_raw, 1.0e-6)

            dz2, dc2, de2, dt2, _, _, st2 = self._eval_rhs(
                baseline, A_norm, z_mid, c_mid, ell_mid, thM_mid, u_step, params,
                slow_mult=1.0, record_tape=record_tape, enforce_hurwitz=enforce_hurwitz,
                eff_hurwitz_margin=eff_margin,
            )
            pz_f, _ = _etd_psi_and_deriv(cz, h)
            pc_f, _ = _etd_psi_and_deriv(cc, h)
            pg_f, _ = _etd_psi_and_deriv(cg, h)
            pt_f, _ = _etd_psi_and_deriv(ct, h)

            z_next = z + pz_f * (dz2 + cz * (z_mid - z))
            np.fill_diagonal(z_next, 0.0)
            c_next = c + pc_f * (dc2 + cc * (c_mid - c))
            np.fill_diagonal(c_next, 0.0)
            ell_next, dclip_ef = smooth_clip_with_grad(
                ell + pg_f * (de2 + cg * (ell_mid - ell)), ell_lo, ell_hi, beta=self.cfg.clip_beta_g
            )
            thM_next_raw = thM + pt_f * (dt2 + ct * (thM_mid - thM))
            thM_next = np.maximum(thM_next_raw, 1.0e-6)

            if tape_list is not None:
                tape_list.append(
                    {
                        "st1": st1, "st2": st2,
                        "cz": cz, "cc": cc, "cg": cg, "ct": ct,
                        "pz_h": pz_h, "pc_h": pc_h, "pg_h": pg_h, "pt_h": pt_h,
                        "pz_f": pz_f, "pc_f": pc_f, "pg_f": pg_f, "pt_f": pt_f,
                        "dclip_em": dclip_em, "dclip_ef": dclip_ef,
                        "mask_tm": (thM_mid_raw > 1.0e-6).astype(np.float64),
                        "mask_tf": (thM_next_raw > 1.0e-6).astype(np.float64),
                    }
                )
            z, c, ell, thM = z_next, c_next, ell_next, thM_next

        return z, c, ell, thM, n_steps, tape_list

    def _backprop_microsteps(
        self,
        tape_list: list[dict[str, Any]],
        bar_z: np.ndarray,
        bar_c: np.ndarray,
        bar_ell: np.ndarray,
        bar_thM: np.ndarray,
        baseline: MOUBaseline,
        A_norm: np.ndarray,
        L0_off: np.ndarray,
        params: V8Parameters,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        tot_g = {k: 0.0 for k in ("eta", "alpha", "beta", "gamma", "rho", "lam_act")}
        for sp in reversed(tape_list):
            cz, cc, cg, ct = sp["cz"], sp["cc"], sp["cg"], sp["ct"]
            pz_f, pc_f, pg_f, pt_f = sp["pz_f"], sp["pc_f"], sp["pg_f"], sp["pt_f"]
            pz_h, pc_h, pg_h, pt_h = sp["pz_h"], sp["pc_h"], sp["pg_h"], sp["pt_h"]

            bz_raw = bar_z.copy()
            np.fill_diagonal(bz_raw, 0.0)
            bc_raw = bar_c.copy()
            np.fill_diagonal(bc_raw, 0.0)
            be_raw = bar_ell * sp["dclip_ef"]
            bt_raw = bar_thM * sp["mask_tf"]

            bar_dz2, bar_dc2, bar_de2, bar_dt2 = bz_raw * pz_f, bc_raw * pc_f, be_raw * pg_f, bt_raw * pt_f
            bar_z_mid = bz_raw * (pz_f * cz)
            bar_c_mid = bc_raw * (pc_f * cc)
            bar_ell_mid = be_raw * (pg_f * cg)
            bar_thM_mid = bt_raw * (pt_f * ct)

            bar_z_prev = bz_raw * (1.0 - pz_f * cz)
            bar_c_prev = bc_raw * (1.0 - pc_f * cc)
            bar_ell_prev = be_raw * (1.0 - pg_f * cg)
            bar_thM_prev = bt_raw * (1.0 - pt_f * ct)

            dz_m, dc_m, de_m, dt_m, g2 = self._backprop_rhs(
                sp["st2"], bar_dz2, bar_dc2, bar_de2, bar_dt2, baseline, A_norm, L0_off, params
            )
            for k in tot_g:
                tot_g[k] += g2[k]

            bar_z_mid = bar_z_mid + dz_m
            np.fill_diagonal(bar_z_mid, 0.0)
            bar_c_mid = bar_c_mid + dc_m
            np.fill_diagonal(bar_c_mid, 0.0)
            bar_ell_mid_raw = (bar_ell_mid + de_m) * sp["dclip_em"]
            bar_thM_mid_raw = (bar_thM_mid + dt_m) * sp["mask_tm"]

            dz_1, dc_1, de_1, dt_1, g1 = self._backprop_rhs(
                sp["st1"],
                bar_z_mid * pz_h,
                bar_c_mid * pc_h,
                bar_ell_mid_raw * pg_h,
                bar_thM_mid_raw * pt_h,
                baseline,
                A_norm,
                L0_off,
                params,
            )
            for k in tot_g:
                tot_g[k] += g1[k]

            bar_z = bar_z_prev + bar_z_mid + dz_1
            np.fill_diagonal(bar_z, 0.0)
            bar_c = bar_c_prev + bar_c_mid + dc_1
            np.fill_diagonal(bar_c, 0.0)
            bar_ell = bar_ell_prev + bar_ell_mid_raw + de_1
            bar_thM = bar_thM_prev + bar_thM_mid_raw + dt_1
        return bar_z, bar_c, bar_ell, bar_thM, tot_g

    def _run_segment(
        self,
        plan: dict[str, Any],
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        thM: np.ndarray,
        baseline: MOUBaseline,
        A_norm: np.ndarray,
        params: V8Parameters,
        ell_lo: float,
        ell_hi: float,
        eff_margin: float,
        record_tape: bool = False,
        enforce_hurwitz: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, dict[str, Any] | None]:
        kind = plan["kind"]
        if kind == "empty":
            return z, c, ell, thM, 0, ({"kind": "empty"} if record_tape else None)

        if kind == "continuous":
            z, c, ell, thM, n_st, tlist = self._run_microsteps(
                plan["microsteps"], z, c, ell, thM, baseline, A_norm, params,
                ell_lo, ell_hi, eff_margin, record_tape=record_tape, enforce_hurwitz=enforce_hurwitz,
            )
            return z, c, ell, thM, n_st, ({"kind": "continuous", "tape": tlist} if record_tape else None)

        cycle_days = float(plan["cycle_days"])
        cycle_steps = plan["cycle_steps"]
        r_c = float(np.exp(-cycle_days / self.cfg.tau_c_days))
        r_th = float(np.exp(-cycle_days / self.cfg.tau_theta_days))
        block_tapes: list[dict[str, Any]] | None = [] if record_tape else None
        tot_steps = 0

        for m in plan["blocks"]:
            if abs(float(m) - 1.0) <= 1.0e-12:
                z, c, ell, thM, n_st, t1 = self._run_microsteps(
                    cycle_steps, z, c, ell, thM, baseline, A_norm, params,
                    ell_lo, ell_hi, eff_margin, record_tape=record_tape, enforce_hurwitz=enforce_hurwitz,
                )
                tot_steps += n_st
                if block_tapes is not None:
                    block_tapes.append({"is_macro": False, "t1": t1})
            else:
                mf = float(m)
                m_half = 0.5 * (mf - 1.0)
                ah_c, bh_c = _etd_geom_sum(r_c, m_half)
                ah_th, bh_th = _etd_geom_sum(r_th, m_half)
                am_c, bm_c = _etd_geom_sum(r_c, mf)
                am_th, bm_th = _etd_geom_sum(r_th, mf)

                c0, th0 = c, thM
                z1, c1, ell1, th1, n_s1, t1 = self._run_microsteps(
                    cycle_steps, z, c0, ell, th0, baseline, A_norm, params,
                    ell_lo, ell_hi, eff_margin, record_tape=record_tape, enforce_hurwitz=enforce_hurwitz,
                )
                tot_steps += n_s1

                c_mid = (ah_c - bh_c * r_c) * c0 + bh_c * c1
                np.fill_diagonal(c_mid, 0.0)
                th_mid_raw = (ah_th - bh_th * r_th) * th0 + bh_th * th1
                th_mid = np.maximum(th_mid_raw, 1.0e-6)

                z2, c2, ell2, th2, n_s2, t2 = self._run_microsteps(
                    cycle_steps, z1, c_mid, ell1, th_mid, baseline, A_norm, params,
                    ell_lo, ell_hi, eff_margin, record_tape=record_tape, enforce_hurwitz=enforce_hurwitz,
                )
                tot_steps += n_s2

                c_new = am_c * c0 + bm_c * c2 - (bm_c * r_c) * c_mid
                np.fill_diagonal(c_new, 0.0)
                th_new_raw = am_th * th0 + bm_th * th2 - (bm_th * r_th) * th_mid
                th_new = np.maximum(th_new_raw, 1.0e-6)

                if block_tapes is not None:
                    block_tapes.append(
                        {
                            "is_macro": True, "t1": t1, "t2": t2,
                            "r_c": r_c, "r_th": r_th,
                            "ah_c": ah_c, "bh_c": bh_c, "ah_th": ah_th, "bh_th": bh_th,
                            "am_c": am_c, "bm_c": bm_c, "am_th": am_th, "bm_th": bm_th,
                            "mask_mid": (th_mid_raw > 1.0e-6).astype(np.float64),
                            "mask_new": (th_new_raw > 1.0e-6).astype(np.float64),
                        }
                    )
                z, c, ell, thM = z2, c_new, ell2, th_new

        return z, c, ell, thM, tot_steps, ({"kind": "pulsed", "blocks": block_tapes} if record_tape else None)

    def _backprop_segment(
        self,
        seg_tape: dict[str, Any],
        bar_z: np.ndarray,
        bar_c: np.ndarray,
        bar_ell: np.ndarray,
        bar_thM: np.ndarray,
        baseline: MOUBaseline,
        A_norm: np.ndarray,
        L0_off: np.ndarray,
        params: V8Parameters,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        tot_g = {k: 0.0 for k in ("eta", "alpha", "beta", "gamma", "rho", "lam_act")}
        kind = seg_tape["kind"]
        if kind == "empty":
            return bar_z, bar_c, bar_ell, bar_thM, tot_g
        if kind == "continuous":
            return self._backprop_microsteps(
                seg_tape["tape"], bar_z, bar_c, bar_ell, bar_thM, baseline, A_norm, L0_off, params
            )

        for bt in reversed(seg_tape["blocks"]):
            if not bt["is_macro"]:
                bar_z, bar_c, bar_ell, bar_thM, g1 = self._backprop_microsteps(
                    bt["t1"], bar_z, bar_c, bar_ell, bar_thM, baseline, A_norm, L0_off, params
                )
                for k in tot_g:
                    tot_g[k] += g1[k]
            else:
                bc = bar_c.copy()
                np.fill_diagonal(bc, 0.0)
                bth = bar_thM * bt["mask_new"]

                bar_c2 = bt["bm_c"] * bc
                bar_th2 = bt["bm_th"] * bth
                bar_c_mid_dir = -(bt["bm_c"] * bt["r_c"]) * bc
                bar_th_mid_dir = -(bt["bm_th"] * bt["r_th"]) * bth
                bar_c0_dir = bt["am_c"] * bc
                bar_th0_dir = bt["am_th"] * bth

                bz_m, bc_m, bell_m, bth_m, g2 = self._backprop_microsteps(
                    bt["t2"], bar_z, bar_c2, bar_ell, bar_th2, baseline, A_norm, L0_off, params
                )
                for k in tot_g:
                    tot_g[k] += g2[k]

                bar_c_mid = bar_c_mid_dir + bc_m
                np.fill_diagonal(bar_c_mid, 0.0)
                bar_th_mid = (bar_th_mid_dir + bth_m) * bt["mask_mid"]

                bar_c1 = bt["bh_c"] * bar_c_mid
                bar_th1 = bt["bh_th"] * bar_th_mid
                bar_c0_mid = (bt["ah_c"] - bt["bh_c"] * bt["r_c"]) * bar_c_mid
                bar_th0_mid = (bt["ah_th"] - bt["bh_th"] * bt["r_th"]) * bar_th_mid

                bz_0, bc_0, bell_0, bth_0, g1 = self._backprop_microsteps(
                    bt["t1"], bz_m, bar_c1, bell_m, bar_th1, baseline, A_norm, L0_off, params
                )
                for k in tot_g:
                    tot_g[k] += g1[k]

                bar_z = bz_0
                np.fill_diagonal(bar_z, 0.0)
                bar_c = bar_c0_dir + bar_c0_mid + bc_0
                np.fill_diagonal(bar_c, 0.0)
                bar_ell = bell_0
                bar_thM = bar_th0_dir + bar_th0_mid + bth_0

        return bar_z, bar_c, bar_ell, bar_thM, tot_g

    def rollout(
        self,
        baseline: MOUBaseline,
        segments: list[V8SegmentSpec],
        params: V8Parameters,
        obs_u_ext: list[np.ndarray] | None = None,
        sample_tr_sec: float | None = None,
        compute_lag_readouts: bool = True,
        lag_readout_indices: set[int] | None = None,
        exact_cycles: bool = False,
        refine_factor: int = 1,
        check_stability: bool = False,
    ) -> V8MOUTrajectory:
        n = baseline.n_rois
        n_times = len(segments) + 1
        ones = np.ones(n, dtype=np.float64)
        obs_u = [ones for _ in range(n_times)] if obs_u_ext is None else [np.asarray(u, dtype=np.float64) for u in obs_u_ext]
        if len(obs_u) != n_times:
            raise ValueError(f"obs_u_ext len {len(obs_u)} != n_times {n_times}")

        tr = baseline.tr_sec if sample_tr_sec is None else float(sample_tr_sec)
        A_norm = row_normalized_abs_weights(baseline.W0)
        ell_lo = float(np.log(self.cfg.g_min))
        ell_hi = float(np.log(self.cfg.g_max))

        z = np.zeros((n, n), dtype=np.float64)
        c = np.zeros((n, n), dtype=np.float64)
        ell = np.zeros(n, dtype=np.float64)
        thM = np.ones(n, dtype=np.float64)

        Sigma0_h = np.empty((n_times, n, n), dtype=np.float64)
        FC0_h = np.empty((n_times, n, n), dtype=np.float64)
        ALFF_h = np.empty((n_times, n), dtype=np.float64)
        FClag_h = np.empty((n_times, n, n), dtype=np.float64)
        FCasym_h = np.empty((n_times, n, n), dtype=np.float64)
        a_h = np.empty((n_times, n), dtype=np.float64)
        z_h = np.empty((n_times, n, n), dtype=np.float64)
        c_h = np.empty((n_times, n, n), dtype=np.float64)
        R_h = np.empty((n_times, n, n), dtype=np.float64)
        g_h = np.empty((n_times, n), dtype=np.float64)
        thM_h = np.empty((n_times, n), dtype=np.float64)
        phi_h = np.empty((n_times, n), dtype=np.float64)
        max_re_h = np.empty(n_times, dtype=np.float64) if check_stability else None
        min_sig_h = np.empty(n_times, dtype=np.float64) if check_stability else None

        base_absc = max_real_eigenvalue(baseline.J0)
        eff_margin = min(self.cfg.hurwitz_margin, 0.5 * abs(base_absc)) if base_absc < 0.0 else self.cfg.hurwitz_margin
        is_null_law = params.is_null()
        at_baseline_fp = True

        base_rd_no_lag: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        base_rd_with_lag: Any = None
        total_substeps = 0

        for t in range(n_times):
            R_cur, _ = self._compute_R(z, c)
            g_cur = np.exp(ell)
            z_h[t], c_h[t], R_h[t], g_h[t], thM_h[t] = z, c, R_cur, g_cur, thM

            u_o = obs_u[t]
            is_exact_base_obs = (is_null_law or at_baseline_fp) and bool(np.max(np.abs(u_o - 1.0)) <= 1.0e-14)
            need_lag = compute_lag_readouts and (lag_readout_indices is None or t in lag_readout_indices)

            if is_exact_base_obs:
                if need_lag:
                    if base_rd_with_lag is None:
                        J0, Q0, _, _, _, _ = self.build_system(
                            baseline, R_cur, g_cur, u_o, eff_hurwitz_margin=eff_margin
                        )
                        base_rd_with_lag = mou_sample_at_tr(
                            J0, Q0, tr_sec=tr, max_iters=self.max_doubling_iters, tol=self.tol
                        )
                    Sigma_t = base_rd_with_lag.Sigma0
                    FC0_h[t] = base_rd_with_lag.FC0
                    ALFF_h[t] = base_rd_with_lag.ALFF
                    FClag_h[t] = base_rd_with_lag.FC_lag
                    FCasym_h[t] = base_rd_with_lag.FC_lag_asym
                else:
                    if base_rd_no_lag is None:
                        J0, Q0, _, _, _, _ = self.build_system(
                            baseline, R_cur, g_cur, u_o, eff_hurwitz_margin=eff_margin
                        )
                        S0 = solve_continuous_lyapunov_cayley_smith_numpy(
                            J0, Q0, max_iters=self.max_doubling_iters, tol=self.tol
                        )
                        al0 = np.maximum(np.diag(S0), 1.0e-12)
                        sd0 = np.sqrt(al0)
                        fc0 = np.clip(S0 / np.outer(sd0, sd0), -1.0, 1.0)
                        np.fill_diagonal(fc0, 1.0)
                        base_rd_no_lag = (S0, 0.5 * (fc0 + fc0.T), al0)
                    Sigma_t, FC0_h[t], ALFF_h[t] = base_rd_no_lag
                    FClag_h[t] = 0.0
                    FCasym_h[t] = 0.0
                if check_stability:
                    max_re_h[t] = base_absc
                    min_sig_h[t] = float(np.min(np.linalg.eigvalsh(0.5 * (Sigma_t + Sigma_t.T))))
            else:
                J_obs, Q_obs, _, _, _, _ = self.build_system(
                    baseline, R_cur, g_cur, u_o, eff_hurwitz_margin=eff_margin
                )
                if check_stability:
                    absc = max_real_eigenvalue(J_obs)
                    max_re_h[t] = absc
                    if not np.isfinite(absc) or absc >= 0.0:
                        raise RuntimeError(f"V8 Hurwitz violation at t={t}: max_re={absc:.6e}")
                if need_lag:
                    rd = mou_sample_at_tr(
                        J_obs, Q_obs, tr_sec=tr, max_iters=self.max_doubling_iters, tol=self.tol
                    )
                    Sigma_t = rd.Sigma0
                    FC0_h[t] = rd.FC0
                    ALFF_h[t] = rd.ALFF
                    FClag_h[t] = rd.FC_lag
                    FCasym_h[t] = rd.FC_lag_asym
                else:
                    Sigma_t = solve_continuous_lyapunov_cayley_smith_numpy(
                        J_obs, Q_obs, max_iters=self.max_doubling_iters, tol=self.tol
                    )
                    alff = np.maximum(np.diag(Sigma_t), 1.0e-12)
                    sd = np.sqrt(alff)
                    fc0 = np.clip(Sigma_t / np.outer(sd, sd), -1.0, 1.0)
                    np.fill_diagonal(fc0, 1.0)
                    FC0_h[t] = 0.5 * (fc0 + fc0.T)
                    ALFF_h[t] = alff
                    FClag_h[t] = 0.0
                    FCasym_h[t] = 0.0
                if check_stability:
                    min_ev = float(np.min(np.linalg.eigvalsh(0.5 * (Sigma_t + Sigma_t.T))))
                    min_sig_h[t] = min_ev
                    if not np.isfinite(min_ev) or min_ev <= 0.0:
                        raise RuntimeError(f"V8 SPD Sigma violation at t={t}: min_eig={min_ev:.6e}")

            Sigma0_h[t] = Sigma_t
            a_obs = np.sqrt(np.maximum(np.diag(Sigma_t), 1.0e-12) / baseline.theta)
            a_h[t] = a_obs
            phi_h[t] = np.tanh(a_obs * (a_obs - thM))

            if t == n_times - 1 or is_null_law:
                continue

            seg = segments[t]
            if at_baseline_fp and seg.is_zero_drive():
                continue
            at_baseline_fp = False

            plan = build_segment_plan(seg, self.cfg, exact_cycles=exact_cycles, refine_factor=refine_factor)
            z, c, ell, thM, n_st, _ = self._run_segment(
                plan, z, c, ell, thM, baseline, A_norm, params,
                ell_lo, ell_hi, eff_margin, record_tape=False, enforce_hurwitz=True,
            )
            total_substeps += n_st

        return V8MOUTrajectory(
            n_times=n_times,
            tr_sec=tr,
            params=params,
            Sigma0=Sigma0_h,
            FC0=FC0_h,
            ALFF=ALFF_h,
            FC_lag=FClag_h,
            FC_lag_asym=FCasym_h,
            a_active=a_h,
            z=z_h,
            c=c_h,
            R=R_h,
            g=g_h,
            theta_M=thM_h,
            phi=phi_h,
            total_rk2_substeps=total_substeps,
            max_real_eig=max_re_h,
            min_sigma_eig=min_sig_h,
        )

    def rollout_vjp(
        self,
        baseline: MOUBaseline,
        segments: list[V8SegmentSpec],
        params: V8Parameters,
        dL_dSigma0: np.ndarray,
        obs_u_ext: list[np.ndarray] | None = None,
        exact_cycles: bool = False,
        refine_factor: int = 1,
    ) -> V8RolloutVJPResult:
        n = baseline.n_rois
        n_times = len(segments) + 1
        ones = np.ones(n, dtype=np.float64)
        obs_u = [ones for _ in range(n_times)] if obs_u_ext is None else [np.asarray(u, dtype=np.float64) for u in obs_u_ext]
        G_sig = np.asarray(dL_dSigma0, dtype=np.float64)
        if G_sig.shape != (n_times, n, n):
            raise ValueError(f"dL_dSigma0 shape {G_sig.shape} != ({n_times}, {n}, {n})")

        A_norm = row_normalized_abs_weights(baseline.W0)
        _, L0_off = baseline.get_subtr_sqrt_factors()
        ell_lo = float(np.log(self.cfg.g_min))
        ell_hi = float(np.log(self.cfg.g_max))
        base_absc = max_real_eigenvalue(baseline.J0)
        eff_margin = min(self.cfg.hurwitz_margin, 0.5 * abs(base_absc)) if base_absc < 0.0 else self.cfg.hurwitz_margin

        z = np.zeros((n, n), dtype=np.float64)
        c = np.zeros((n, n), dtype=np.float64)
        ell = np.zeros(n, dtype=np.float64)
        thM = np.ones(n, dtype=np.float64)

        obs_tapes: list[dict[str, Any]] = []
        seg_tapes: list[dict[str, Any]] = []
        loss = 0.0

        for t in range(n_times):
            R_cur, dR_cur = self._compute_R(z, c)
            g_cur = np.exp(ell)
            u_o = obs_u[t]
            J_o, Q_o, W_o, s_o, L_o, B_o = self.build_system(
                baseline, R_cur, g_cur, u_o, enforce_hurwitz=False, eff_hurwitz_margin=eff_margin
            )
            S_o = solve_continuous_lyapunov_cayley_smith_numpy(
                J_o, Q_o, max_iters=self.max_doubling_iters, tol=self.tol
            )
            loss += float(np.sum(G_sig[t] * S_o))
            obs_tapes.append(
                {
                    "dR_draw": dR_cur, "g": g_cur, "u_o": u_o,
                    "J_o": J_o, "Q_o": Q_o, "W_o": W_o, "s_o": s_o, "L_o": L_o, "B_o": B_o, "S_o": S_o,
                }
            )
            if t == n_times - 1:
                break

            plan = build_segment_plan(
                segments[t], self.cfg, exact_cycles=exact_cycles, refine_factor=refine_factor
            )
            z, c, ell, thM, _, stape = self._run_segment(
                plan, z, c, ell, thM, baseline, A_norm, params,
                ell_lo, ell_hi, eff_margin, record_tape=True, enforce_hurwitz=False,
            )
            seg_tapes.append(stape)

        bar_z = np.zeros((n, n), dtype=np.float64)
        bar_c = np.zeros((n, n), dtype=np.float64)
        bar_ell = np.zeros(n, dtype=np.float64)
        bar_thM = np.zeros(n, dtype=np.float64)
        tot_g = {k: 0.0 for k in ("eta", "alpha", "beta", "gamma", "rho", "lam_act")}

        for t in range(n_times - 1, -1, -1):
            ot = obs_tapes[t]
            bJ_o, bQ_o = continuous_lyapunov_vjp_numpy(
                ot["J_o"], ot["Q_o"], ot["S_o"], G_sig[t],
                max_iters=self.max_doubling_iters, tol=self.tol,
            )
            bB_o = 2.0 * (bQ_o @ ot["B_o"])
            bs_o = np.sum(bB_o * ot["L_o"], axis=1)
            bL_o = ot["s_o"][:, None] * bB_o
            bg_o = bs_o * ot["u_o"] + np.sum(bJ_o * ot["W_o"], axis=1)
            bar_ell = bar_ell + bg_o * ot["g"]
            bR_o = bL_o * L0_off + (ot["g"][:, None] * bJ_o) * baseline.W0
            np.fill_diagonal(bR_o, 0.0)
            bR_raw = bR_o * ot["dR_draw"]
            bar_z = bar_z + bR_raw
            bar_c = bar_c + bR_raw

            if t == 0:
                break

            bar_z, bar_c, bar_ell, bar_thM, sg = self._backprop_segment(
                seg_tapes[t - 1], bar_z, bar_c, bar_ell, bar_thM, baseline, A_norm, L0_off, params
            )
            for k in tot_g:
                tot_g[k] += sg[k]

        return V8RolloutVJPResult(
            loss=loss,
            grad_eta=tot_g["eta"],
            grad_alpha=tot_g["alpha"],
            grad_beta=tot_g["beta"],
            grad_gamma=tot_g["gamma"],
            grad_rho=tot_g["rho"],
            grad_lam_act=tot_g["lam_act"],
        )


def _build_mou_sys_hurwitz(
    baseline: MOUBaseline, R: np.ndarray, g: np.ndarray, s_vec: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    W_t = baseline.W0 * R
    np.fill_diagonal(W_t, 0.0)
    J_t = -np.diag(baseline.d0) + g[:, None] * W_t
    if float(np.max(-baseline.d0 + np.sum(np.abs(W_t), axis=1) * g)) >= -margin:
        absc = max_real_eigenvalue(J_t)
        if absc >= -margin:
            d_min = float(np.min(baseline.d0))
            scale = max(0.05, 1.0 - (absc + margin) / (absc + d_min + 1.0e-6))
            J_t = -np.diag(baseline.d0) + (scale * g)[:, None] * W_t
            absc2 = max_real_eigenvalue(J_t)
            if absc2 >= -margin:
                J_t = J_t - (absc2 + margin + 1.0e-3) * np.eye(baseline.n_rois)
    L0_diag, L0_off = baseline.get_subtr_sqrt_factors()
    L_t = R * L0_off
    np.fill_diagonal(L_t, L0_diag)
    B_t = s_vec[:, None] * L_t
    Q = B_t @ B_t.T
    return J_t, 0.5 * (Q + Q.T)


def _fc0_and_alff_from_sigma(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alff = np.maximum(np.diag(S), 1.0e-12)
    sd = np.sqrt(alff)
    fc0 = np.clip(S / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(fc0, 1.0)
    return 0.5 * (fc0 + fc0.T), alff


def v6_openloop_bcm_send_rollout(
    baseline: MOUBaseline,
    drive_schedule: np.ndarray,
    dt_steps: np.ndarray,
    w_bcm_send: float = 0.4541,
    tau_theta: float = 56.0,
    tol: float = 1.0e-10,
) -> tuple[np.ndarray, np.ndarray]:
    drv = np.asarray(drive_schedule, dtype=np.float64)
    steps = np.asarray(dt_steps, dtype=np.float64)
    n_steps, n = drv.shape
    R = np.ones((n, n), dtype=np.float64)
    g = np.ones(n, dtype=np.float64)
    u = np.ones(n, dtype=np.float64)
    thM = np.ones(n, dtype=np.float64)
    FC0_h = np.empty((n_steps, n, n), dtype=np.float64)
    ALFF_h = np.empty((n_steps, n), dtype=np.float64)

    for t in range(n_steps):
        s_vec = g * np.sqrt(np.maximum(1.0 + drv[t], 1.0e-4))
        J_t, Q_t = _build_mou_sys_hurwitz(baseline, R, g, s_vec, margin=0.05)
        S_t = solve_continuous_lyapunov_cayley_smith_numpy(J_t, Q_t, max_iters=20, tol=tol)
        FC0_h[t], ALFF_h[t] = _fc0_and_alff_from_sigma(S_t)

        dt_t = float(steps[t])
        u = u + min(1.0, dt_t / 0.01) * (np.diag(S_t) / baseline.theta - u)
        n_sub = max(1, int(np.ceil(dt_t / 5.0)))
        dt_s = dt_t / float(n_sub)
        decay_th = float(np.exp(-dt_s / tau_theta))
        u_pow = np.maximum(u, 1.0e-8) ** 2.0
        psi_g_r, _ = _psi_ratio_and_deriv(np.array(0.18 * dt_s))
        psi_g = dt_s * float(psi_g_r)
        su = _sigmoid(25.0 * (u - 0.85))
        su_outer = su[:, None] * su[None, :]
        for _ in range(n_sub):
            phi_s = np.tanh(u * (u - thM))
            F_conn = np.zeros((n, n), dtype=np.float64) + w_bcm_send * phi_s[None, :]
            sr = _sigmoid(15.0 * (0.98 - R))
            lam_eff = 0.14 + 0.35 * (sr * su_outer)
            psi_r_ratio, _ = _psi_ratio_and_deriv(lam_eff * dt_s)
            R = smooth_clip(R + (dt_s * psi_r_ratio) * (0.28 * F_conn - lam_eff * (R - 1.0)), 0.02, 2.2, beta=40.0)
            np.fill_diagonal(R, 1.0)
            g = smooth_clip(g + psi_g * (-0.18 * (g - 1.0)), 0.5, 1.8, beta=80.0)
            thM = u_pow + (thM - u_pow) * decay_th
    return FC0_h, ALFF_h


def v7_closed_loop_m4_rollout(
    baseline: MOUBaseline,
    drive_schedule: np.ndarray,
    dt_steps: np.ndarray,
    params_dict: dict[str, float],
    tol: float = 1.0e-10,
) -> tuple[np.ndarray, np.ndarray]:
    eta = float(params_dict["eta"])
    beta = float(params_dict["beta"])
    gamma = float(params_dict["gamma"])
    lam_pass = float(params_dict["lam_pass"])
    lam_act = float(params_dict["lam_act"])
    tau_theta = float(params_dict["tau_theta"])

    drv = np.asarray(drive_schedule, dtype=np.float64)
    steps = np.asarray(dt_steps, dtype=np.float64)
    n_times, n = drv.shape
    A_norm = row_normalized_abs_weights(baseline.W0)
    R = np.ones((n, n), dtype=np.float64)
    ell = np.zeros(n, dtype=np.float64)
    thM = np.ones(n, dtype=np.float64)
    ell_lo, ell_hi = float(np.log(0.15)), float(np.log(4.5))
    c_R, c_ell, c_th = lam_pass + beta, gamma, 1.0 / tau_theta
    base_absc = max_real_eigenvalue(baseline.J0)
    eff_margin = min(0.05, 0.5 * abs(base_absc)) if base_absc < 0.0 else 0.05

    def _rhs(Rm: np.ndarray, em: np.ndarray, tm: np.ndarray, u_seg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gm = np.exp(em)
        Jt, Qt = _build_mou_sys_hurwitz(baseline, Rm, gm, gm * u_seg, margin=0.05)
        Sa = solve_continuous_lyapunov_cayley_smith_numpy(Jt, Qt, max_iters=24, tol=tol)
        a = np.sqrt(np.maximum(np.diag(Sa), 1.0e-12) / baseline.theta)
        phi = np.tanh(a * (a - tm))
        Phi = 0.5 * (phi[:, None] * a[None, :] + a[:, None] * phi[None, :])
        np.fill_diagonal(Phi, 0.0)
        H = (gm * np.sum(A_norm * Rm, axis=1) - 1.0)[:, None] * Rm
        np.fill_diagonal(H, 0.0)
        sr = _sigmoid(15.0 * (0.98 - Rm))
        sa = _sigmoid(25.0 * (a - 0.85))
        lam_eff = lam_pass + lam_act * (sr * (sa[:, None] * sa[None, :]))
        dR = eta * Phi - beta * H - lam_eff * (Rm - 1.0)
        np.fill_diagonal(dR, 0.0)
        return dR, -gamma * (a - 1.0), (a * a - tm) / tau_theta

    def _sub_grid(dt: float) -> np.ndarray:
        if dt <= 0.0:
            return np.zeros(0, dtype=np.float64)
        if dt <= 0.06 * 1.5:
            return np.array([dt], dtype=np.float64)
        out: list[float] = []
        rem, h = dt, min(0.06, dt)
        while rem > 1.0e-12:
            if rem <= 1.25 * h:
                out.append(rem)
                break
            st = min(h, 2.0, rem)
            out.append(st)
            rem -= st
            h = min(h * 1.14, 2.0)
        arr = np.asarray(out, dtype=np.float64)
        arr *= dt / float(np.sum(arr))
        return arr

    FC0_h = np.empty((n_times, n, n), dtype=np.float64)
    ALFF_h = np.empty((n_times, n), dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    for t in range(n_times):
        g_cur = np.exp(ell)
        Jo, Qo = _build_mou_sys_hurwitz(baseline, R, g_cur, g_cur * ones, margin=eff_margin)
        So = solve_continuous_lyapunov_cayley_smith_numpy(Jo, Qo, max_iters=24, tol=tol)
        FC0_h[t], ALFF_h[t] = _fc0_and_alff_from_sigma(So)
        if t == n_times - 1 or (eta == 0.0 and beta == 0.0 and gamma == 0.0):
            continue
        u_seg = np.maximum(1.0 + drv[t], 0.05)
        for h in _sub_grid(float(steps[t])):
            dR1, de1, dt1 = _rhs(R, ell, thM, u_seg)
            pR_h, _ = _etd_psi_and_deriv(c_R, 0.5 * h)
            pe_h, _ = _etd_psi_and_deriv(c_ell, 0.5 * h)
            pt_h, _ = _etd_psi_and_deriv(c_th, 0.5 * h)
            R_mid, _ = smooth_clip_with_grad(R + pR_h * dR1, 0.02, 2.5, beta=60.0)
            np.fill_diagonal(R_mid, 1.0)
            ell_mid, _ = smooth_clip_with_grad(ell + pe_h * de1, ell_lo, ell_hi, beta=60.0)
            thM_mid = np.maximum(thM + pt_h * dt1, 1.0e-6)
            dR2, de2, dt2 = _rhs(R_mid, ell_mid, thM_mid, u_seg)
            pR_f, _ = _etd_psi_and_deriv(c_R, h)
            pe_f, _ = _etd_psi_and_deriv(c_ell, h)
            pt_f, _ = _etd_psi_and_deriv(c_th, h)
            R, _ = smooth_clip_with_grad(R + pR_f * (dR2 + c_R * (R_mid - R)), 0.02, 2.5, beta=60.0)
            np.fill_diagonal(R, 1.0)
            ell, _ = smooth_clip_with_grad(ell + pe_f * (de2 + c_ell * (ell_mid - ell)), ell_lo, ell_hi, beta=60.0)
            thM = np.maximum(thM + pt_f * (dt2 + c_th * (thM_mid - thM)), 1.0e-6)
    return FC0_h, ALFF_h
