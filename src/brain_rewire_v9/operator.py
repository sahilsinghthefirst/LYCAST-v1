from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from brain_rewire_v9.lyapunov import (
    continuous_lyapunov_vjp,
    max_real_eigenvalue,
    mou_sample_at_dt,
    solve_continuous_lyapunov_cayley_smith,
)

V9_NESTED_MODELS: tuple[str, ...] = (
    "M0_RTM",
    "M1_Gain_Only",
    "M2_Fast_Tag",
    "M3_STC_Core",
    "M4_Unified_Sym_STC",
    "M5_Unified_Directed_STC",
    "M_Lin2R",
)

V9_DEFAULT_TAU_Z_DAYS: float = 1.0 / 24.0
V9_DEFAULT_TAU_C_DAYS: float = 7.0
V9_DEFAULT_TAU_G_DAYS: float = 3.0 / 24.0
V9_DEFAULT_TAU_THETA_DAYS: float = 56.0


def _psi_ratio_and_deriv(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    small = np.abs(xa) < 1.0e-4
    xs = np.where(small, 1.0, xa)
    ex = np.exp(-np.clip(xs, -60.0, 60.0))
    f_std = (1.0 - ex) / xs
    df_std = (ex * (xs + 1.0) - 1.0) / (xs * xs)
    f_tay = 1.0 - 0.5 * xa + (xa * xa) / 6.0 - (xa * xa * xa) / 24.0 + (xa**4) / 120.0
    df_tay = -0.5 + xa / 3.0 - (xa * xa) / 8.0 + (xa * xa * xa) / 30.0
    return np.where(small, f_tay, f_std), np.where(small, df_tay, df_std)


def _etd_factors(rate: np.ndarray | float, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.asarray(rate, dtype=np.float64)
    x = r * float(dt)
    exp_dt = np.exp(-np.clip(x, -60.0, 60.0))
    f, df = _psi_ratio_and_deriv(x)
    psi_dt = float(dt) * f
    d_exp_dr = -float(dt) * exp_dt
    d_psi_dr = (float(dt) ** 2) * df
    return exp_dt, psi_dt, d_exp_dr, d_psi_dr


def _smooth_abs_eps(z: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    rad = np.sqrt(z * z + eps * eps)
    return rad - eps, z / rad


def _tanh_bound(x: np.ndarray, bound: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.tanh(x / bound)
    return bound * t, 1.0 - t * t


def _smooth_exp_bound(ell: np.ndarray, g_min: float, g_max: float) -> tuple[np.ndarray, np.ndarray]:
    lo_l = float(np.log(g_min))
    hi_l = float(np.log(g_max))
    pos = ell >= 0.0
    scale = np.where(pos, hi_l, -lo_l)
    t = np.tanh(ell / scale)
    l_eff = scale * t
    dl_eff = 1.0 - t * t
    g = np.exp(l_eff)
    dg_dell = g * dl_eff
    return g, dg_dell


def build_structural_gate_matrix(
    C0: np.ndarray | None, n_rois: int, floor_eps: float = 0.05, add_homotopic: bool = True
) -> np.ndarray:
    if C0 is None:
        ct = np.ones((n_rois, n_rois), dtype=np.float64)
        np.fill_diagonal(ct, 0.0)
        return ct
    cs = 0.5 * (np.asarray(C0, dtype=np.float64)[:n_rois, :n_rois] + np.asarray(C0, dtype=np.float64)[:n_rois, :n_rois].T)
    cs = np.maximum(cs, 0.0)
    np.fill_diagonal(cs, 0.0)
    nz = cs > 0.0
    log_c = np.log1p(cs)
    mx = float(np.max(log_c))
    norm_c = log_c / mx if mx > 1.0e-12 else np.zeros_like(cs)
    ct = np.where(nz, np.maximum(norm_c, float(floor_eps)), 0.0)
    if add_homotopic and n_rois % 2 == 0:
        half = n_rois // 2
        idx = np.arange(half)
        ct[idx, idx + half] = np.maximum(ct[idx, idx + half], float(floor_eps))
        ct[idx + half, idx] = np.maximum(ct[idx + half, idx], float(floor_eps))
    np.fill_diagonal(ct, 0.0)
    return 0.5 * (ct + ct.T)


@dataclass
class V9Baseline:

    d0: np.ndarray
    W0: np.ndarray
    Sigma_in0: np.ndarray
    theta: np.ndarray
    tr_sec: float
    C_tilde: np.ndarray | None = None
    theta_M_init: np.ndarray | None = None
    rho_reliability: float = 0.85
    fc0_baseline: np.ndarray | None = None
    _L0_diag: np.ndarray | None = None
    _L0_off: np.ndarray | None = None
    _s_W: float | None = None
    _s_L: float | None = None
    _A_norm: np.ndarray | None = None
    _theta_ref_by_solver: dict[tuple[int, float], np.ndarray] = field(default_factory=dict)

    @property
    def J0(self) -> np.ndarray:
        return -np.diag(self.d0) + self.W0

    @property
    def n_rois(self) -> int:
        return int(self.d0.shape[0])

    def get_factors(self) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
        n = self.n_rois
        if self._L0_diag is None or self._L0_off is None:
            q_sym = 0.5 * (self.Sigma_in0 + self.Sigma_in0.T)
            ev, V = np.linalg.eigh(q_sym)
            L0 = (V * np.sqrt(np.maximum(ev, 0.0))[None, :]) @ V.T
            L0 = 0.5 * (L0 + L0.T)
            self._L0_diag = np.diag(L0).copy()
            L0_off = L0.copy()
            np.fill_diagonal(L0_off, 0.0)
            self._L0_off = L0_off
        if self._s_W is None or self._s_L is None:
            w_off = self.W0.copy()
            np.fill_diagonal(w_off, 0.0)
            denom = max(n * (n - 1), 1)
            self._s_W = float(np.sqrt(np.sum(w_off * w_off) / denom))
            self._s_L = float(np.sqrt(np.sum(self._L0_off * self._L0_off) / denom))
        if self.C_tilde is None:
            self.C_tilde = build_structural_gate_matrix(None, n)
        if self._A_norm is None:
            w_abs = np.abs(self.W0)
            np.fill_diagonal(w_abs, 0.0)
            rs = np.sum(w_abs, axis=1, keepdims=True)
            self._A_norm = np.where(rs > 1.0e-12, w_abs / np.maximum(rs, 1.0e-12), 0.0)
        return self._L0_diag, self._L0_off, self._s_W, self._s_L, self.C_tilde, self._A_norm

    def get_theta_m_init(self) -> np.ndarray:
        if self.theta_M_init is None:
            return np.ones(self.n_rois, dtype=np.float64)
        return np.asarray(self.theta_M_init, dtype=np.float64)

    @classmethod
    def from_generator(
        cls,
        J0: np.ndarray,
        Sigma_in0: np.ndarray,
        tr_sec: float,
        C_tilde: np.ndarray | None = None,
        theta_M_init: np.ndarray | None = None,
        rho_reliability: float = 0.85,
        hurwitz_margin: float = 0.05,
    ) -> V9Baseline:
        J = np.array(J0, dtype=np.float64, copy=True)
        Q = 0.5 * (np.asarray(Sigma_in0, dtype=np.float64) + np.asarray(Sigma_in0, dtype=np.float64).T)
        d0 = np.maximum(-np.diag(J), hurwitz_margin)
        W0 = J.copy()
        np.fill_diagonal(W0, 0.0)
        Jc = -np.diag(d0) + W0
        absc = max_real_eigenvalue(Jc)
        if absc >= -hurwitz_margin:
            d0 = d0 + (absc + hurwitz_margin + 1.0e-3)
            Jc = -np.diag(d0) + W0
        S0 = solve_continuous_lyapunov_cayley_smith(Jc, Q, max_iters=26, tol=1.0e-13)
        th = np.maximum(np.diag(S0), 1.0e-12)
        sd = np.sqrt(th)
        fc0 = np.clip(S0 / np.outer(sd, sd), -1.0, 1.0)
        np.fill_diagonal(fc0, 1.0)
        return cls(
            d0=d0,
            W0=W0,
            Sigma_in0=Q,
            theta=th,
            tr_sec=float(tr_sec),
            C_tilde=C_tilde,
            theta_M_init=theta_M_init,
            rho_reliability=float(rho_reliability),
            fc0_baseline=0.5 * (fc0 + fc0.T),
        )


class V9Parameters(BaseModel):
    eta: float = Field(default=1.00, ge=0.0)
    alpha: float = Field(default=2.00, ge=0.0)
    beta: float = Field(default=0.0, ge=0.0)
    gamma: float = Field(default=1.00, ge=0.0)
    rho: float = Field(default=0.50, ge=0.0, le=1.0)

    def is_null(self) -> bool:
        return self.eta == 0.0 and self.alpha == 0.0 and self.beta == 0.0 and self.gamma == 0.0


class V9OperatorConfig(BaseModel):
    tau_z_days: float = Field(default=V9_DEFAULT_TAU_Z_DAYS, gt=0.0)
    tau_c_days: float = Field(default=V9_DEFAULT_TAU_C_DAYS, gt=0.0)
    tau_g_days: float = Field(default=V9_DEFAULT_TAU_G_DAYS, gt=0.0)
    tau_theta_days: float = Field(default=V9_DEFAULT_TAU_THETA_DAYS, gt=0.0)

    coupling_mode: str = Field(default="additive")
    hybrid_additive_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    noise_invariant_sw: bool = Field(default=False)
    bcm_mode: str = Field(default="poly")
    delta_bound: float = Field(default=1.50, gt=0.1)
    capture_bound_cb: float = Field(default=0.65, gt=0.05, lt=1.0)
    capture_eps: float = Field(default=1.0e-4, gt=0.0)
    lam_rec: float = Field(default=1.0, gt=0.0)

    g_min: float = Field(default=0.20, gt=0.0)
    g_max: float = Field(default=4.50, gt=1.0)
    hurwitz_margin: float = Field(default=0.05, gt=0.0)
    u_ext_min: float = Field(default=0.05, gt=0.0)

    gate_bcm_by_drive: bool = Field(default=False)

    active_substeps: int = Field(default=2, ge=1)
    rest_geom_ratios: tuple[float, ...] = (0.025, 0.050, 0.100, 0.225, 0.600)
    continuous_first_step_days: float = Field(default=0.04, gt=0.0)
    continuous_growth_ratio: float = Field(default=1.25, gt=1.0)
    continuous_max_substep_days: float = Field(default=1.0, gt=0.0)
    max_exact_cycles: int = Field(default=7, ge=2)
    max_days_per_macro: float = Field(default=14.0, gt=1.0)


@dataclass
class V9SegmentSpec:
    duration_days: float
    u_ext_active: np.ndarray
    mode: str = "continuous"
    pulse_days: float = 0.0
    cycle_days: float = 1.0

    def is_zero_drive(self) -> bool:
        return bool(np.max(np.abs(self.u_ext_active - 1.0)) <= 1.0e-14)


@dataclass
class V9Trajectory:
    FC0: np.ndarray
    ALFF: np.ndarray
    FC_lag_asym: np.ndarray
    z_end: np.ndarray
    c_end: np.ndarray
    ell_end: np.ndarray
    theta_M_end: np.ndarray
    max_abs_c: float
    worst_max_real_eig: float
    worst_min_sigma_eig: float
    n_microsteps: int


def drive_to_u_ext(drive: np.ndarray, u_ext_min: float = 0.05) -> np.ndarray:
    return np.maximum(1.0 + np.asarray(drive, dtype=np.float64), u_ext_min)


def compute_linear_response_u_ext(
    baseline: V9Baseline,
    b_stim: np.ndarray,
    kappa_stim: float = 0.50,
    u_ext_min: float = 0.05,
    resolvent_damping: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(b_stim, dtype=np.float64)
    if float(np.max(np.abs(b))) <= 1.0e-14:
        return np.ones(baseline.n_rois, dtype=np.float64), np.zeros(baseline.n_rois, dtype=np.float64)
    if float(resolvent_damping) > 0.0:
        omega = float(resolvent_damping) * float(np.mean(baseline.d0))
        A = omega * np.eye(baseline.n_rois, dtype=np.float64) - baseline.J0
        dx = np.linalg.solve(A, b)
    else:
        dx = -np.linalg.solve(baseline.J0, b)
    dx_norm = dx / max(float(np.max(np.abs(dx))), 1.0e-12)
    u_ext = np.maximum(np.exp(float(kappa_stim) * dx_norm), u_ext_min)
    return u_ext, dx_norm


class V9TwoStageSTCOperator:

    def __init__(self, cfg: V9OperatorConfig | None = None, max_doubling_iters: int = 26, tol: float = 1.0e-11) -> None:
        self.cfg = cfg or V9OperatorConfig()
        self.max_doubling_iters = int(max_doubling_iters)
        self.tol = float(tol)

    def _get_theta_ref(self, baseline: V9Baseline) -> np.ndarray:
        key = (self.max_doubling_iters, self.tol)
        if key not in baseline._theta_ref_by_solver:
            L0_diag, L0_off, _, _, _, _ = baseline.get_factors()
            L0_full = np.diag(L0_diag) + L0_off
            Q_exact = 0.5 * (L0_full @ L0_full.T + (L0_full @ L0_full.T).T)
            S0 = solve_continuous_lyapunov_cayley_smith(
                baseline.J0, Q_exact, max_iters=self.max_doubling_iters, tol=self.tol
            )
            baseline._theta_ref_by_solver[key] = np.maximum(np.diag(S0), 1.0e-12)
        return baseline._theta_ref_by_solver[key]

    def _effective_matrices(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        u_ext: np.ndarray,
    ) -> dict[str, Any]:
        L0_diag, L0_off, s_W, s_L, C_tilde, _ = baseline.get_factors()
        if self.cfg.noise_invariant_sw:
            s_W = float(np.mean(baseline.d0) / (3.0 * np.sqrt(max(baseline.n_rois, 1))))
        delta = z + c
        np.fill_diagonal(delta, 0.0)
        delta_eff, d_delta = _tanh_bound(delta, self.cfg.delta_bound)
        np.fill_diagonal(delta_eff, 0.0)
        np.fill_diagonal(d_delta, 0.0)

        g, dg_dell = _smooth_exp_bound(ell, self.cfg.g_min, self.cfg.g_max)
        L0_full = np.diag(L0_diag) + L0_off

        mode = self.cfg.coupling_mode
        rm_mask = None
        if mode == "additive":
            W_t = baseline.W0 + s_W * (C_tilde * delta_eff)
            L_t = L0_full + s_L * (C_tilde * delta_eff)
            R_proxy = 1.0 + C_tilde * delta_eff
        elif mode == "multiplicative":
            rm_mask = (1.0 + delta_eff) > 0.02
            R_m = np.where(rm_mask, 1.0 + delta_eff, 0.02)
            np.fill_diagonal(R_m, 1.0)
            W_t = baseline.W0 * R_m
            L_t = np.diag(L0_diag) + L0_off * R_m
            R_proxy = R_m
        elif mode == "hybrid":
            wa = float(self.cfg.hybrid_additive_weight)
            wm = 1.0 - wa
            rm_mask = (1.0 + delta_eff) > 0.02
            R_m = np.where(rm_mask, 1.0 + delta_eff, 0.02)
            np.fill_diagonal(R_m, 1.0)
            W_t = wa * (baseline.W0 + s_W * (C_tilde * delta_eff)) + wm * (baseline.W0 * R_m)
            L_t = wa * (L0_full + s_L * (C_tilde * delta_eff)) + wm * (np.diag(L0_diag) + L0_off * R_m)
            R_proxy = 1.0 + (wa * C_tilde + wm) * delta_eff
        else:
            raise ValueError(f"Unknown coupling_mode '{mode}'")

        np.fill_diagonal(W_t, 0.0)
        np.fill_diagonal(R_proxy, 1.0)

        J_t = -np.diag(baseline.d0) + g[:, None] * W_t
        absc = max_real_eigenvalue(J_t)
        shift = 0.0
        if absc >= -self.cfg.hurwitz_margin:
            shift = absc + self.cfg.hurwitz_margin + 1.0e-3
            J_t = J_t - shift * np.eye(baseline.n_rois, dtype=np.float64)

        gu = g * u_ext
        B_t = gu[:, None] * L_t
        Sigma_in = B_t @ B_t.T
        Sigma_in = 0.5 * (Sigma_in + Sigma_in.T)
        return {
            "J_t": J_t,
            "W_t": W_t,
            "L_t": L_t,
            "B_t": B_t,
            "Sigma_in": Sigma_in,
            "delta_eff": delta_eff,
            "d_delta": d_delta,
            "R_proxy": R_proxy,
            "rm_mask": rm_mask,
            "g": g,
            "dg_dell": dg_dell,
            "u_ext": u_ext,
            "hurwitz_absc": absc - shift,
        }

    def _effective_matrices_vjp(
        self,
        baseline: V9Baseline,
        cache: dict[str, Any],
        grad_J: np.ndarray,
        grad_Sigma_in: np.ndarray,
        grad_R_proxy: np.ndarray | None = None,
        grad_g_extra: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        _, L0_off, s_W, s_L, C_tilde, _ = baseline.get_factors()
        if self.cfg.noise_invariant_sw:
            s_W = float(np.mean(baseline.d0) / (3.0 * np.sqrt(max(baseline.n_rois, 1))))
        g = cache["g"]
        u = cache["u_ext"]
        gu = g * u
        W_t = cache["W_t"]
        L_t = cache["L_t"]
        B_t = cache["B_t"]

        gs_sym = 0.5 * (grad_Sigma_in + grad_Sigma_in.T)
        grad_B = 2.0 * (gs_sym @ B_t)
        grad_L = gu[:, None] * grad_B
        np.fill_diagonal(grad_L, 0.0)
        grad_W = g[:, None] * grad_J
        np.fill_diagonal(grad_W, 0.0)

        grad_g = np.sum(grad_J * W_t, axis=1) + u * np.sum(grad_B * L_t, axis=1)
        if grad_g_extra is not None:
            grad_g = grad_g + grad_g_extra
        grad_ell = grad_g * cache["dg_dell"]

        mode = self.cfg.coupling_mode
        rm_m = cache.get("rm_mask")
        rm_deriv = 1.0 if rm_m is None else rm_m.astype(np.float64)
        if mode == "additive":
            grad_de = C_tilde * (s_W * grad_W + s_L * grad_L)
            if grad_R_proxy is not None:
                grad_de = grad_de + C_tilde * grad_R_proxy
        elif mode == "multiplicative":
            grad_de = rm_deriv * (baseline.W0 * grad_W + L0_off * grad_L)
            if grad_R_proxy is not None:
                grad_de = grad_de + rm_deriv * grad_R_proxy
        else:
            wa = float(self.cfg.hybrid_additive_weight)
            wm = 1.0 - wa
            grad_de = (
                wa * C_tilde * (s_W * grad_W + s_L * grad_L)
                + wm * rm_deriv * (baseline.W0 * grad_W + L0_off * grad_L)
            )
            if grad_R_proxy is not None:
                grad_de = grad_de + (wa * C_tilde + wm) * grad_R_proxy

        grad_delta = grad_de * cache["d_delta"]
        np.fill_diagonal(grad_delta, 0.0)
        return grad_delta, grad_ell

    def _active_activity(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        u_ext: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mat = self._effective_matrices(baseline, z, c, ell, u_ext)
        Sigma = solve_continuous_lyapunov_cayley_smith(
            mat["J_t"], mat["Sigma_in"], max_iters=self.max_doubling_iters, tol=self.tol
        )
        theta_ref = self._get_theta_ref(baseline)
        a = np.sqrt(np.maximum(np.diag(Sigma), 1.0e-12) / theta_ref)
        mat["Sigma"] = Sigma
        mat["a"] = a
        mat["theta_ref"] = theta_ref
        return a, mat

    def _rates_and_forcing(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        theta_M: np.ndarray,
        u_ext: np.ndarray,
        params: V9Parameters,
    ) -> dict[str, Any]:
        a, mat = self._active_activity(baseline, z, c, ell, u_ext)
        _, _, _, _, _, A_norm = baseline.get_factors()
        R = mat["R_proxy"]
        g = mat["g"]

        if self.cfg.gate_bcm_by_drive:
            du_max = float(np.max(np.abs(u_ext - 1.0)))
            w_drive = 1.0 if du_max > 1.0e-12 else 0.0
        else:
            w_drive = 1.0

        if self.cfg.bcm_mode in ("log_weber", "log_weber1", "log_weber_cgated", "log_weber_sqrtc"):
            a_safe = np.maximum(a, 1.0e-12)
            th_safe = np.maximum(theta_M, 1.0e-12)
            bcm_slope = 1.0 if self.cfg.bcm_mode == "log_weber1" else 2.0
            arg_phi = bcm_slope * np.log(a_safe / th_safe)
            phi = w_drive * np.tanh(arg_phi)
            dphi_darg = w_drive * (1.0 - np.tanh(arg_phi) ** 2)
            psi = a
            dpsi_da = np.ones_like(a)
            Phi = (1.0 - params.rho) * np.outer(phi, psi) + params.rho * np.outer(psi, phi)
            if self.cfg.bcm_mode == "log_weber_cgated":
                _, _, _, _, C_tilde_gate, _ = baseline.get_factors()
                Phi = C_tilde_gate * Phi
            elif self.cfg.bcm_mode == "log_weber_sqrtc":
                _, _, _, _, C_tilde_gate, _ = baseline.get_factors()
                Phi = np.sqrt(C_tilde_gate) * Phi
        elif self.cfg.bcm_mode == "alff_diff":
            arg_phi = a * a - theta_M * theta_M
            phi = w_drive * np.tanh(arg_phi)
            dphi_darg = w_drive * (1.0 - np.tanh(arg_phi) ** 2)
            psi = a
            dpsi_da = np.ones_like(a)
            Phi = (1.0 - params.rho) * np.outer(phi, psi) + params.rho * np.outer(psi, phi)
        else:
            arg_phi = a * (a - theta_M)
            phi = w_drive * np.tanh(arg_phi)
            dphi_darg = w_drive * (1.0 - np.tanh(arg_phi) ** 2)
            psi = a
            dpsi_da = np.ones_like(a)
            Phi = (1.0 - params.rho) * np.outer(phi, psi) + params.rho * np.outer(psi, phi)
        np.fill_diagonal(Phi, 0.0)

        row_s = np.sum(A_norm * R, axis=1)
        excess = g * row_s - 1.0
        H = excess[:, None] * R
        np.fill_diagonal(H, 0.0)

        s_eps, ds_eps = _smooth_abs_eps(z, self.cfg.capture_eps)
        s_eps_H, ds_eps_H = _smooth_abs_eps(H, self.cfg.capture_eps)
        r_z = 1.0 / self.cfg.tau_z_days
        F_z = (params.eta * Phi) / self.cfg.tau_z_days

        inv_cb = 1.0 / self.cfg.capture_bound_cb
        r_c = (self.cfg.lam_rec + (params.alpha * s_eps + params.beta * s_eps_H) * inv_cb) / self.cfg.tau_c_days
        F_c = (params.alpha * z - params.beta * H) / self.cfg.tau_c_days
        np.fill_diagonal(F_c, 0.0)

        r_g = (1.0 + params.gamma) / self.cfg.tau_g_days
        F_g = (params.gamma * (ell - (a - 1.0))) / self.cfg.tau_g_days

        r_th = 1.0 / self.cfg.tau_theta_days
        if self.cfg.gate_bcm_by_drive:
            th0 = baseline.get_theta_m_init()
            F_th = (th0 + w_drive * (a * a - 1.0)) / self.cfg.tau_theta_days
        else:
            F_th = (a * a) / self.cfg.tau_theta_days

        return {
            "mat": mat,
            "a": a,
            "ell": ell,
            "w_drive": w_drive,
            "phi": phi,
            "dphi_darg": dphi_darg,
            "psi": psi,
            "dpsi_da": dpsi_da,
            "Phi": Phi,
            "row_s": row_s,
            "excess": excess,
            "H": H,
            "s_eps": s_eps,
            "ds_eps": ds_eps,
            "s_eps_H": s_eps_H,
            "ds_eps_H": ds_eps_H,
            "r_z": r_z, "F_z": F_z,
            "r_c": r_c, "F_c": F_c,
            "r_g": r_g, "F_g": F_g,
            "r_th": r_th, "F_th": F_th,
        }

    def _rates_and_forcing_vjp(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        theta_M: np.ndarray,
        params: V9Parameters,
        rf: dict[str, Any],
        bar_Fz: np.ndarray,
        bar_Fc: np.ndarray,
        bar_rc: np.ndarray,
        bar_Fg: np.ndarray,
        bar_rg: np.ndarray,
        bar_Fth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        _, _, _, _, _, A_norm = baseline.get_factors()
        mat = rf["mat"]
        a = rf["a"]
        ell = rf["ell"]
        g = mat["g"]
        R = mat["R_proxy"]
        w_drive = rf["w_drive"]

        bar_p = {"eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "rho": 0.0}
        bar_z_direct = np.zeros_like(z)
        bar_th = np.zeros_like(theta_M)

        bPhi = bar_Fz / self.cfg.tau_z_days
        np.fill_diagonal(bPhi, 0.0)
        bar_p["eta"] += float(np.sum(bPhi * rf["Phi"]))
        bPhi_p = params.eta * bPhi
        if self.cfg.bcm_mode == "log_weber_cgated":
            _, _, _, _, C_tilde_gate, _ = baseline.get_factors()
            bPhi_p = bPhi_p * C_tilde_gate
        elif self.cfg.bcm_mode == "log_weber_sqrtc":
            _, _, _, _, C_tilde_gate, _ = baseline.get_factors()
            bPhi_p = bPhi_p * np.sqrt(C_tilde_gate)
        psi = rf["psi"]
        bar_p["rho"] += float(np.sum(bPhi_p * (np.outer(psi, rf["phi"]) - np.outer(rf["phi"], psi))))
        bar_phi = (1.0 - params.rho) * (bPhi_p @ psi) + params.rho * (bPhi_p.T @ psi)
        bar_psi = (1.0 - params.rho) * (bPhi_p.T @ rf["phi"]) + params.rho * (bPhi_p @ rf["phi"])

        bar_arg = bar_phi * rf["dphi_darg"]
        if self.cfg.bcm_mode in ("log_weber", "log_weber1", "log_weber_cgated", "log_weber_sqrtc"):
            a_safe = np.maximum(a, 1.0e-12)
            th_safe = np.maximum(theta_M, 1.0e-12)
            bcm_slope = 1.0 if self.cfg.bcm_mode == "log_weber1" else 2.0
            bar_a = bar_psi * rf["dpsi_da"] + bcm_slope * bar_arg / a_safe
            bar_th = bar_th - bcm_slope * bar_arg / th_safe
        elif self.cfg.bcm_mode == "alff_diff":
            bar_a = bar_psi * rf["dpsi_da"] + (2.0 * a) * bar_arg
            bar_th = bar_th - (2.0 * theta_M) * bar_arg
        else:
            bar_a = bar_psi + bar_arg * (2.0 * a - theta_M)
            bar_th = bar_th - bar_arg * a

        bFc = bar_Fc / self.cfg.tau_c_days
        np.fill_diagonal(bFc, 0.0)
        brc = bar_rc / self.cfg.tau_c_days
        np.fill_diagonal(brc, 0.0)
        inv_cb = 1.0 / self.cfg.capture_bound_cb

        bar_p["alpha"] += float(np.sum(bFc * z) + np.sum(brc * (rf["s_eps"] * inv_cb)))
        bar_z_direct += bFc * params.alpha + brc * (params.alpha * inv_cb * rf["ds_eps"])
        bar_p["beta"] += float(-np.sum(bFc * rf["H"]) + np.sum(brc * (rf["s_eps_H"] * inv_cb)))

        bar_R_extra = np.zeros_like(R)
        bar_g_extra = np.zeros_like(g)
        if params.beta != 0.0:
            bH = -params.beta * bFc + (params.beta * inv_cb) * rf["ds_eps_H"] * brc
            np.fill_diagonal(bH, 0.0)
            bar_excess = np.sum(bH * R, axis=1)
            bar_R_extra += rf["excess"][:, None] * bH
            bar_g_extra += bar_excess * rf["row_s"]
            bar_R_extra += (bar_excess * g)[:, None] * A_norm
            np.fill_diagonal(bar_R_extra, 0.0)

        bFg = bar_Fg / self.cfg.tau_g_days
        brg = bar_rg / self.cfg.tau_g_days
        bar_p["gamma"] += float(np.sum(bFg * (ell - (a - 1.0))) + np.sum(brg))
        bar_ell_direct = params.gamma * bFg
        bar_a = bar_a - params.gamma * bFg

        bFth = bar_Fth / self.cfg.tau_theta_days
        bar_a = bar_a + (2.0 * w_drive * a) * bFth

        grad_diag_Sigma = bar_a / (2.0 * np.maximum(a, 1.0e-12) * mat["theta_ref"])
        grad_Sigma = np.diag(grad_diag_Sigma)
        grad_J, grad_Sigma_in = continuous_lyapunov_vjp(
            mat["J_t"], mat["Sigma"], grad_Sigma, max_iters=self.max_doubling_iters, tol=self.tol
        )
        bar_delta, bar_ell = self._effective_matrices_vjp(
            baseline, mat, grad_J, grad_Sigma_in, grad_R_proxy=bar_R_extra, grad_g_extra=bar_g_extra
        )
        bar_ell = bar_ell + bar_ell_direct
        bar_z = bar_z_direct + bar_delta
        bar_c = bar_delta.copy()
        np.fill_diagonal(bar_z, 0.0)
        np.fill_diagonal(bar_c, 0.0)
        return bar_z, bar_c, bar_ell, bar_th, bar_p

    def _etd_midpoint_step(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        theta_M: np.ndarray,
        u_ext: np.ndarray,
        dt: float,
        params: V9Parameters,
        record_tape: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
        half_dt = 0.5 * float(dt)
        rf1 = self._rates_and_forcing(baseline, z, c, ell, theta_M, u_ext, params)

        ez1, pz1, _, _ = _etd_factors(rf1["r_z"], half_dt)
        ec1, pc1, _, _ = _etd_factors(rf1["r_c"], half_dt)
        eg1, pg1, _, _ = _etd_factors(rf1["r_g"], half_dt)
        et1, pt1, _, _ = _etd_factors(rf1["r_th"], half_dt)

        z_m = ez1 * z + pz1 * rf1["F_z"]
        c_m = ec1 * c + pc1 * rf1["F_c"]
        ell_m = eg1 * ell + pg1 * rf1["F_g"]
        th_m = np.maximum(et1 * theta_M + pt1 * rf1["F_th"], 1.0e-6)
        np.fill_diagonal(z_m, 0.0)
        np.fill_diagonal(c_m, 0.0)

        rf2 = self._rates_and_forcing(baseline, z_m, c_m, ell_m, th_m, u_ext, params)
        ez2, pz2, _, _ = _etd_factors(rf2["r_z"], float(dt))
        ec2, pc2, _, _ = _etd_factors(rf2["r_c"], float(dt))
        eg2, pg2, _, _ = _etd_factors(rf2["r_g"], float(dt))
        et2, pt2, _, _ = _etd_factors(rf2["r_th"], float(dt))

        z_n = ez2 * z + pz2 * rf2["F_z"]
        c_n = ec2 * c + pc2 * rf2["F_c"]
        ell_n = eg2 * ell + pg2 * rf2["F_g"]
        th_n = np.maximum(et2 * theta_M + pt2 * rf2["F_th"], 1.0e-6)
        np.fill_diagonal(z_n, 0.0)
        np.fill_diagonal(c_n, 0.0)

        tape = None
        if record_tape:
            tape = {
                "dt": float(dt), "u_ext": u_ext,
                "z": z, "c": c, "ell": ell, "th": theta_M,
                "z_m": z_m, "c_m": c_m, "ell_m": ell_m, "th_m": th_m,
                "rf1": rf1, "rf2": rf2,
            }
        return z_n, c_n, ell_n, th_n, tape

    def _etd_midpoint_step_vjp(
        self,
        baseline: V9Baseline,
        params: V9Parameters,
        tape: dict[str, Any],
        bar_zn: np.ndarray,
        bar_cn: np.ndarray,
        bar_elln: np.ndarray,
        bar_thn: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        dt = tape["dt"]
        half_dt = 0.5 * dt
        z, c, ell, th = tape["z"], tape["c"], tape["ell"], tape["th"]
        z_m, th_m = tape["z_m"], tape["th_m"]
        rf1, rf2 = tape["rf1"], tape["rf2"]

        ez2, pz2, _, _ = _etd_factors(rf2["r_z"], dt)
        ec2, pc2, dec2, dpc2 = _etd_factors(rf2["r_c"], dt)
        eg2, pg2, deg2, dpg2 = _etd_factors(rf2["r_g"], dt)
        et2, pt2, _, _ = _etd_factors(rf2["r_th"], dt)

        bar_z = ez2 * bar_zn
        bar_c = ec2 * bar_cn
        bar_ell = eg2 * bar_elln
        bar_th = et2 * bar_thn

        bar_Fz2 = pz2 * bar_zn
        bar_Fc2 = pc2 * bar_cn
        bar_rc2 = bar_cn * (dec2 * c + dpc2 * rf2["F_c"])
        bar_Fg2 = pg2 * bar_elln
        bar_rg2 = bar_elln * (deg2 * ell + dpg2 * rf2["F_g"])
        bar_Fth2 = pt2 * bar_thn

        bzm, bcm, bellm, bthm, bp2 = self._rates_and_forcing_vjp(
            baseline, z_m, th_m, params, rf2, bar_Fz2, bar_Fc2, bar_rc2, bar_Fg2, bar_rg2, bar_Fth2
        )

        ez1, pz1, _, _ = _etd_factors(rf1["r_z"], half_dt)
        ec1, pc1, dec1, dpc1 = _etd_factors(rf1["r_c"], half_dt)
        eg1, pg1, deg1, dpg1 = _etd_factors(rf1["r_g"], half_dt)
        et1, pt1, _, _ = _etd_factors(rf1["r_th"], half_dt)

        bar_z = bar_z + ez1 * bzm
        bar_c = bar_c + ec1 * bcm
        bar_ell = bar_ell + eg1 * bellm
        bar_th = bar_th + et1 * bthm

        bar_Fz1 = pz1 * bzm
        bar_Fc1 = pc1 * bcm
        bar_rc1 = bcm * (dec1 * c + dpc1 * rf1["F_c"])
        bar_Fg1 = pg1 * bellm
        bar_rg1 = bellm * (deg1 * ell + dpg1 * rf1["F_g"])
        bar_Fth1 = pt1 * bthm

        bz1, bc1, bell1, bth1, bp1 = self._rates_and_forcing_vjp(
            baseline, z, th, params, rf1, bar_Fz1, bar_Fc1, bar_rc1, bar_Fg1, bar_rg1, bar_Fth1
        )
        bar_p = {k: bp1[k] + bp2[k] for k in bp1}
        return bar_z + bz1, bar_c + bc1, bar_ell + bell1, bar_th + bth1, bar_p

    def _continuous_substeps(self, duration_days: float) -> list[float]:
        rem = float(duration_days)
        if rem <= 1.0e-12:
            return []
        steps: list[float] = []
        h = min(self.cfg.continuous_first_step_days, rem)
        while rem > 1.0e-12:
            dt = min(h, rem, self.cfg.continuous_max_substep_days)
            steps.append(dt)
            rem -= dt
            h = min(h * self.cfg.continuous_growth_ratio, self.cfg.continuous_max_substep_days)
        return steps

    def _run_one_cycle(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        th: np.ndarray,
        u_act: np.ndarray,
        pulse_days: float,
        cycle_days: float,
        params: V9Parameters,
        ones: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        n_steps = 0
        h_act = pulse_days / self.cfg.active_substeps
        for _ in range(self.cfg.active_substeps):
            z, c, ell, th, _ = self._etd_midpoint_step(baseline, z, c, ell, th, u_act, h_act, params)
            n_steps += 1
        rest_days = max(cycle_days - pulse_days, 0.0)
        if rest_days > 1.0e-12:
            for frac in self.cfg.rest_geom_ratios:
                z, c, ell, th, _ = self._etd_midpoint_step(baseline, z, c, ell, th, ones, rest_days * frac, params)
                n_steps += 1
        return z, c, ell, th, n_steps

    def _integrate_segment(
        self,
        baseline: V9Baseline,
        z: np.ndarray,
        c: np.ndarray,
        ell: np.ndarray,
        th: np.ndarray,
        seg: V9SegmentSpec,
        params: V9Parameters,
        use_macro_projection: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        ones = np.ones(baseline.n_rois, dtype=np.float64)
        n_steps = 0
        if seg.duration_days <= 1.0e-12:
            return z, c, ell, th, 0

        if seg.mode == "continuous" or seg.pulse_days <= 1.0e-12 or seg.pulse_days >= seg.cycle_days - 1.0e-12:
            for dt in self._continuous_substeps(seg.duration_days):
                z, c, ell, th, _ = self._etd_midpoint_step(baseline, z, c, ell, th, seg.u_ext_active, dt, params)
                n_steps += 1
            return z, c, ell, th, n_steps

        n_cycles = max(int(round(seg.duration_days / seg.cycle_days)), 1)
        if (not use_macro_projection) or n_cycles <= self.cfg.max_exact_cycles:
            for _ in range(n_cycles):
                z, c, ell, th, ns = self._run_one_cycle(
                    baseline, z, c, ell, th, seg.u_ext_active, seg.pulse_days, seg.cycle_days, params, ones
                )
                n_steps += ns
            return z, c, ell, th, n_steps

        z, c, ell, th, ns = self._run_one_cycle(
            baseline, z, c, ell, th, seg.u_ext_active, seg.pulse_days, seg.cycle_days, params, ones
        )
        n_steps += ns
        rem_interior = n_cycles - 2
        r_c_day = float(np.exp(-self.cfg.lam_rec * seg.cycle_days / self.cfg.tau_c_days))
        r_th_day = float(np.exp(-seg.cycle_days / self.cfg.tau_theta_days))
        max_m = max(int(round(self.cfg.max_days_per_macro / seg.cycle_days)), 2)

        while rem_interior > 0:
            m = min(rem_interior, max_m)
            if m == 1:
                z, c, ell, th, ns = self._run_one_cycle(
                    baseline, z, c, ell, th, seg.u_ext_active, seg.pulse_days, seg.cycle_days, params, ones
                )
                n_steps += ns
                rem_interior -= 1
                continue

            z1, c1, ell1, th1, ns = self._run_one_cycle(
                baseline, z, c, ell, th, seg.u_ext_active, seg.pulse_days, seg.cycle_days, params, ones
            )
            n_steps += ns
            dc_eff = c1 - r_c_day * c
            dth_eff = th1 - r_th_day * th
            m_half = 0.5 * (m - 1)
            rc_half = r_c_day ** m_half
            rt_half = r_th_day ** m_half
            c_mid = np.clip(rc_half * c1 + ((1.0 - rc_half) / max(1.0 - r_c_day, 1.0e-12)) * dc_eff, -0.999 * self.cfg.capture_bound_cb, 0.999 * self.cfg.capture_bound_cb)
            th_mid = np.maximum(rt_half * th1 + ((1.0 - rt_half) / max(1.0 - r_th_day, 1.0e-12)) * dth_eff, 1.0e-6)

            z2, c2, ell2, th2, ns2 = self._run_one_cycle(
                baseline, z1, c_mid, ell1, th_mid, seg.u_ext_active, seg.pulse_days, seg.cycle_days, params, ones
            )
            n_steps += ns2
            dc_mid = c2 - r_c_day * c_mid
            dth_mid = th2 - r_th_day * th_mid

            rem_p = m - 1
            rc_p = r_c_day ** rem_p
            rt_p = r_th_day ** rem_p
            c = np.clip(rc_p * c1 + ((1.0 - rc_p) / max(1.0 - r_c_day, 1.0e-12)) * dc_mid, -0.999 * self.cfg.capture_bound_cb, 0.999 * self.cfg.capture_bound_cb)
            th = np.maximum(rt_p * th1 + ((1.0 - rt_p) / max(1.0 - r_th_day, 1.0e-12)) * dth_mid, 1.0e-6)
            z = z2
            ell = ell2
            np.fill_diagonal(c, 0.0)
            np.fill_diagonal(z, 0.0)
            rem_interior -= m

        z, c, ell, th, ns = self._run_one_cycle(
            baseline, z, c, ell, th, seg.u_ext_active, seg.pulse_days, seg.cycle_days, params, ones
        )
        n_steps += ns
        return z, c, ell, th, n_steps

    def rollout(
        self,
        baseline: V9Baseline,
        segments: list[V9SegmentSpec],
        params: V9Parameters,
        obs_u_ext: list[np.ndarray] | None = None,
        sample_tr_sec: float | None = None,
        compute_lag_readouts: bool = True,
        lag_readout_indices: set[int] | None = None,
        use_macro_projection: bool = True,
    ) -> V9Trajectory:
        n = baseline.n_rois
        n_t = len(segments) + 1
        tr = float(baseline.tr_sec if sample_tr_sec is None else sample_tr_sec)
        ones = np.ones(n, dtype=np.float64)
        obs_u = [ones] * n_t if obs_u_ext is None else obs_u_ext

        z = np.zeros((n, n), dtype=np.float64)
        c = np.zeros((n, n), dtype=np.float64)
        ell = np.zeros(n, dtype=np.float64)
        th = baseline.get_theta_m_init().copy()

        FC0 = np.empty((n_t, n, n), dtype=np.float64)
        ALFF = np.empty((n_t, n), dtype=np.float64)
        FC_asym = np.zeros((n_t, n, n), dtype=np.float64)

        max_c = 0.0
        worst_absc = -1.0e9
        worst_min_eig = 1.0e9
        total_steps = 0

        def _readout(t_idx: int) -> None:
            nonlocal worst_absc, worst_min_eig
            mat = self._effective_matrices(baseline, z, c, ell, obs_u[t_idx])
            worst_absc = max(worst_absc, mat["hurwitz_absc"])
            need_lag = compute_lag_readouts and (lag_readout_indices is None or t_idx in lag_readout_indices)
            if need_lag:
                obs = mou_sample_at_dt(mat["J_t"], mat["Sigma_in"], tr, max_iters=self.max_doubling_iters, tol=self.tol)
                FC0[t_idx] = obs["FC0"]
                ALFF[t_idx] = obs["ALFF"]
                FC_asym[t_idx] = obs["FC_lag_asym"]
                S = obs["Sigma0"]
            else:
                S = solve_continuous_lyapunov_cayley_smith(
                    mat["J_t"], mat["Sigma_in"], max_iters=self.max_doubling_iters, tol=self.tol
                )
                alff = np.maximum(np.diag(S), 1.0e-12)
                sd = np.sqrt(alff)
                fc = np.clip(S / np.outer(sd, sd), -1.0, 1.0)
                np.fill_diagonal(fc, 1.0)
                FC0[t_idx] = 0.5 * (fc + fc.T)
                ALFF[t_idx] = alff
            if t_idx == n_t - 1:
                ev = np.linalg.eigvalsh(0.5 * (S + S.T))
                worst_min_eig = min(worst_min_eig, float(ev[0]))

        _readout(0)
        for t_i, seg in enumerate(segments):
            if not params.is_null():
                z, c, ell, th, ns = self._integrate_segment(
                    baseline, z, c, ell, th, seg, params, use_macro_projection=use_macro_projection
                )
                total_steps += ns
                max_c = max(max_c, float(np.max(np.abs(c))))
            _readout(t_i + 1)

        return V9Trajectory(
            FC0=FC0, ALFF=ALFF, FC_lag_asym=FC_asym,
            z_end=z, c_end=c, ell_end=ell, theta_M_end=th,
            max_abs_c=max_c, worst_max_real_eig=worst_absc,
            worst_min_sigma_eig=worst_min_eig, n_microsteps=total_steps,
        )

    def rollout_and_vjp_scalar_loss(
        self,
        baseline: V9Baseline,
        segments: list[V9SegmentSpec],
        params: V9Parameters,
        W_fc_loss: np.ndarray,
        w_alff_loss: np.ndarray,
        obs_u_end: np.ndarray | None = None,
    ) -> tuple[float, dict[str, float]]:
        n = baseline.n_rois
        ones = np.ones(n, dtype=np.float64)
        z = np.zeros((n, n), dtype=np.float64)
        c = np.zeros((n, n), dtype=np.float64)
        ell = np.zeros(n, dtype=np.float64)
        th = baseline.get_theta_m_init().copy()
        tapes: list[dict[str, Any]] = []

        for seg in segments:
            if seg.mode == "continuous" or seg.pulse_days <= 1.0e-12 or seg.pulse_days >= seg.cycle_days - 1.0e-12:
                for dt in self._continuous_substeps(seg.duration_days):
                    z, c, ell, th, tp = self._etd_midpoint_step(
                        baseline, z, c, ell, th, seg.u_ext_active, dt, params, record_tape=True
                    )
                    tapes.append(tp)
            else:
                n_cycles = max(int(round(seg.duration_days / seg.cycle_days)), 1)
                h_act = seg.pulse_days / self.cfg.active_substeps
                rest_days = max(seg.cycle_days - seg.pulse_days, 0.0)
                for _ in range(n_cycles):
                    for _ in range(self.cfg.active_substeps):
                        z, c, ell, th, tp = self._etd_midpoint_step(
                            baseline, z, c, ell, th, seg.u_ext_active, h_act, params, record_tape=True
                        )
                        tapes.append(tp)
                    if rest_days > 1.0e-12:
                        for frac in self.cfg.rest_geom_ratios:
                            z, c, ell, th, tp = self._etd_midpoint_step(
                                baseline, z, c, ell, th, ones, rest_days * frac, params, record_tape=True
                            )
                            tapes.append(tp)

        u_end = ones if obs_u_end is None else obs_u_end
        mat_end = self._effective_matrices(baseline, z, c, ell, u_end)
        S_end = solve_continuous_lyapunov_cayley_smith(
            mat_end["J_t"], mat_end["Sigma_in"], max_iters=self.max_doubling_iters, tol=self.tol
        )
        alff_end = np.maximum(np.diag(S_end), 1.0e-12)
        loss = float(np.sum(W_fc_loss * S_end) + np.sum(w_alff_loss * np.log(alff_end)))

        grad_S = 0.5 * (W_fc_loss + W_fc_loss.T) + np.diag(w_alff_loss / alff_end)
        grad_J, grad_Q = continuous_lyapunov_vjp(
            mat_end["J_t"], S_end, grad_S, max_iters=self.max_doubling_iters, tol=self.tol
        )
        bar_delta, bar_ell = self._effective_matrices_vjp(baseline, mat_end, grad_J, grad_Q)
        bar_z = bar_delta.copy()
        bar_c = bar_delta.copy()
        bar_th = np.zeros(n, dtype=np.float64)

        grads = {"eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "rho": 0.0}
        for tp in reversed(tapes):
            bar_z, bar_c, bar_ell, bar_th, gp = self._etd_midpoint_step_vjp(
                baseline, params, tp, bar_z, bar_c, bar_ell, bar_th
            )
            for k in grads:
                grads[k] += gp[k]
        return loss, grads

    def rollout_linear_two_rate(
        self,
        baseline: V9Baseline,
        segments: list[V9SegmentSpec],
        params: V9Parameters,
        obs_u_ext: list[np.ndarray] | None = None,
        sample_tr_sec: float | None = None,
        compute_lag_readouts: bool = True,
        lag_readout_indices: set[int] | None = None,
    ) -> V9Trajectory:
        n = baseline.n_rois
        n_t = len(segments) + 1
        tr = float(baseline.tr_sec if sample_tr_sec is None else sample_tr_sec)
        ones = np.ones(n, dtype=np.float64)
        obs_u = [ones] * n_t if obs_u_ext is None else obs_u_ext
        theta_ref = self._get_theta_ref(baseline)
        L0_diag, L0_off, _, _, _, _ = baseline.get_factors()
        L0_full = np.diag(L0_diag) + L0_off
        J0 = baseline.J0

        rz = 1.0 / self.cfg.tau_z_days
        rc = self.cfg.lam_rec / self.cfg.tau_c_days
        rg = 1.0 / self.cfg.tau_g_days

        z = np.zeros((n, n), dtype=np.float64)
        c = np.zeros((n, n), dtype=np.float64)
        ell = np.zeros(n, dtype=np.float64)

        FC0 = np.empty((n_t, n, n), dtype=np.float64)
        ALFF = np.empty((n_t, n), dtype=np.float64)
        FC_asym = np.zeros((n_t, n, n), dtype=np.float64)
        max_c = 0.0
        worst_absc = -1.0e9
        worst_min_eig = 1.0e9

        def _exact_lin_step(z0: np.ndarray, c0: np.ndarray, l0: np.ndarray, Phi_l: np.ndarray, da_l: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if dt <= 1.0e-12:
                return z0, c0, l0
            ez = float(np.exp(-rz * dt))
            ec = float(np.exp(-rc * dt))
            eg = float(np.exp(-rg * dt))
            z_ss = params.eta * Phi_l
            z1 = ez * z0 + (1.0 - ez) * z_ss
            c_ss = params.alpha * z_ss
            if abs(rz - rc) > 1.0e-9:
                trans = (params.alpha * rc / (rc - rz)) * (ez - ec) * (z0 - z_ss)
            else:
                trans = params.alpha * rc * dt * ec * (z0 - z_ss)
            c1 = ec * c0 + (1.0 - ec) * c_ss + trans
            l1 = eg * l0 + (1.0 - eg) * (-params.gamma * da_l)
            np.fill_diagonal(z1, 0.0)
            np.fill_diagonal(c1, 0.0)
            return z1, c1, l1

        def _openloop_da(u_vec: np.ndarray) -> np.ndarray:
            if float(np.max(np.abs(u_vec - 1.0))) <= 1.0e-14:
                return np.zeros(n, dtype=np.float64)
            B0 = u_vec[:, None] * L0_full
            Q0 = 0.5 * (B0 @ B0.T + (B0 @ B0.T).T)
            S_act = solve_continuous_lyapunov_cayley_smith(J0, Q0, max_iters=self.max_doubling_iters, tol=self.tol)
            return np.sqrt(np.maximum(np.diag(S_act), 1.0e-12) / theta_ref) - 1.0

        def _readout(t_idx: int) -> None:
            nonlocal worst_absc, worst_min_eig
            mat = self._effective_matrices(baseline, z, c, ell, obs_u[t_idx])
            worst_absc = max(worst_absc, mat["hurwitz_absc"])
            need_lag = compute_lag_readouts and (lag_readout_indices is None or t_idx in lag_readout_indices)
            if need_lag:
                obs = mou_sample_at_dt(mat["J_t"], mat["Sigma_in"], tr, max_iters=self.max_doubling_iters, tol=self.tol)
                FC0[t_idx], ALFF[t_idx], FC_asym[t_idx] = obs["FC0"], obs["ALFF"], obs["FC_lag_asym"]
                S = obs["Sigma0"]
            else:
                S = solve_continuous_lyapunov_cayley_smith(
                    mat["J_t"], mat["Sigma_in"], max_iters=self.max_doubling_iters, tol=self.tol
                )
                alff = np.maximum(np.diag(S), 1.0e-12)
                sd = np.sqrt(alff)
                fc = np.clip(S / np.outer(sd, sd), -1.0, 1.0)
                np.fill_diagonal(fc, 1.0)
                FC0[t_idx], ALFF[t_idx] = 0.5 * (fc + fc.T), alff
            if t_idx == n_t - 1:
                worst_min_eig = min(worst_min_eig, float(np.linalg.eigvalsh(0.5 * (S + S.T))[0]))

        _readout(0)
        zeros_m = np.zeros((n, n), dtype=np.float64)
        zeros_v = np.zeros(n, dtype=np.float64)
        for t_i, seg in enumerate(segments):
            if not params.is_null() and seg.duration_days > 1.0e-12:
                da = _openloop_da(seg.u_ext_active)
                Phi_l = 0.5 * (da[:, None] + da[None, :])
                np.fill_diagonal(Phi_l, 0.0)
                if seg.mode == "continuous" or seg.pulse_days <= 1.0e-12 or seg.pulse_days >= seg.cycle_days - 1.0e-12:
                    z, c, ell = _exact_lin_step(z, c, ell, Phi_l, da, seg.duration_days)
                else:
                    n_cyc = max(int(round(seg.duration_days / seg.cycle_days)), 1)
                    rest_d = max(seg.cycle_days - seg.pulse_days, 0.0)
                    for _ in range(n_cyc):
                        z, c, ell = _exact_lin_step(z, c, ell, Phi_l, da, seg.pulse_days)
                        z, c, ell = _exact_lin_step(z, c, ell, zeros_m, zeros_v, rest_d)
                max_c = max(max_c, float(np.max(np.abs(c))))
            _readout(t_i + 1)

        return V9Trajectory(
            FC0=FC0, ALFF=ALFF, FC_lag_asym=FC_asym,
            z_end=z, c_end=c, ell_end=ell, theta_M_end=np.ones(n, dtype=np.float64),
            max_abs_c=max_c, worst_max_real_eig=worst_absc, worst_min_sigma_eig=worst_min_eig, n_microsteps=len(segments),
        )
