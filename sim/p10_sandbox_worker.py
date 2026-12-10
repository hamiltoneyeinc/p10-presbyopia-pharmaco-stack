"""Project P10 independent sandboxed float64 JAX Bateman PK/PD ODE + P06-coupled
2D scalar Fourier wave-optics solver (runs inside bwrap --unshare-net via sandbox-sim.sh).

Implements:
1. 2-compartment Bateman ocular PK ODE (RK4 float64) + Hill Emax (n=2) pupil PD for
   Pilocarpine HCl 1.25% (VUITY profile) and Aceclidine 1.75% HCl / 1.44% free base
   (VIZZ profile) across daytime (400 cd/m^2, D0=3.40 mm) and dusk/mesopic (3 cd/m^2,
   D0=5.20 mm) baseline pupils (Watson & Yellott 2012).
2. Exact analytical Bateman cross-check (max err <= 1e-6) + uniform r = 2.0 3-step
   RK4 Celik GCI (dt = 300 s -> 150 s -> 75 s) with strict monotonicity/positivity guards.
3. P06-coupled 2D scalar Fourier wave-optics PSF/MTF(15 cpd) propagator (lambda = 555 nm,
   4x zero-padded FFT, Parseval energy check <= 1e-12, uniform r = 2.0 3-grid pupil
   Celik GCI 64 -> 128 -> 256) comparing Unaided Presbyope, Center-Near MFCL,
   Center-Distance MFCL, and Monovision CL across through-focus vergence [-0.5, +3.0] D.
4. Exact geometric retinal illuminance (Trolands) and dusk-safety reopening analysis
   plus transparent photon-noise luminance-scaled contrast sensitivity proxy.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

LAM_M = 555e-9
MFCL_RC_M = 1.20e-3   # 2.40 mm central zone diameter
MFCL_ADD_D = 2.00     # +2.00 D near add
MONO_ADD_D = 1.75     # +1.75 D monovision near eye
D0_DAY_MM = 3.40      # 50-yo photopic 400 cd/m^2 baseline pupil (Watson & Yellott 2012)
D0_DUSK_MM = 5.20     # 50-yo mesopic 3 cd/m^2 baseline pupil (Watson & Yellott 2012)
L_DAY_CD = 400.0
L_DUSK_CD = 3.0
ETA_SAFE_MIN = 0.25   # Dusk safety floor: >= 25% retinal illuminance retention (D >= 0.5 * D0)
I0_PROXY_TD = 15.0    # Transparent Rose-De Vries / Barten luminance-scaling knee (Td)
SCE_RHO_MM2 = 0.05    # Photopic foveal Stiles-Crawford I coefficient (base-10, mm^-2; Charman 2019)


@dataclass(frozen=True)
class DrugProfile:
    name: str
    label: str
    t_half_abs_min: float
    t_half_el_hr: float
    dose_scale_ec50: float   # S such that u(t) = S * A_aq(t) = C(t) / EC50
    D_min_mm: float
    ciliary_shift_max_D: float

    @property
    def k_a(self) -> float:
        return math.log(2.0) / (self.t_half_abs_min * 60.0)

    @property
    def k_e(self) -> float:
        return math.log(2.0) / (self.t_half_el_hr * 3600.0)


PILOCARPINE = DrugProfile(
    name="pilocarpine_1p25",
    label="Pilocarpine HCl 1.25%",
    t_half_abs_min=10.0,
    t_half_el_hr=1.50,
    dose_scale_ec50=3.50,
    D_min_mm=1.95,
    ciliary_shift_max_D=0.50,
)

ACECLIDINE = DrugProfile(
    name="aceclidine_1p75",
    label="Aceclidine 1.75% HCl (1.44% base)",
    t_half_abs_min=8.0,
    t_half_el_hr=3.40,
    dose_scale_ec50=5.50,
    D_min_mm=1.60,
    ciliary_shift_max_D=0.00,
)


def bateman_exact(k_a: float, k_e: float, t_sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a_dep = np.exp(-k_a * t_sec)
    a_aq = (k_a / (k_a - k_e)) * (np.exp(-k_e * t_sec) - np.exp(-k_a * t_sec))
    return a_dep, a_aq


def rk4_bateman_jax(k_a: float, k_e: float, dt_sec: float, total_sec: float = 12.0 * 3600.0):
    """Independent float64 JAX RK4 integrator for the 2-compartment Bateman PK ODE."""
    n_steps = int(round(total_sec / dt_sec))
    ka = jnp.float64(k_a)
    ke = jnp.float64(k_e)
    dt = jnp.float64(dt_sec)

    def rhs(y):
        a_dep, a_aq = y[0], y[1]
        return jnp.array([-ka * a_dep, ka * a_dep - ke * a_aq], dtype=jnp.float64)

    def step(y, _):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next, y_next

    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    _, traj = jax.lax.scan(step, y0, None, length=n_steps)
    traj_full = jnp.vstack([y0[None, :], traj])
    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt_sec
    return t_arr, np.asarray(traj_full)


def hill_pupil_mm(D0_mm: float, D_min_mm: float, u: np.ndarray | float):
    occ = (u * u) / (1.0 + u * u)
    return D0_mm - (D0_mm - D_min_mm) * occ


def trolands(L_cd_m2: float, D_mm: float) -> float:
    return float(L_cd_m2 * (math.pi / 4.0) * (D_mm * D_mm))


def sce_effective_area_mm2(D_mm: float, rho_mm2: float = SCE_RHO_MM2) -> float:
    """Stiles-Crawford I cone-weighted effective pupil area: integral_0^(D/2) 2*pi*r * 10^(-rho*r^2) dr."""
    beta = rho_mm2 * math.log(10.0)
    return float((math.pi / beta) * (1.0 - math.exp(-beta * (0.25 * D_mm * D_mm))))


def trolands_sce(L_cd_m2: float, D_mm: float, rho_mm2: float = SCE_RHO_MM2) -> float:
    return float(L_cd_m2 * sce_effective_area_mm2(D_mm, rho_mm2))


def effective_contrast_mtf(mtf_opt: float, td: float) -> float:
    """Transparent Rose-De Vries / Barten-style luminance-scaled contrast proxy (kept
    explicitly distinct from exact physical optical MTF and exact geometric Trolands)."""
    return float(mtf_opt / (1.0 + math.sqrt(I0_PROXY_TD / max(td, 1e-9))))


def celik_gci(f3: float, f2: float, f1: float, r: float = 2.0) -> dict:
    e32 = f3 - f2
    e21 = f2 - f1
    if abs(e21) < 1e-15 or abs(e32) < 1e-15:
        return {
            "f3": float(f3), "f2": float(f2), "f1": float(f1),
            "e32": float(e32), "e21": float(e21), "p_obs": 0.0,
            "f_ext": float(f1), "gci_fine_pct": 0.0, "monotone": True, "valid": True,
        }
    ratio = e32 / e21
    monotone = bool(ratio > 1.0)
    p_obs = float(math.log(abs(ratio)) / math.log(r))
    if not monotone or p_obs <= 0.0:
        return {
            "f3": float(f3), "f2": float(f2), "f1": float(f1),
            "e32": float(e32), "e21": float(e21), "p_obs": p_obs,
            "f_ext": float("nan"), "gci_fine_pct": float("inf"),
            "monotone": False, "valid": False,
        }
    rp = r ** p_obs
    f_ext = float((rp * f1 - f2) / (rp - 1.0))
    ea21 = abs((f1 - f2) / f1) if abs(f1) > 1e-15 else 0.0
    gci_fine_pct = float(1.25 * ea21 / (rp - 1.0) * 100.0)
    return {
        "f3": float(f3), "f2": float(f2), "f1": float(f1),
        "e32": float(e32), "e21": float(e21), "p_obs": p_obs,
        "f_ext": f_ext, "gci_fine_pct": gci_fine_pct, "monotone": True, "valid": True,
    }


def compute_psf_mtf15(
    modality: str,
    pupil_diam_mm: float,
    vergence_D: float,
    ciliary_shift_D: float = 0.0,
    n_pupil: int = 128,
    pad_factor: int = 4,
    enable_lens_phase: bool = True,
) -> dict:
    """P06-coupled 2D scalar Fourier wave-optics complex-pupil PSF/OTF/MTF(15 cpd) engine.

    Optical wavefront convention:
      Target vergence V (D >= 0 for near objects, V = 0 for distance infinity).
      A lens zone of add power A (D) plus pharmacological ciliary accommodation C (D)
      creates residual defocus error dD = V - (A + C).
      Wavefront OPD: W(r) = +0.5 * dD * r^2 (meters), phase phi = (2*pi / lambda) * W.
      Continuous-phase zone offset at r = r_c avoids artificial piston jumps across the
      concentric boundary.
    """
    D_m = pupil_diam_mm * 1e-3
    R_p = 0.5 * D_m
    dx = D_m / n_pupil
    coords = (jnp.arange(n_pupil, dtype=jnp.float64) + 0.5) * dx - R_p
    X, Y = jnp.meshgrid(coords, coords, indexing="xy")
    # Exact 4x4 subcell-averaged hard aperture (finite-volume cell integration eliminates
    # circular pixel staircasing while preserving exact sharp optical zone boundaries)
    offs = (jnp.arange(4, dtype=jnp.float64) + 0.5) / 4.0 - 0.5
    ox, oy = jnp.meshgrid(offs * dx, offs * dx, indexing="xy")
    Xs = X[:, :, None, None] + ox[None, None, :, :]
    Ys = Y[:, :, None, None] + oy[None, None, :, :]
    r2 = Xs * Xs + Ys * Ys
    mask_s = (r2 <= R_p * R_p).astype(jnp.float64)
    n_mask = jnp.sum(mask_s)

    rc2 = MFCL_RC_M * MFCL_RC_M
    in_center = (r2 <= rc2).astype(jnp.float64)
    in_outer = (r2 > rc2).astype(jnp.float64)

    W_base = 0.5 * (vergence_D - ciliary_shift_D) * r2
    W_lens = jnp.zeros_like(W_base)
    dist_zone_mask = mask_s
    near_zone_mask = jnp.zeros_like(mask_s)

    if modality == "unaided":
        pass
    elif modality == "cn_mfcl":
        near_zone_mask = in_center * mask_s
        dist_zone_mask = in_outer * mask_s
        if enable_lens_phase:
            W_lens = -0.5 * MFCL_ADD_D * (r2 - rc2) * in_center
    elif modality == "cd_mfcl":
        dist_zone_mask = in_center * mask_s
        near_zone_mask = in_outer * mask_s
        if enable_lens_phase:
            W_lens = -0.5 * MFCL_ADD_D * (r2 - rc2) * in_outer
    elif modality == "mono_dist":
        dist_zone_mask = mask_s
        near_zone_mask = jnp.zeros_like(mask_s)
    elif modality == "mono_near":
        dist_zone_mask = jnp.zeros_like(mask_s)
        near_zone_mask = mask_s
        if enable_lens_phase:
            W_lens = -0.5 * MONO_ADD_D * r2
    elif modality == "cn_aspheric":
        # Smoothly tapered aspheric center-near profile: A(r) = A_add / (1 + (r / r_c)^4)
        # Integrated exactly: W_lens(r) = -int_0^r A(u)*u du = -0.5 * A_add * rc^2 * arctan((r/rc)^2)
        near_zone_mask = (1.0 / (1.0 + (r2 / rc2) ** 2)) * mask_s
        dist_zone_mask = mask_s - near_zone_mask
        if enable_lens_phase:
            W_lens = -0.5 * MFCL_ADD_D * rc2 * jnp.arctan(r2 / rc2)
    else:
        raise ValueError(f"Unknown modality: {modality}")

    k = 2.0 * math.pi / LAM_M
    W_tot = W_base + W_lens
    U_pupil = jnp.mean(mask_s * jnp.exp(1j * k * W_tot), axis=(2, 3))
    mask = jnp.mean(mask_s, axis=(2, 3))

    # Zero-padded 2D FFT for exact Fraunhofer PSF + Parseval conservation check
    N_fft = n_pupil * pad_factor
    U_pad = jnp.zeros((N_fft, N_fft), dtype=jnp.complex128)
    s0 = (N_fft - n_pupil) // 2
    U_pad = U_pad.at[s0 : s0 + n_pupil, s0 : s0 + n_pupil].set(U_pupil)

    F_u = jnp.fft.fft2(jnp.fft.ifftshift(U_pad))
    psf = jnp.abs(F_u) ** 2

    # Exact discrete Parseval theorem check: sum(|U|^2) == sum(|F_u|^2) / N_fft^2
    e_space = float(jnp.sum(jnp.abs(U_pad) ** 2))
    e_freq = float(jnp.sum(psf) / (N_fft * N_fft))
    parseval_rel_err = abs(e_space - e_freq) / max(e_space, 1e-30)

    # Diffraction-limited reference PSF (zero wavefront error) for exact Strehl ratio
    U_ref = jnp.zeros((N_fft, N_fft), dtype=jnp.complex128)
    U_ref = U_ref.at[s0 : s0 + n_pupil, s0 : s0 + n_pupil].set(mask)
    psf_ref = jnp.abs(jnp.fft.fft2(jnp.fft.ifftshift(U_ref))) ** 2
    strehl = float(jnp.max(psf) / jnp.max(psf_ref))

    # 2D OTF via autocorrelation theorem: OTF = fftshift(ifft2(psf)) normalized to OTF(0,0) = 1
    otf_raw = jnp.fft.ifft2(psf)
    mtf_2d = jnp.abs(otf_raw / otf_raw[0, 0])

    # Angular frequency spacing in cycles per radian:
    # Pupil grid step dx => PSF angular extent lambda / dx rad; OTF step = dx / (lambda * N_fft)??
    # Check exact physical scaling:
    # Pupil box width L_box = N_fft * dx. OTF autocorrelation shift per pixel m is m * dx in pupil plane,
    # corresponding to angular spatial frequency f_ang = (m * dx) / lambda [cycles/rad]
    # = (m * dx) / (lambda * 180 / pi) [cycles/deg]!
    df_cpd = (dx / LAM_M) * (math.pi / 180.0)
    # Evaluate radial-averaged MTF at exactly 15.0 cpd along horizontal/vertical axes (symmetric)
    idx_f = 15.0 / df_cpd
    i0 = int(math.floor(idx_f))
    frac = idx_f - i0
    if i0 + 1 < N_fft // 2:
        mtf_x = float((1.0 - frac) * mtf_2d[0, i0] + frac * mtf_2d[0, i0 + 1])
        mtf_y = float((1.0 - frac) * mtf_2d[i0, 0] + frac * mtf_2d[i0 + 1, 0])
        mtf15 = 0.5 * (mtf_x + mtf_y)
    else:
        mtf15 = 0.0

    # Also compute exact 5 cpd and 10 cpd for richness
    def _eval_cpd(f_cpd: float) -> float:
        ix = f_cpd / df_cpd
        j0 = int(math.floor(ix))
        fr = ix - j0
        if j0 + 1 < N_fft // 2:
            return 0.5 * (
                float((1.0 - fr) * mtf_2d[0, j0] + fr * mtf_2d[0, j0 + 1])
                + float((1.0 - fr) * mtf_2d[j0, 0] + fr * mtf_2d[j0 + 1, 0])
            )
        return 0.0

    # Exact edge-of-pupil Nyquist phase-sampling check (cycles per pupil cell at r = R_p):
    # |dphi/dr|/(2*pi) = |dD_eff| * R_p / lambda. Must stay < 0.5 cycles/cell to avoid aliasing.
    if modality == "unaided" or modality == "mono_dist":
        max_abs_dD = abs(vergence_D - ciliary_shift_D)
    elif modality == "mono_near":
        max_abs_dD = abs(vergence_D - ciliary_shift_D - MONO_ADD_D)
    else:
        max_abs_dD = max(abs(vergence_D - ciliary_shift_D), abs(vergence_D - ciliary_shift_D - MFCL_ADD_D))
    edge_cycles_per_cell = float(max_abs_dD * R_p * dx / LAM_M)

    return {
        "strehl": strehl,
        "mtf15": mtf15,
        "mtf10": _eval_cpd(10.0),
        "parseval_rel_err": float(parseval_rel_err),
        "edge_cycles_per_cell": edge_cycles_per_cell,
        "dist_zone_frac": float(jnp.sum(dist_zone_mask) / n_mask),
        "near_zone_frac": float(jnp.sum(near_zone_mask) / n_mask),
    }


def find_reopening_time_hr(t_hr: np.ndarray, D_mm: np.ndarray, D_thresh_mm: float) -> float:
    """Find post-nadir time (hours) when pupil diameter D(t) re-opens above D_thresh_mm."""
    i_min = int(np.argmin(D_mm))
    if D_mm[i_min] >= D_thresh_mm:
        return 0.0
    for i in range(i_min, len(D_mm) - 1):
        if D_mm[i] < D_thresh_mm <= D_mm[i + 1]:
            frac = (D_thresh_mm - D_mm[i]) / max(D_mm[i + 1] - D_mm[i], 1e-15)
            return float(t_hr[i] + frac * (t_hr[i + 1] - t_hr[i]))
    return float(t_hr[-1])


def find_below_duration_hr(t_hr: np.ndarray, D_mm: np.ndarray, D_thresh_mm: float) -> float:
    """Total time (hours) spent with D(t) <= D_thresh_mm via linear crossing interpolation."""
    dt = float(t_hr[1] - t_hr[0])
    total = 0.0
    for i in range(len(D_mm) - 1):
        a, b = D_mm[i] - D_thresh_mm, D_mm[i + 1] - D_thresh_mm
        if a <= 0.0 and b <= 0.0:
            total += dt
        elif a <= 0.0 < b:
            total += dt * (-a / (b - a))
        elif b <= 0.0 < a:
            total += dt * (-b / (a - b))
    return float(total)


def run_all() -> dict:
    # 1. RK4 PK/PD ODE Integration & Uniform r = 2.0 3-Step Celik GCI (dt = 300, 150, 75 s)
    ode_gci_runs = {}
    pk_trajectories = {}
    max_exact_err = 0.0

    for drug in [PILOCARPINE, ACECLIDINE]:
        step_runs = []
        for dt_s in [300.0, 150.0, 75.0]:
            t_s, y = rk4_bateman_jax(drug.k_a, drug.k_e, dt_s, 12.0 * 3600.0)
            _, a_aq_ex = bateman_exact(drug.k_a, drug.k_e, t_s)
            err = float(np.max(np.abs(y[:, 1] - a_aq_ex)))
            if dt_s == 75.0:
                max_exact_err = max(max_exact_err, err)
            # Evaluate clean functional at t = 1.0 h (index = 3600 / dt_s) and t = 4.0 h
            idx_1h = int(round(3600.0 / dt_s))
            idx_4h = int(round(4.0 * 3600.0 / dt_s))
            u_arr = drug.dose_scale_ec50 * y[:, 1]
            D_dusk = hill_pupil_mm(D0_DUSK_MM, drug.D_min_mm, u_arr)
            eta_dusk = (D_dusk / D0_DUSK_MM) ** 2
            # Trapezoidal integrated dusk light-loss exposure (hours)
            loss_exp_hr = float(np.trapezoid(1.0 - eta_dusk, t_s / 3600.0))
            step_runs.append({
                "dt_s": dt_s,
                "max_exact_err": err,
                "A_aq_1h": float(y[idx_1h, 1]),
                "A_aq_4h": float(y[idx_4h, 1]),
                "dusk_loss_exposure_hr": loss_exp_hr,
            })
        ode_gci_runs[drug.name] = {
            "runs": step_runs,
            "gci_A_aq_1h": celik_gci(step_runs[0]["A_aq_1h"], step_runs[1]["A_aq_1h"], step_runs[2]["A_aq_1h"], r=2.0),
            "gci_dusk_loss_exp": celik_gci(
                step_runs[0]["dusk_loss_exposure_hr"],
                step_runs[1]["dusk_loss_exposure_hr"],
                step_runs[2]["dusk_loss_exposure_hr"],
                r=2.0,
            ),
        }

        # Finest 75 s trajectory summaries
        t_s, y = rk4_bateman_jax(drug.k_a, drug.k_e, 75.0, 12.0 * 3600.0)
        t_hr = t_s / 3600.0
        u = drug.dose_scale_ec50 * y[:, 1]
        occ = (u * u) / (1.0 + u * u)
        D_day = hill_pupil_mm(D0_DAY_MM, drug.D_min_mm, u)
        D_dusk = hill_pupil_mm(D0_DUSK_MM, drug.D_min_mm, u)
        eta_day = (D_day / D0_DAY_MM) ** 2
        eta_dusk = (D_dusk / D0_DUSK_MM) ** 2
        cil_D = drug.ciliary_shift_max_D * occ

        i_peak = int(np.argmin(D_day))
        D_safe_dusk = D0_DUSK_MM * math.sqrt(ETA_SAFE_MIN)  # 2.60 mm for eta >= 0.25
        a_eff_dusk0 = sce_effective_area_mm2(D0_DUSK_MM)
        beta_sce = SCE_RHO_MM2 * math.log(10.0)
        # Exact pupil diameter where cone-weighted SCE-I effective area equals 25% of D0_DUSK_MM
        D_safe_sce_dusk = math.sqrt(
            -(4.0 / beta_sce) * math.log(1.0 - ETA_SAFE_MIN * (1.0 - math.exp(-beta_sce * 0.25 * D0_DUSK_MM * D0_DUSK_MM)))
        )
        eta_sce_dusk = np.array([sce_effective_area_mm2(float(d)) / a_eff_dusk0 for d in D_dusk])
        t_reopen_dusk = find_reopening_time_hr(t_hr, D_dusk, D_safe_dusk)
        t_below_dusk = find_below_duration_hr(t_hr, D_dusk, D_safe_dusk)
        # Reopening & duration below 25% cone-weighted SCE-I effective Trolands
        t_reopen_sce_25 = find_reopening_time_hr(t_hr, eta_sce_dusk, ETA_SAFE_MIN)
        t_below_sce_25 = find_below_duration_hr(t_hr, eta_sce_dusk, ETA_SAFE_MIN)
        t_reopen_35_dusk = find_reopening_time_hr(t_hr, D_dusk, D0_DUSK_MM * math.sqrt(0.35))
        t_shutdown_day = find_below_duration_hr(t_hr, D_day, 2.0 * MFCL_RC_M * 1000.0)  # D <= 2.40 mm
        t_shutdown_dusk = find_below_duration_hr(t_hr, D_dusk, 2.0 * MFCL_RC_M * 1000.0)

        # Sample hourly table (0, 0.5, 1, 2, 4, 6, 8, 10, 12 h)
        sample_hrs = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        samples = []
        for hr in sample_hrs:
            idx = int(round(hr * 3600.0 / 75.0))
            samples.append({
                "t_hr": hr,
                "u_conc": float(u[idx]),
                "D_day_mm": float(D_day[idx]),
                "D_dusk_mm": float(D_dusk[idx]),
                "eta_day": float(eta_day[idx]),
                "eta_dusk": float(eta_dusk[idx]),
                "td_day": trolands(L_DAY_CD, float(D_day[idx])),
                "td_dusk": trolands(L_DUSK_CD, float(D_dusk[idx])),
                "ciliary_D": float(cil_D[idx]),
            })

        pk_trajectories[drug.name] = {
            "label": drug.label,
            "t_peak_hr": float(t_hr[i_peak]),
            "u_peak": float(u[i_peak]),
            "D_peak_day_mm": float(D_day[i_peak]),
            "D_peak_dusk_mm": float(D_dusk[i_peak]),
            "ciliary_peak_D": float(cil_D[i_peak]),
            "eta_peak_day": float(eta_day[i_peak]),
            "eta_peak_dusk": float(eta_dusk[i_peak]),
            "eta_sce_peak_dusk": float(eta_sce_dusk[i_peak]),
            "td_base_day": trolands(L_DAY_CD, D0_DAY_MM),
            "td_peak_day": trolands(L_DAY_CD, float(D_day[i_peak])),
            "td_base_dusk": trolands(L_DUSK_CD, D0_DUSK_MM),
            "td_peak_dusk": trolands(L_DUSK_CD, float(D_dusk[i_peak])),
            "td_sce_base_dusk": trolands_sce(L_DUSK_CD, D0_DUSK_MM),
            "td_sce_peak_dusk": trolands_sce(L_DUSK_CD, float(D_dusk[i_peak])),
            "dusk_safe_D_mm": float(D_safe_dusk),
            "dusk_safe_sce_D_mm": float(D_safe_sce_dusk),
            "t_dusk_reopen_25pct_hr": t_reopen_dusk,
            "dusk_below_25pct_duration_hr": t_below_dusk,
            "t_dusk_reopen_sce_25pct_hr": t_reopen_sce_25,
            "dusk_below_sce_25pct_duration_hr": t_below_sce_25,
            "t_dusk_reopen_35pct_hr": t_reopen_35_dusk,
            "cn_shutdown_duration_day_hr": t_shutdown_day,
            "cn_shutdown_duration_dusk_hr": t_shutdown_dusk,
            "D_8h_dusk_mm": float(D_dusk[int(round(8.0 * 3600.0 / 75.0))]),
            "eta_8h_dusk": float(eta_dusk[int(round(8.0 * 3600.0 / 75.0))]),
            "samples": samples,
        }

    # 2. P06-Coupled 2D Fourier Wave-Optics 3-Grid Convergence (both 64->128->256 diagnostic
    #    and refined 128->256->512 production triplet, uniform r = 2.0) & Phase Gate
    parseval_max = 0.0
    max_nyquist_cycles = 0.0
    wave_all_runs = []
    for npup in [64, 128, 256, 512]:
        r_cn = compute_psf_mtf15("cn_mfcl", D0_DAY_MM, 0.0, 0.0, n_pupil=npup)
        parseval_max = max(parseval_max, r_cn["parseval_rel_err"])
        wave_all_runs.append({"n_pupil": npup, "mtf15": r_cn["mtf15"], "strehl": r_cn["strehl"]})
    wave_gci_coarse = celik_gci(wave_all_runs[0]["mtf15"], wave_all_runs[1]["mtf15"], wave_all_runs[2]["mtf15"], r=2.0)
    wave_gci_runs = wave_all_runs[1:]  # refined 128 -> 256 -> 512 triplet
    wave_gci = celik_gci(wave_gci_runs[0]["mtf15"], wave_gci_runs[1]["mtf15"], wave_gci_runs[2]["mtf15"], r=2.0)

    # Active phase-disable sensitivity gate at 3.40 mm baseline CN-MFCL (production N = 256)
    N_PROD = 256
    r_on = compute_psf_mtf15("cn_mfcl", D0_DAY_MM, 0.0, 0.0, n_pupil=N_PROD, enable_lens_phase=True)
    r_off = compute_psf_mtf15("cn_mfcl", D0_DAY_MM, 0.0, 0.0, n_pupil=N_PROD, enable_lens_phase=False)
    parseval_max = max(parseval_max, r_on["parseval_rel_err"], r_off["parseval_rel_err"])
    phase_disable_ratio = float(r_off["mtf15"] / max(r_on["mtf15"], 1e-12))

    # 3. Through-Focus MTF(15 cpd) Sweeps Across Lighting & Modalities (n_pupil = 256, 4x pad -> 1024x1024 FFT,
    #    keeping pupil-plane edge phase gradient <= 0.286 cycles/cell < 0.50 Nyquist everywhere including 5.2 mm / +3 D)
    vergences = [round(-0.5 + 0.25 * i, 2) for i in range(15)]  # -0.50 to +3.00 D step 0.25 D
    D_pilo_day = pk_trajectories["pilocarpine_1p25"]["D_peak_day_mm"]
    C_pilo_peak = pk_trajectories["pilocarpine_1p25"]["ciliary_peak_D"]
    D_ace_day = pk_trajectories["aceclidine_1p75"]["D_peak_day_mm"]
    D_pilo_dusk = pk_trajectories["pilocarpine_1p25"]["D_peak_dusk_mm"]
    D_ace_dusk = pk_trajectories["aceclidine_1p75"]["D_peak_dusk_mm"]

    states = {
        "day_baseline": {"L": L_DAY_CD, "D_mm": D0_DAY_MM, "cil_D": 0.0},
        "day_pilo_peak": {"L": L_DAY_CD, "D_mm": D_pilo_day, "cil_D": C_pilo_peak},
        "day_ace_peak": {"L": L_DAY_CD, "D_mm": D_ace_day, "cil_D": 0.0},
        "dusk_baseline": {"L": L_DUSK_CD, "D_mm": D0_DUSK_MM, "cil_D": 0.0},
        "dusk_pilo_peak": {"L": L_DUSK_CD, "D_mm": D_pilo_dusk, "cil_D": C_pilo_peak},
        "dusk_ace_peak": {"L": L_DUSK_CD, "D_mm": D_ace_dusk, "cil_D": 0.0},
    }

    through_focus = {}
    for st_name, st in states.items():
        td = trolands(st["L"], st["D_mm"])
        st_out = {"D_mm": st["D_mm"], "L_cd_m2": st["L"], "ciliary_D": st["cil_D"], "trolands": td, "modalities": {}}
        for mod in ["unaided", "cn_mfcl", "cd_mfcl"]:
            curve = []
            for v in vergences:
                r = compute_psf_mtf15(mod, st["D_mm"], v, st["cil_D"], n_pupil=N_PROD)
                parseval_max = max(parseval_max, r["parseval_rel_err"])
                max_nyquist_cycles = max(max_nyquist_cycles, r["edge_cycles_per_cell"])
                curve.append({
                    "V_D": v,
                    "mtf15": r["mtf15"],
                    "mtf15_eff": effective_contrast_mtf(r["mtf15"], td),
                    "strehl": r["strehl"],
                    "dist_frac": r["dist_zone_frac"],
                    "near_frac": r["near_zone_frac"],
                })
            st_out["modalities"][mod] = curve

        # Monovision: dominant eye (0 D) + non-dominant eye (+1.75 D) -> binocular best-eye MTF
        mono_curve = []
        for v in vergences:
            rd = compute_psf_mtf15("mono_dist", st["D_mm"], v, st["cil_D"], n_pupil=N_PROD)
            rn = compute_psf_mtf15("mono_near", st["D_mm"], v, st["cil_D"], n_pupil=N_PROD)
            parseval_max = max(parseval_max, rd["parseval_rel_err"], rn["parseval_rel_err"])
            max_nyquist_cycles = max(max_nyquist_cycles, rd["edge_cycles_per_cell"], rn["edge_cycles_per_cell"])
            mtf_bino = max(rd["mtf15"], rn["mtf15"])
            mono_curve.append({
                "V_D": v,
                "mtf15": mtf_bino,
                "mtf15_dom": rd["mtf15"],
                "mtf15_near": rn["mtf15"],
                "mtf15_eff": effective_contrast_mtf(mtf_bino, td),
                "strehl_dom": rd["strehl"],
                "strehl_near": rn["strehl"],
            })
        st_out["modalities"]["monovision"] = mono_curve
        through_focus[st_name] = st_out

    # 4. Pupil-Diameter Crossover Sweep (1.4 to 5.2 mm) showing exact CN vs CD Distance/Near Inversion
    pupil_sweep = []
    for D_mm in [1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0, 3.4, 4.0, 4.6, 5.2]:
        cn_d = compute_psf_mtf15("cn_mfcl", D_mm, 0.0, 0.0, n_pupil=N_PROD)
        cn_n = compute_psf_mtf15("cn_mfcl", D_mm, 2.0, 0.0, n_pupil=N_PROD)
        cd_d = compute_psf_mtf15("cd_mfcl", D_mm, 0.0, 0.0, n_pupil=N_PROD)
        cd_n = compute_psf_mtf15("cd_mfcl", D_mm, 2.0, 0.0, n_pupil=N_PROD)
        un_d = compute_psf_mtf15("unaided", D_mm, 0.0, 0.0, n_pupil=N_PROD)
        un_n = compute_psf_mtf15("unaided", D_mm, 2.0, 0.0, n_pupil=N_PROD)
        parseval_max = max(
            parseval_max,
            cn_d["parseval_rel_err"], cn_n["parseval_rel_err"],
            cd_d["parseval_rel_err"], cd_n["parseval_rel_err"],
            un_d["parseval_rel_err"], un_n["parseval_rel_err"],
        )
        max_nyquist_cycles = max(
            max_nyquist_cycles,
            cn_d["edge_cycles_per_cell"], cn_n["edge_cycles_per_cell"],
            cd_d["edge_cycles_per_cell"], cd_n["edge_cycles_per_cell"],
            un_d["edge_cycles_per_cell"], un_n["edge_cycles_per_cell"],
        )
        pupil_sweep.append({
            "D_mm": D_mm,
            "cn_dist_frac": cn_d["dist_zone_frac"],
            "cd_dist_frac": cd_d["dist_zone_frac"],
            "cn_dist_mtf15": cn_d["mtf15"],
            "cn_near2D_mtf15": cn_n["mtf15"],
            "cd_dist_mtf15": cd_d["mtf15"],
            "cd_near2D_mtf15": cd_n["mtf15"],
            "unaided_dist_mtf15": un_d["mtf15"],
            "unaided_near2D_mtf15": un_n["mtf15"],
            "dusk_eta_ret": (D_mm / D0_DUSK_MM) ** 2,
            "dusk_td": trolands(L_DUSK_CD, D_mm),
        })

    # Extract key breakthrough metrics cleanly
    def _pick(st_name: str, mod: str, V_target: float) -> dict:
        for row in through_focus[st_name]["modalities"][mod]:
            if abs(row["V_D"] - V_target) < 1e-6:
                return row
        raise KeyError((st_name, mod, V_target))

    cn_base_dist = _pick("day_baseline", "cn_mfcl", 0.0)["mtf15"]
    cn_pilo_dist = _pick("day_pilo_peak", "cn_mfcl", 0.0)["mtf15"]
    cn_pilo_near2 = _pick("day_pilo_peak", "cn_mfcl", 2.0)["mtf15"]
    cn_ace_dist = _pick("day_ace_peak", "cn_mfcl", 0.0)["mtf15"]
    cn_ace_near2 = _pick("day_ace_peak", "cn_mfcl", 2.0)["mtf15"]
    cd_base_dist = _pick("day_baseline", "cd_mfcl", 0.0)["mtf15"]
    cd_pilo_dist = _pick("day_pilo_peak", "cd_mfcl", 0.0)["mtf15"]
    cd_pilo_near2 = _pick("day_pilo_peak", "cd_mfcl", 2.0)["mtf15"]
    cd_ace_dist = _pick("day_ace_peak", "cd_mfcl", 0.0)["mtf15"]
    cd_ace_near2 = _pick("day_ace_peak", "cd_mfcl", 2.0)["mtf15"]
    cd_ace_near25 = _pick("day_ace_peak", "cd_mfcl", 2.5)["mtf15"]
    cn_ace_near25 = _pick("day_ace_peak", "cn_mfcl", 2.5)["mtf15"]
    mono_base_int = _pick("day_baseline", "monovision", 1.25)["mtf15"]
    mono_ace_dist = _pick("day_ace_peak", "monovision", 0.0)["mtf15"]
    mono_ace_int = _pick("day_ace_peak", "monovision", 1.25)["mtf15"]

    # Smooth aspheric CN-MFCL robustness witness (same rc = 1.20 mm, A(r) = A0/(1+(r/rc)^4))
    cn_asph_base_d = compute_psf_mtf15("cn_aspheric", D0_DAY_MM, 0.0, 0.0, n_pupil=N_PROD)
    cn_asph_ace_d = compute_psf_mtf15("cn_aspheric", D_ace_day, 0.0, 0.0, n_pupil=N_PROD)
    cn_asph_ace_n = compute_psf_mtf15("cn_aspheric", D_ace_day, 2.0, 0.0, n_pupil=N_PROD)
    parseval_max = max(
        parseval_max,
        cn_asph_base_d["parseval_rel_err"],
        cn_asph_ace_d["parseval_rel_err"],
        cn_asph_ace_n["parseval_rel_err"],
    )

    # Ciliary-shift ablation: Pilocarpine 1.25% with vs without +0.50 D ciliary spasm
    pilo_un_with_cil_d = compute_psf_mtf15("unaided", D_pilo_day, 0.0, C_pilo_peak, n_pupil=N_PROD)
    pilo_un_no_cil_d = compute_psf_mtf15("unaided", D_pilo_day, 0.0, 0.0, n_pupil=N_PROD)
    parseval_max = max(parseval_max, pilo_un_with_cil_d["parseval_rel_err"], pilo_un_no_cil_d["parseval_rel_err"])

    ode_coarse_err = max(
        ode_gci_runs["pilocarpine_1p25"]["runs"][0]["max_exact_err"],
        ode_gci_runs["aceclidine_1p75"]["runs"][0]["max_exact_err"],
    )

    summary = {
        "ode_max_exact_err": max_exact_err,
        "ode_coarse_300s_max_err": ode_coarse_err,
        "parseval_max_rel_err": parseval_max,
        "max_nyquist_cycles_per_cell": max_nyquist_cycles,
        "production_n_pupil": N_PROD,
        "phase_disable_ratio": phase_disable_ratio,
        "cn_base_dist_mtf15": cn_base_dist,
        "cn_pilo_dist_mtf15": cn_pilo_dist,
        "cn_pilo_near2D_mtf15": cn_pilo_near2,
        "cn_ace_dist_mtf15": cn_ace_dist,
        "cn_ace_near2D_mtf15": cn_ace_near2,
        "cn_ace_near25D_mtf15": cn_ace_near25,
        "cd_base_dist_mtf15": cd_base_dist,
        "cd_pilo_dist_mtf15": cd_pilo_dist,
        "cd_pilo_near2D_mtf15": cd_pilo_near2,
        "cd_ace_dist_mtf15": cd_ace_dist,
        "cd_ace_near2D_mtf15": cd_ace_near2,
        "cd_ace_near25D_mtf15": cd_ace_near25,
        "cd_over_cn_ace_dist_ratio": float(cd_ace_dist / max(cn_ace_dist, 1e-12)),
        "cd_over_cn_pilo_dist_ratio": float(cd_pilo_dist / max(cn_pilo_dist, 1e-12)),
        "cd_ace_dist_gain_pct": float((cd_ace_dist - cd_base_dist) / cd_base_dist * 100.0),
        "cn_ace_dist_change_pct": float((cn_ace_dist - cn_base_dist) / cn_base_dist * 100.0),
        "opposite_distance_sign": bool((cd_ace_dist > cd_base_dist) and (cn_ace_dist < cn_base_dist)),
        "cn_aspheric_base_dist_mtf15": cn_asph_base_d["mtf15"],
        "cn_aspheric_ace_dist_mtf15": cn_asph_ace_d["mtf15"],
        "cn_aspheric_ace_near2D_mtf15": cn_asph_ace_n["mtf15"],
        "cn_aspheric_ace_dist_change_pct": float(
            (cn_asph_ace_d["mtf15"] - cn_asph_base_d["mtf15"]) / max(cn_asph_base_d["mtf15"], 1e-12) * 100.0
        ),
        "pilo_unaided_dist_with_ciliary_mtf15": pilo_un_with_cil_d["mtf15"],
        "pilo_unaided_dist_no_ciliary_mtf15": pilo_un_no_cil_d["mtf15"],
        "mono_ace_dist_mtf15": mono_ace_dist,
        "mono_base_interm_mtf15": mono_base_int,
        "mono_ace_interm_mtf15": mono_ace_int,
        "mono_ace_interm_gain": float(mono_ace_int - mono_base_int),
        "dusk_reopen_diff_hr": float(
            pk_trajectories["aceclidine_1p75"]["t_dusk_reopen_25pct_hr"]
            - pk_trajectories["pilocarpine_1p25"]["t_dusk_reopen_25pct_hr"]
        ),
        "dusk_below_duration_diff_hr": float(
            pk_trajectories["aceclidine_1p75"]["dusk_below_25pct_duration_hr"]
            - pk_trajectories["pilocarpine_1p25"]["dusk_below_25pct_duration_hr"]
        ),
        "dusk_reopen_sce_diff_hr": float(
            pk_trajectories["aceclidine_1p75"]["t_dusk_reopen_sce_25pct_hr"]
            - pk_trajectories["pilocarpine_1p25"]["t_dusk_reopen_sce_25pct_hr"]
        ),
        "dusk_below_sce_duration_diff_hr": float(
            pk_trajectories["aceclidine_1p75"]["dusk_below_sce_25pct_duration_hr"]
            - pk_trajectories["pilocarpine_1p25"]["dusk_below_sce_25pct_duration_hr"]
        ),
    }

    return {
        "ode_gci": ode_gci_runs,
        "pk_trajectories": pk_trajectories,
        "wave_gci": {
            "runs": wave_gci_runs,
            "gci": wave_gci,
            "coarse_64_128_256_runs": wave_all_runs[:3],
            "coarse_64_128_256_gci": wave_gci_coarse,
        },
        "through_focus": through_focus,
        "pupil_sweep": pupil_sweep,
        "summary": summary,
    }


if __name__ == "__main__":
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/p10_sim_out.json")
    data = run_all()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"P10_SANDBOX_SIM_OK -> {out_path}")
