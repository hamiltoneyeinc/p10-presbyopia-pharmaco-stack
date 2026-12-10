"""Open Apache-2.0 single-drug presbyopia miotic PK/PD & MFCL zone-shutdown demo (Project P10).

Evaluates the formally verified Bateman 2-compartment PK trajectory, Hill Emax (n=2) pupil
diameter, quadratic retinal illuminance retention (D_m / D_0)^2, and concentric MFCL
outer-zone shutdown flag (R_p <= r_c) for a single miotic parameterization.
"""
from __future__ import annotations

import math


def bateman_aqueous(k_a: float, k_e: float, t_sec: float) -> float:
    return (k_a / (k_a - k_e)) * (math.exp(-k_e * t_sec) - math.exp(-k_a * t_sec))


def hill_pupil_mm(D0_mm: float, D_min_mm: float, u_conc: float) -> float:
    occ = (u_conc * u_conc) / (1.0 + u_conc * u_conc)
    return D0_mm - (D0_mm - D_min_mm) * occ


def mfcl_zone_status(D_mm: float, rc_mm: float, design: str) -> dict[str, float | bool | str]:
    R_p = 0.5 * D_mm
    outer_frac = 0.0 if R_p <= rc_mm else 1.0 - (rc_mm / R_p) ** 2
    inner_frac = 1.0 - outer_frac
    if design == "center_near":
        dist_frac, near_frac = outer_frac, inner_frac
        shutdown = R_p <= rc_mm
        alert = "DISTANCE_ZONE_SHUTDOWN_RISK" if shutdown else "DUAL_ZONE_ACTIVE"
    elif design == "center_distance":
        dist_frac, near_frac = inner_frac, outer_frac
        shutdown = R_p <= rc_mm
        alert = "NEAR_ADD_ZONE_SHUTDOWN" if shutdown else "DUAL_ZONE_ACTIVE"
    else:
        raise ValueError("design must be 'center_near' or 'center_distance'")
    return {
        "pupil_diam_mm": D_mm,
        "dist_zone_frac": dist_frac,
        "near_zone_frac": near_frac,
        "outer_zone_shutdown": shutdown,
        "status": alert,
    }


def evaluate_single_drug_dusk(
    t_hr: float,
    D0_dusk_mm: float = 5.20,
    D_min_mm: float = 1.60,
    t_half_abs_min: float = 8.0,
    t_half_el_hr: float = 3.40,
    dose_scale: float = 5.50,
    rc_mm: float = 1.20,
) -> dict[str, float | str | dict]:
    k_a = math.log(2.0) / (t_half_abs_min * 60.0)
    k_e = math.log(2.0) / (t_half_el_hr * 3600.0)
    u = dose_scale * bateman_aqueous(k_a, k_e, t_hr * 3600.0)
    D_m = hill_pupil_mm(D0_dusk_mm, D_min_mm, u)
    eta = (D_m / D0_dusk_mm) ** 2
    return {
        "t_hr": t_hr,
        "D_miotic_mm": round(D_m, 3),
        "retinal_illuminance_retention": round(eta, 4),
        "dusk_25pct_threshold_met": eta >= 0.25,
        "cn_mfcl": mfcl_zone_status(D_m, rc_mm, "center_near"),
        "cd_mfcl": mfcl_zone_status(D_m, rc_mm, "center_distance"),
    }


if __name__ == "__main__":
    for hr in [0.5, 1.0, 4.0, 8.0]:
        print(evaluate_single_drug_dusk(hr))
