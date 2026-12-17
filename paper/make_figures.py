#!/usr/bin/env python3
"""Generate the three figures of paper/paper.typ as pure vector PDFs (pass --png for 300-DPI PNG copies).

Run from the repository root: python3 paper/make_figures.py

evidence/results.json stores the raw solver output at full precision under "sim", so the optical curves are read from it.
check_receipts() first recomputes the pupil dynamics with a Runge-Kutta integrator and the pupil sweep, convergence
study, and headline contrasts with a NumPy port of sim/p10_sandbox_worker.py. It stops the run on any disagreement, and
it also compares every rounded receipt with its raw value. The port shares the formulas of the worker, so agreement
shows reproducibility. Figures are drawn at their placed width, so font sizes print at true size.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"


def load(name):
    return json.loads((ROOT / "evidence" / name).read_text(encoding="utf-8"))


results = load("results.json")
expected = load("expected.json")
checks = load("checks.json")
sim = results["sim"]
limits = expected["checks"]

WIDTH = 6.80  # placed width in inches (letter page, 0.85 in side margins)

# Study inputs, as set in sim/p10_sandbox_worker.py
WAVELENGTH = 555e-9  # m
CENTER_MM = 1.20  # radius of the central zone
ADD, MONO_ADD = 2.00, 1.75  # D
DAY_MM, DUSK_MM = 3.40, 5.20  # baseline pupil diameters
DAY_CD, DUSK_CD = 400.0, 3.0  # luminance in cd/m^2
BENCHMARK = 0.25  # illuminance retention
SCE_RHO = 0.05  # cone directionality in mm^-2, base 10
FREQUENCY = 15.0  # cycles per degree
PRODUCTION = 256  # pupil cells per axis
STEPS = (300.0, 150.0, 75.0)  # s
PILO, ACE = "pilocarpine_1p25", "aceclidine_1p75"
DRUGS = {
    PILO: dict(absorb_min=10.0, eliminate_hr=1.50, scale=3.50, floor_mm=1.95, ciliary=0.50),
    ACE: dict(absorb_min=8.0, eliminate_hr=3.40, scale=5.50, floor_mm=1.60, ciliary=0.00),
}

BLACK = "#000000"
GRID = "#5a6772"
# Okabe-Ito colors
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
VERMILLION = "#D55E00"
# Light tints of the two lens zones outside the pupil, and of the closed-zone region
SKY_TINT, ORANGE_TINT, CLOSED_TINT = "#dceffa", "#fbeecb", "#eeeeee"

MARK = dict(markeredgecolor=BLACK, markeredgewidth=0.4)
MASK = dict(facecolor="white", edgecolor="none", pad=1.0)
LEGEND = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fancybox=False, handlelength=1.8,
              handletextpad=0.5, labelspacing=0.3, columnspacing=1.0, borderpad=0.3, borderaxespad=0.2)

# Stop if Liberation Sans is missing instead of silently substituting another font.
font_manager.findfont("Liberation Sans", fallback_to_default=False)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.sf": "Liberation Sans",
    "mathtext.tt": "Liberation Sans",
    "mathtext.cal": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.fallback": None,
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titlepad": 6,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "text.color": BLACK,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def require(condition, message):
    if not condition:
        raise ValueError(f"Receipt check failed: {message}")


def agree(name, computed, stored, rel=1e-9, absolute=1e-10):
    require(math.isclose(computed, stored, rel_tol=rel, abs_tol=absolute), f"{name}: computed {computed}, stored {stored}")


# Pupil dynamics -----------------------------------------------------------------------------------------------------

def rates(drug):
    return math.log(2.0) / (drug["absorb_min"] * 60.0), math.log(2.0) / (drug["eliminate_hr"] * 3600.0)


def bateman(drug, seconds):
    ka, ke = rates(drug)
    return ka / (ka - ke) * (np.exp(-ke * seconds) - np.exp(-ka * seconds))


def integrate(drug, dt):
    """Classical Runge-Kutta solution over 12 hours. Returns time (s) and aqueous amount."""
    ka, ke = rates(drug)

    def slope(depot, aqueous):
        return -ka * depot, ka * depot - ke * aqueous

    depot, aqueous = 1.0, 0.0
    amounts = [aqueous]
    for _ in range(round(12 * 3600 / dt)):
        a1, b1 = slope(depot, aqueous)
        a2, b2 = slope(depot + 0.5 * dt * a1, aqueous + 0.5 * dt * b1)
        a3, b3 = slope(depot + 0.5 * dt * a2, aqueous + 0.5 * dt * b2)
        a4, b4 = slope(depot + dt * a3, aqueous + dt * b3)
        depot += dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        aqueous += dt / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        amounts.append(aqueous)
    return np.arange(len(amounts)) * dt, np.array(amounts)


def occupancy(drug, amount):
    u = drug["scale"] * amount
    return u * u / (1.0 + u * u)


def pupil(drug, baseline, amount):
    return baseline - (baseline - drug["floor_mm"]) * occupancy(drug, amount)


def cone_area(diameter):
    """Effective pupil area (mm^2) with Stiles-Crawford weighting."""
    k = SCE_RHO * math.log(10.0)
    return math.pi / k * (1.0 - np.exp(-k * np.square(diameter) / 4.0))


def cone_threshold(baseline):
    """Diameter at which the cone-weighted area is a quarter of its baseline."""
    k = SCE_RHO * math.log(10.0)
    return 2.0 * math.sqrt(-math.log(1.0 - BENCHMARK * (1.0 - math.exp(-k * baseline**2 / 4.0))) / k)


def reopening(hours, values, threshold):
    """First upward crossing after the minimum, or zero if the threshold is never undercut."""
    start = int(np.argmin(values))
    if values[start] >= threshold:
        return 0.0
    for i in range(start, len(values) - 1):
        if values[i] < threshold <= values[i + 1]:
            return float(hours[i] + (threshold - values[i]) / (values[i + 1] - values[i]) * (hours[i + 1] - hours[i]))
    return float(hours[-1])


def time_below(hours, values, threshold):
    total = 0.0
    for left, right, dt in zip(values[:-1] - threshold, values[1:] - threshold, np.diff(hours)):
        if left <= 0.0 and right <= 0.0:
            total += dt
        elif left <= 0.0 < right:
            total += dt * -left / (right - left)
        elif right <= 0.0 < left:
            total += dt * -right / (left - right)
    return float(total)


def convergence(coarse, medium, fine):
    """Observed order and fine-grid index (%) for a refinement ratio of 2."""
    ratio = (coarse - medium) / (medium - fine)
    require(ratio > 1.0, "changes shrink under refinement")
    return math.log2(ratio), 125.0 * abs((fine - medium) / fine) / (ratio - 1.0)


@lru_cache(maxsize=None)
def dynamics(name):
    """Dusk and daytime trajectories on the 75 s grid, with full-precision crossings."""
    drug = DRUGS[name]
    seconds, amount = integrate(drug, STEPS[-1])
    hours = seconds / 3600.0
    day, dusk = pupil(drug, DAY_MM, amount), pupil(drug, DUSK_MM, amount)
    geometric, cone = (dusk / DUSK_MM) ** 2, cone_area(dusk) / cone_area(DUSK_MM)
    return {
        "hours": hours, "amount": amount, "day": day, "dusk": dusk, "geometric": geometric, "cone": cone,
        "reopen": reopening(hours, dusk, DUSK_MM * math.sqrt(BENCHMARK)),
        "below": time_below(hours, dusk, DUSK_MM * math.sqrt(BENCHMARK)),
        "reopen_cone": reopening(hours, cone, BENCHMARK),
        "below_cone": time_below(hours, cone, BENCHMARK),
    }


# Wave optics --------------------------------------------------------------------------------------------------------

def lens_path(design, r2):
    """Optical path of a lens design (m) for squared radii in m^2."""
    rc2 = (CENTER_MM * 1e-3) ** 2
    if design == "center_near":
        return -0.5 * ADD * (r2 - rc2) * (r2 <= rc2)
    if design == "center_distance":
        return -0.5 * ADD * (r2 - rc2) * (r2 > rc2)
    if design == "aspheric":
        return -0.5 * ADD * rc2 * np.arctan(r2 / rc2)
    if design == "near_eye":
        return -0.5 * MONO_ADD * r2
    require(design == "unaided", f"known design {design}")
    return np.zeros_like(r2)


def fine_grid(diameter, cells):
    """Squared radii (m^2) at the 4x4 midpoints of every pupil cell."""
    width = diameter * 1e-3
    step = width / cells
    centers = (np.arange(cells) + 0.5) * step - 0.5 * width
    offsets = ((np.arange(4) + 0.5) / 4.0 - 0.5) * step
    squares = (centers[:, None] + offsets).ravel() ** 2
    return squares[:, None] + squares[None, :], step


def cell_mean(values, cells):
    return values.reshape(cells, 4, cells, 4).mean(axis=(1, 3))


@lru_cache(maxsize=None)
def contrast(design, diameter, vergence=0.0, ciliary=0.0, cells=PRODUCTION):
    """MTF at 15 cpd, read from the two grid axes by linear interpolation."""
    r2, step = fine_grid(diameter, cells)
    path = 0.5 * (vergence - ciliary) * r2 + lens_path(design, r2)
    field = np.where(r2 <= (0.5e-3 * diameter) ** 2, np.exp(2j * math.pi / WAVELENGTH * path), 0.0)
    size = 4 * cells
    spread = np.abs(np.fft.fft2(cell_mean(field, cells), s=(size, size))) ** 2
    transfer = np.abs(np.fft.ifft2(spread))
    axes = 0.5 * (transfer[0] + transfer[:, 0]) / transfer[0, 0]
    position = FREQUENCY / (step / WAVELENGTH * math.pi / 180.0)
    index = int(position)
    share = position - index
    return float((1.0 - share) * axes[index] + share * axes[index + 1])


def clear_contrast(diameter):
    """Exact incoherent MTF of a clear circular pupil at 15 cpd."""
    s = FREQUENCY / (diameter * 1e-3 / WAVELENGTH * math.pi / 180.0)
    return 2.0 / math.pi * (math.acos(s) - s * math.sqrt(1.0 - s * s))


def edge_share():
    """Relative loss of the zero-frequency normalization caused by partially filled edge cells."""
    r2, _ = fine_grid(DAY_MM, PRODUCTION)
    mask = cell_mean((r2 <= (0.5e-3 * DAY_MM) ** 2).astype(float), PRODUCTION)
    return float(mask.sum() / np.square(mask).sum() - 1.0)


def curve(state, lens, field="mtf15"):
    rows = sim["through_focus"][state]["modalities"][lens]
    return [row["V_D"] for row in rows], [row[field] for row in rows]


def pick(state, lens, vergence, field="mtf15"):
    return dict(zip(*curve(state, lens, field)))[vergence]


# Receipt checks -----------------------------------------------------------------------------------------------------

def check_inputs():
    stated = (WAVELENGTH * 1e9, CENTER_MM, ADD, MONO_ADD, DAY_CD, DUSK_CD, BENCHMARK)
    keys = ("wavelength_nm", "mfcl_rc_mm", "mfcl_add_D", "monovision_add_D", "day_luminance_cd_m2",
            "dusk_luminance_cd_m2", "dusk_safety_eta_min")
    for key, value in zip(keys, stated):
        agree(key, value, expected[key])


def check_dynamics():
    """Recompute both drug profiles, their convergence, and every stored crossing."""
    for name, drug in DRUGS.items():
        one_hour, exposure = [], []
        for dt, row in zip(STEPS, sim["ode_gci"][name]["runs"]):
            seconds, amount = integrate(drug, dt)
            loss = 1.0 - (pupil(drug, DUSK_MM, amount) / DUSK_MM) ** 2
            one_hour.append(float(amount[round(3600 / dt)]))
            exposure.append(float(np.sum(0.5 * (loss[1:] + loss[:-1])) * dt / 3600.0))
            agree(f"{name} exact error at {dt} s", float(np.max(np.abs(amount - bateman(drug, seconds)))),
                  row["max_exact_err"], absolute=1e-12)
            agree(f"{name} amount at 1 h", one_hour[-1], row["A_aq_1h"])
            agree(f"{name} amount at 4 h", float(amount[round(4 * 3600 / dt)]), row["A_aq_4h"])
            agree(f"{name} exposure", exposure[-1], row["dusk_loss_exposure_hr"])
        for values, key in ((one_hour, "gci_A_aq_1h"), (exposure, "gci_dusk_loss_exp")):
            order, index = convergence(*values)
            agree(f"{name} {key} order", order, sim["ode_gci"][name][key]["p_obs"], rel=1e-6)
            agree(f"{name} {key} index", index, sim["ode_gci"][name][key]["gci_fine_pct"], rel=1e-6)

        run, stored = dynamics(name), sim["pk_trajectories"][name]
        nadir = int(np.argmin(run["day"]))
        at_eight = round(8 * 3600 / STEPS[-1])
        computed = {
            "t_peak_hr": run["hours"][nadir],
            "u_peak": drug["scale"] * run["amount"][nadir],
            "D_peak_day_mm": run["day"][nadir],
            "D_peak_dusk_mm": run["dusk"][nadir],
            "ciliary_peak_D": drug["ciliary"] * occupancy(drug, run["amount"][nadir]),
            "eta_peak_dusk": run["geometric"][nadir],
            "eta_sce_peak_dusk": run["cone"][nadir],
            "td_base_dusk": DUSK_CD * math.pi / 4.0 * DUSK_MM**2,
            "td_peak_dusk": DUSK_CD * math.pi / 4.0 * run["dusk"][nadir] ** 2,
            "td_sce_base_dusk": DUSK_CD * cone_area(DUSK_MM),
            "td_sce_peak_dusk": DUSK_CD * cone_area(run["dusk"][nadir]),
            "dusk_safe_D_mm": DUSK_MM * math.sqrt(BENCHMARK),
            "dusk_safe_sce_D_mm": cone_threshold(DUSK_MM),
            "t_dusk_reopen_25pct_hr": run["reopen"],
            "dusk_below_25pct_duration_hr": run["below"],
            "t_dusk_reopen_sce_25pct_hr": run["reopen_cone"],
            "dusk_below_sce_25pct_duration_hr": run["below_cone"],
            "cn_shutdown_duration_day_hr": time_below(run["hours"], run["day"], 2.0 * CENTER_MM),
            "cn_shutdown_duration_dusk_hr": time_below(run["hours"], run["dusk"], 2.0 * CENTER_MM),
            "D_8h_dusk_mm": run["dusk"][at_eight],
            "eta_8h_dusk": run["geometric"][at_eight],
        }
        for key, value in computed.items():
            agree(f"{name} {key}", float(value), stored[key])


def check_optics():
    """Recompute the pupil sweep, the grid study, and the headline contrasts."""
    share = edge_share()
    for row in sim["pupil_sweep"]:
        diameter = row["D_mm"]
        near, distance = contrast("center_near", diameter), contrast("center_distance", diameter)
        clear = contrast("unaided", diameter)
        agree(f"center-near contrast at {diameter} mm", near, row["cn_dist_mtf15"])
        agree(f"center-distance contrast at {diameter} mm", distance, row["cd_dist_mtf15"])
        agree(f"unaided contrast at {diameter} mm", clear, row["unaided_dist_mtf15"])
        agree(f"mirror symmetry at {diameter} mm", row["cn_near2D_mtf15"], row["cd_dist_mtf15"])
        agree(f"mirror symmetry at {diameter} mm", row["cd_near2D_mtf15"], row["cn_dist_mtf15"])
        outer = max(0.0, 1.0 - (2.0 * CENTER_MM / diameter) ** 2)
        require(abs(row["cn_dist_frac"] - outer) < 2e-4, f"outer-zone area at {diameter} mm")
        offset = clear / clear_contrast(diameter) - 1.0
        require(0.0020 < offset < 0.0028 and abs(offset - share) < 5e-4, f"clear-pupil offset at {diameter} mm: {offset}")

    grids = {}
    for row in sim["wave_gci"]["coarse_64_128_256_runs"] + sim["wave_gci"]["runs"]:
        grids[row["n_pupil"]] = contrast("center_near", DAY_MM, cells=row["n_pupil"])
        agree(f"contrast on {row['n_pupil']} cells", grids[row["n_pupil"]], row["mtf15"])
    for cells, key in (((128, 256, 512), "gci"), ((64, 128, 256), "coarse_64_128_256_gci")):
        order, index = convergence(*[grids[n] for n in cells])
        agree(f"order on {cells}", order, sim["wave_gci"][key]["p_obs"], rel=1e-6)
        agree(f"index on {cells}", index, sim["wave_gci"][key]["gci_fine_pct"], rel=1e-6)

    summary = sim["summary"]
    ace, pilo = sim["pk_trajectories"][ACE]["D_peak_day_mm"], sim["pk_trajectories"][PILO]["D_peak_day_mm"]
    shift = sim["pk_trajectories"][PILO]["ciliary_peak_D"]
    for key, value in {
        "cn_ace_dist_mtf15": contrast("center_near", ace),
        "cd_ace_dist_mtf15": contrast("center_distance", ace),
        "cn_pilo_dist_mtf15": contrast("center_near", pilo, ciliary=shift),
        "cd_pilo_dist_mtf15": contrast("center_distance", pilo, ciliary=shift),
        "pilo_unaided_dist_no_ciliary_mtf15": contrast("unaided", pilo),
        "mono_ace_interm_mtf15": contrast("near_eye", ace, vergence=1.25),
        "cn_aspheric_base_dist_mtf15": contrast("aspheric", DAY_MM),
        "cn_aspheric_ace_dist_mtf15": contrast("aspheric", ace),
        "cn_aspheric_ace_near2D_mtf15": contrast("aspheric", ace, vergence=2.0),
        # A center-near lens without its phase is a clear pupil.
        "phase_disable_ratio": contrast("unaided", DAY_MM) / contrast("center_near", DAY_MM),
        "max_nyquist_cycles_per_cell": 3.0 * 0.5e-3 * DUSK_MM * DUSK_MM * 1e-3 / PRODUCTION / WAVELENGTH,
    }.items():
        agree(key, value, summary[key])


def rounded_receipts():
    """Text of every rounded receipt, formatted from the raw solver output."""
    s, wave, ode = sim["summary"], sim["wave_gci"], sim["ode_gci"]
    pilo, ace = sim["pk_trajectories"][PILO], sim["pk_trajectories"][ACE]
    texts = {
        "ode_max_err": f"{s['ode_max_exact_err']:.2e}",
        "ode_coarse_err": f"{s['ode_coarse_300s_max_err']:.2e}",
        "ode_ace_p": f"{ode[ACE]['gci_A_aq_1h']['p_obs']:.2f}",
        "ode_ace_gci_pct": f"{ode[ACE]['gci_A_aq_1h']['gci_fine_pct']:.2e}",
        "ode_dusk_p": f"{ode[ACE]['gci_dusk_loss_exp']['p_obs']:.2f}",
        "ode_dusk_gci_pct": f"{ode[ACE]['gci_dusk_loss_exp']['gci_fine_pct']:.4f}",
        "parseval_max": f"{s['parseval_max_rel_err']:.2e}",
        "max_nyquist_cycles": f"{s['max_nyquist_cycles_per_cell']:.3f}",
        "production_n_pupil": f"{s['production_n_pupil']}",
        "phase_disable_ratio": f"{s['phase_disable_ratio']:.2f}",
        "wave_p": f"{wave['gci']['p_obs']:.3f}",
        "wave_gci_pct": f"{wave['gci']['gci_fine_pct']:.3f}",
        "wave_coarse_gci_pct": f"{wave['coarse_64_128_256_gci']['gci_fine_pct']:.3f}",
        "pilo_cil_peak": f"{pilo['ciliary_peak_D']:.2f}",
        "dusk_td_base": f"{ace['td_base_dusk']:.2f}",
        "dusk_td_sce_base": f"{ace['td_sce_base_dusk']:.2f}",
        "dusk_safe_sce_D_mm": f"{ace['dusk_safe_sce_D_mm']:.2f}",
        "ace_D_8h_dusk": f"{ace['D_8h_dusk_mm']:.2f}",
        "ace_eta_8h_dusk_pct": f"{100 * ace['eta_8h_dusk']:.1f}",
        "delta_D_peak_dusk": f"{ace['D_peak_dusk_mm'] - pilo['D_peak_dusk_mm']:.2f}",
        "delta_eta_peak_dusk_pp": f"{100 * (ace['eta_peak_dusk'] - pilo['eta_peak_dusk']):.1f}",
        "delta_td_peak_dusk": f"{ace['td_peak_dusk'] - pilo['td_peak_dusk']:.2f}",
        "delta_eta_sce_peak_dusk_pp": f"{100 * (ace['eta_sce_peak_dusk'] - pilo['eta_sce_peak_dusk']):.1f}",
        "delta_td_sce_peak_dusk": f"{ace['td_sce_peak_dusk'] - pilo['td_sce_peak_dusk']:.2f}",
        "reopen_diff_hr": f"{s['dusk_reopen_diff_hr']:.2f}",
        "below_diff_hr": f"{s['dusk_below_duration_diff_hr']:.2f}",
        "reopen_sce_diff_hr": f"{s['dusk_reopen_sce_diff_hr']:.2f}",
        "below_sce_diff_hr": f"{s['dusk_below_sce_duration_diff_hr']:.2f}",
        "cn_ace_dist_chg_pct": f"{s['cn_ace_dist_change_pct']:+.1f}",
        "cd_ace_dist_gain_pct": f"{s['cd_ace_dist_gain_pct']:+.1f}",
        "cn_asph_ace_chg_pct": f"{s['cn_aspheric_ace_dist_change_pct']:+.1f}",
        "cd_over_cn_ace_ratio": f"{s['cd_over_cn_ace_dist_ratio']:.1f}",
        "cd_over_cn_pilo_ratio": f"{s['cd_over_cn_pilo_dist_ratio']:.1f}",
        "mono_ace_int_gain": f"{s['mono_ace_interm_gain']:+.3f}",
        "cn_asph_base_dist": f"{s['cn_aspheric_base_dist_mtf15']:.3f}",
        "cn_asph_ace_dist": f"{s['cn_aspheric_ace_dist_mtf15']:.3f}",
        "cn_asph_ace_near2": f"{s['cn_aspheric_ace_near2D_mtf15']:.3f}",
        "pilo_un_cil_dist": f"{s['pilo_unaided_dist_with_ciliary_mtf15']:.3f}",
        "pilo_un_nocil_dist": f"{s['pilo_unaided_dist_no_ciliary_mtf15']:.3f}",
        "dusk_base_un_dist_eff": f"{pick('dusk_baseline', 'unaided', 0.0, 'mtf15_eff'):.3f}",
    }
    for name, row in zip(("wave_f3", "wave_f2", "wave_f1"), wave["runs"]):
        texts[name] = f"{row['mtf15']:.5f}"
    for tag, drug in (("pilo", pilo), ("ace", ace)):
        texts.update({
            f"{tag}_t_peak_hr": f"{drug['t_peak_hr']:.2f}",
            f"{tag}_D_peak_day": f"{drug['D_peak_day_mm']:.2f}",
            f"{tag}_D_peak_dusk": f"{drug['D_peak_dusk_mm']:.2f}",
            f"{tag}_eta_peak_dusk_pct": f"{100 * drug['eta_peak_dusk']:.1f}",
            f"{tag}_loss_peak_dusk_pct": f"{100 * (1 - drug['eta_peak_dusk']):.1f}",
            f"{tag}_eta_sce_peak_dusk_pct": f"{100 * drug['eta_sce_peak_dusk']:.1f}",
            f"{tag}_td_peak_dusk": f"{drug['td_peak_dusk']:.2f}",
            f"{tag}_td_sce_peak_dusk": f"{drug['td_sce_peak_dusk']:.2f}",
            f"{tag}_reopen_25_hr": f"{drug['t_dusk_reopen_25pct_hr']:.2f}",
            f"{tag}_below_25_hr": f"{drug['dusk_below_25pct_duration_hr']:.2f}",
            f"{tag}_reopen_sce_25_hr": f"{drug['t_dusk_reopen_sce_25pct_hr']:.2f}",
            f"{tag}_below_sce_25_hr": f"{drug['dusk_below_sce_25pct_duration_hr']:.2f}",
            f"{tag}_cn_shutdown_day_hr": f"{drug['cn_shutdown_duration_day_hr']:.2f}",
        })
    texts["ace_loss_sce_peak_dusk_pct"] = f"{100 * (1 - ace['eta_sce_peak_dusk']):.1f}"
    for key, state, lens, vergence in (
        ("cn_base_dist", "day_baseline", "cn_mfcl", 0.0), ("cn_pilo_dist", "day_pilo_peak", "cn_mfcl", 0.0),
        ("cn_pilo_near2", "day_pilo_peak", "cn_mfcl", 2.0), ("cn_ace_dist", "day_ace_peak", "cn_mfcl", 0.0),
        ("cn_ace_int", "day_ace_peak", "cn_mfcl", 1.25), ("cn_ace_near2", "day_ace_peak", "cn_mfcl", 2.0),
        ("cd_base_dist", "day_baseline", "cd_mfcl", 0.0), ("cd_pilo_dist", "day_pilo_peak", "cd_mfcl", 0.0),
        ("cd_pilo_near2", "day_pilo_peak", "cd_mfcl", 2.0), ("cd_ace_dist", "day_ace_peak", "cd_mfcl", 0.0),
        ("cd_ace_int", "day_ace_peak", "cd_mfcl", 1.25), ("cd_ace_near2", "day_ace_peak", "cd_mfcl", 2.0),
        ("un_base_dist", "day_baseline", "unaided", 0.0), ("un_base_near2", "day_baseline", "unaided", 2.0),
        ("un_ace_dist", "day_ace_peak", "unaided", 0.0), ("un_ace_int", "day_ace_peak", "unaided", 1.25),
        ("un_ace_near2", "day_ace_peak", "unaided", 2.0), ("mono_base_dist", "day_baseline", "monovision", 0.0),
        ("mono_base_int", "day_baseline", "monovision", 1.25), ("mono_pilo_dist", "day_pilo_peak", "monovision", 0.0),
        ("mono_ace_dist", "day_ace_peak", "monovision", 0.0), ("mono_ace_int", "day_ace_peak", "monovision", 1.25),
        ("mono_ace_near2", "day_ace_peak", "monovision", 2.0),
    ):
        texts[key] = f"{pick(state, lens, vergence):.3f}"
    for lens in ("cn", "cd"):
        texts[f"dusk_ace_{lens}_dist_opt"] = f"{pick('dusk_ace_peak', f'{lens}_mfcl', 0.0):.3f}"
        texts[f"dusk_ace_{lens}_dist_eff"] = f"{pick('dusk_ace_peak', f'{lens}_mfcl', 0.0, 'mtf15_eff'):.3f}"
    return texts


def check_gates():
    require(checks["all_passed"] and checks["passed_count"] == checks["total_count"] == len(checks["checks"]) == 22,
            "22 stored gates passed")
    require(results["checks_passed"] == "22/22", "gate count in results.json")
    require(len(limits) == 19, "19 thresholds in expected.json")
    for name, limit in limits.items():
        row = checks["checks"][name]
        require(row["expected"] == limit, f"threshold of {name}")
        for kind, bound in limit.items():
            if kind == "must_be":
                inside = row["observed"] is bound
            else:
                inside = row["observed"] <= bound if kind.startswith("max") else row["observed"] >= bound
            require(inside, f"{name} {kind}")
    # The Parseval residual depends on the FFT library, so only its gate is checked.
    require(sim["summary"]["parseval_max_rel_err"] <= limits["parseval_max_rel_err"]["max_err"], "Parseval residual")


def check_receipts():
    """Stop unless the recomputed study, the raw output, and the rounded receipts agree."""
    check_inputs()
    check_gates()
    texts = rounded_receipts()
    wrong = [f"{key}: raw {text}, stored {results.get(key)}" for key, text in texts.items() if text != results.get(key)]
    require(not wrong, "\n  " + "\n  ".join(wrong))
    other = {"project", "vendor_commit_short", "fg_static_sha_short", "fg_dyn_sha_short", "fg_static_theorems",
             "fg_static_audited", "fg_dyn_theorems", "fg_dyn_audited", "custom_lean_count", "checks_passed",
             "formalgen_static", "formalgen_dyn", "lean_audit", "checks_summary", "sim"}
    require(set(results) == set(texts) | other, f"uncovered receipts {sorted(set(results) ^ (set(texts) | other))}")
    check_dynamics()
    check_optics()
    print(f"Receipts agree: {len(texts)} rounded values, pupil dynamics, pupil sweep, and grid study")


# Figures ------------------------------------------------------------------------------------------------------------

def add_axes_inches(fig, left, bottom, width, height):
    """Add axes at a position given in inches."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([left / fig_w, bottom / fig_h, width / fig_w, height / fig_h])


def add_grid(ax, **kwargs):
    ax.grid(linestyle="--", linewidth=0.5, color=GRID, alpha=0.3, **kwargs)


def save(fig, name, write_png):
    """Write the vector PDF embedded in the paper and, on request, a 300-DPI PNG."""
    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT / f"{name}.pdf"
    fig.savefig(pdf_path, metadata={"CreationDate": None})
    print(f"Generated {pdf_path.relative_to(ROOT)}")
    if write_png:
        png_path = OUT / f"{name}.png"
        fig.savefig(png_path, dpi=300)
        print(f"Generated {png_path.relative_to(ROOT)}")
    plt.close(fig)


def draw_lens(ax, x, y, pupil_mm, center, outer):
    """Two-zone lens at true scale. Colors are (inside the pupil, outside the pupil) pairs."""
    radius = 0.5 * pupil_mm
    ax.add_patch(Circle((x, y), 2.0, facecolor=outer[1], edgecolor="none", zorder=1))
    if radius > CENTER_MM:
        ax.add_patch(Circle((x, y), radius, facecolor=outer[0], edgecolor="none", zorder=2))
    ax.add_patch(Circle((x, y), CENTER_MM, facecolor=center[1], edgecolor="none", zorder=3))
    ax.add_patch(Circle((x, y), min(radius, CENTER_MM), facecolor=center[0], edgecolor="none", zorder=4))
    ax.add_patch(Circle((x, y), radius, facecolor="none", edgecolor=BLACK, linewidth=1.2, zorder=5))


def fig1_zone_masking(write_png):
    fig = plt.figure(figsize=(WIDTH, 2.95))
    nadir = sim["pk_trajectories"][ACE]["D_peak_day_mm"]

    # (a) Zones seen by the two pupils, drawn in millimeters
    per_mm = 0.205
    width, height = 3.05, 2.22
    ax = add_axes_inches(fig, 0.05, 0.42, width, height)
    ax.set_xlim(0, width / per_mm)
    ax.set_ylim(0, height / per_mm)
    ax.axis("off")
    columns = ((6.0, DAY_MM, f"Baseline ({DAY_MM:.2f} mm)"), (11.9, nadir, f"Nadir ({nadir:.2f} mm)"))
    distance, near = (SKY, SKY_TINT), (ORANGE, ORANGE_TINT)
    for x, pupil_mm, title in columns:
        ax.text(x, 10.15, title, ha="center", va="center")
        outer = max(0.0, 1.0 - (2.0 * CENTER_MM / pupil_mm) ** 2)
        draw_lens(ax, x, 7.5, pupil_mm, near, distance)
        ax.text(x, 5.05, f"{100 * outer:.0f}% distance", ha="center", va="center")
        draw_lens(ax, x, 2.7, pupil_mm, distance, near)
        ax.text(x, 0.25, f"{100 * (1 - outer):.0f}% distance", ha="center", va="center")
    ax.text(1.75, 7.5, "Center-\nnear", ha="center", va="center")
    ax.text(1.75, 2.7, "Center-\ndistance", ha="center", va="center")
    handles = [Patch(facecolor=SKY, label="Distance"), Patch(facecolor=ORANGE, label="Near"),
               Line2D([], [], color=BLACK, linewidth=1.2, label="Pupil edge")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, -0.03), ncol=3, **LEGEND)
    ax.set_title("(a) Zones inside the pupil")

    # (b) Distance contrast against pupil diameter
    ax = add_axes_inches(fig, 3.87, 0.48, 2.83, 2.16)
    diameters = [row["D_mm"] for row in sim["pupil_sweep"]]
    ax.axvspan(1.3, 2.0 * CENTER_MM, facecolor=CLOSED_TINT, edgecolor="none", zorder=0)
    ax.axvline(2.0 * CENTER_MM, linestyle="--", linewidth=0.9, color=BLACK, zorder=1.5)
    for key, label, color, marker, style, size in (
        ("unaided_dist_mtf15", "Unaided", BLACK, "^", "--", 3.5),
        ("cd_dist_mtf15", "Center-distance", BLUE, "s", "-", 4.0),
        ("cn_dist_mtf15", "Center-near", VERMILLION, "o", "-", 4.5),
    ):
        ax.plot(diameters, [row[key] for row in sim["pupil_sweep"]], color=color, marker=marker, markersize=size,
                linestyle=style, linewidth=1.5 if style == "-" else 1.0, zorder=4 if style == "-" else 5, label=label,
                **MARK)
    nadir_contrast = [pick("day_ace_peak", lens, 0.0) for lens in ("cn_mfcl", "cd_mfcl")]
    ax.plot([nadir, nadir], nadir_contrast, linestyle="none", marker="D", markersize=8, markerfacecolor="none",
            markeredgecolor=BLACK, markeredgewidth=1.0, zorder=6, label="Aceclidine nadir")
    ax.text(1.85, 0.33, "outer zone\nhidden", ha="center", va="center", zorder=3,
            bbox=dict(facecolor=CLOSED_TINT, edgecolor="none", pad=1.0))
    ax.text(2.0 * CENTER_MM + 0.07, 0.97, f"{2 * CENTER_MM:.2f} mm", ha="left", va="center", zorder=3, bbox=MASK)
    ax.set_xlim(1.3, 5.3)
    ax.set_xticks([2, 3, 4, 5])
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Pupil diameter (mm)")
    ax.set_ylabel("Distance MTF at 15 cpd")
    ax.set_title("(b) Distance contrast")
    add_grid(ax)
    ax.legend(loc="upper center", ncol=2, **LEGEND)
    save(fig, "fig1_zone_masking", write_png)


def fig2_through_focus(write_png):
    fig = plt.figure(figsize=(WIDTH, 2.90))
    trajectories = sim["pk_trajectories"]
    panels = (
        ("day_baseline", f"(a) Baseline, {DAY_MM:.2f} mm"),
        ("day_pilo_peak", f"(b) Pilocarpine, {trajectories[PILO]['D_peak_day_mm']:.2f} mm"),
        ("day_ace_peak", f"(c) Aceclidine, {trajectories[ACE]['D_peak_day_mm']:.2f} mm"),
    )
    # The monovision line is wide and the unaided line is thin, so curves that coincide stay visible.
    styles = (
        ("cn_mfcl", "Center-near", dict(color=VERMILLION, marker="o", markersize=4.0, linewidth=1.5, zorder=4, **MARK)),
        ("cd_mfcl", "Center-distance", dict(color=BLUE, marker="s", markersize=3.8, linewidth=1.5, zorder=3.5, **MARK)),
        ("monovision", "Monovision, better eye", dict(color=GREEN, linewidth=3.2, zorder=3)),
        ("unaided", "Unaided", dict(color=BLACK, linestyle="--", linewidth=0.9, zorder=5)),
    )
    for k, (state, title) in enumerate(panels):
        ax = add_axes_inches(fig, 0.52 + 2.07 * k, 0.48, 1.95, 1.87)
        for lens, label, style in styles:
            ax.plot(*curve(state, lens), label=label, **style)
        ax.set_xlim(-0.6, 3.1)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_ylim(0, 0.9)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        if k:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("MTF at 15 cpd")
        ax.set_xlabel("Target vergence (D)")
        ax.set_title(title)
        add_grid(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, **LEGEND)
    save(fig, "fig2_through_focus", write_png)


def fig3_dusk_retention(write_png):
    fig = plt.figure(figsize=(WIDTH, 2.85))
    looks = ((PILO, "Pilocarpine", ORANGE), (ACE, "Aceclidine", PURPLE))
    geometric_mm, cone_mm = DUSK_MM * math.sqrt(BENCHMARK), cone_threshold(DUSK_MM)

    # (a) Pupil diameter with the two benchmark diameters
    ax = add_axes_inches(fig, 0.50, 0.48, 2.83, 2.08)
    for name, label, color in looks:
        run = dynamics(name)
        ax.plot(run["hours"], run["dusk"], color=color, linewidth=1.8, zorder=4, label=label)
        ax.plot([run["reopen"]], [geometric_mm], marker="o", markersize=5, color=color, linestyle="none", zorder=5, **MARK)
        ax.text(run["reopen"] + 0.28, 0.5 * (geometric_mm + cone_mm), f"{run['reopen']:.2f} h", ha="left", va="center",
                zorder=1.5, bbox=dict(MASK, pad=0.4))
    crossing = dynamics(ACE)["reopen_cone"]
    ax.plot([crossing], [cone_mm], marker="s", markersize=5, color=PURPLE, linestyle="none", zorder=5, **MARK)
    ax.text(crossing + 0.28, cone_mm - 0.22, f"{crossing:.2f} h", ha="left", va="center", zorder=1.5, bbox=MASK)
    ax.axhline(geometric_mm, linestyle="--", linewidth=0.9, color=BLACK, zorder=2)
    ax.axhline(cone_mm, linestyle=":", linewidth=1.2, color=BLACK, zorder=2)
    ax.text(11.95, geometric_mm + 0.22, "geometric 25%", ha="right", va="center", zorder=1.5, bbox=MASK)
    ax.text(11.95, cone_mm - 0.22, "cone-weighted 25%", ha="right", va="center", zorder=1.5, bbox=MASK)
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_ylim(1.4, 6.2)
    ax.set_yticks([2, 3, 4, 5])
    ax.set_xlabel("Time after dose (h)")
    ax.set_ylabel("Pupil diameter (mm)")
    ax.set_title(f"(a) Dusk pupil, baseline {DUSK_MM:.2f} mm")
    add_grid(ax, axis="x")
    ax.legend(loc="upper center", ncol=2, **LEGEND)

    # (b) Illuminance retention, each measure relative to its own baseline
    ax = add_axes_inches(fig, 3.87, 0.48, 2.83, 2.08)
    for name, _, color in looks:
        run = dynamics(name)
        ax.plot(run["hours"], 100 * run["geometric"], color=color, linewidth=1.8, zorder=4)
        ax.plot(run["hours"], 100 * run["cone"], color=color, linewidth=1.3, linestyle="--", zorder=3)
        ax.plot([run["reopen"]], [100 * BENCHMARK], marker="o", markersize=5, color=color, linestyle="none", zorder=5,
                **MARK)
    ax.plot([crossing], [100 * BENCHMARK], marker="s", markersize=5, color=PURPLE, linestyle="none", zorder=5, **MARK)
    ax.axhline(100 * BENCHMARK, linestyle="-", linewidth=0.9, color=BLACK, zorder=2)
    handles = [Line2D([], [], color=BLACK, linewidth=1.8, label="Geometric"),
               Line2D([], [], color=BLACK, linewidth=1.3, linestyle="--", label="Cone-weighted")]
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Time after dose (h)")
    ax.set_ylabel("Illuminance retained (%)")
    ax.set_title("(b) Retinal illuminance")
    add_grid(ax)
    ax.legend(handles=handles, loc="upper center", ncol=2, **LEGEND)
    save(fig, "fig3_dusk_retention", write_png)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the receipts and draw the paper figures.")
    parser.add_argument("--png", action="store_true", help="also write 300-DPI PNG copies")
    png = parser.parse_args().png
    check_receipts()
    fig1_zone_masking(png)
    fig2_through_focus(png)
    fig3_dusk_retention(png)
