// Compile from the repository root: typst compile --root . --creation-timestamp 1797465600 paper/paper.typ paper/paper.pdf
#import "opto_paper.typ": opto_paper, R, doi_link, toprule, midrule, bottomrule

#let data = json("../evidence/results.json")
#let expected = json("../evidence/expected.json")
#let receipt = json("../evidence/receipt.json")
#let checks = json("../evidence/checks.json")
#let audit = json("../evidence/lean_audit.json")
#let review = json("../review/adversarial_review_receipt.json")
#let limits = expected.checks

#let num(key) = float(R(data, key))
#let signed(value) = value.replace("-", "−")
// Magnitude of a signed receipt, for sentences that already name the direction.
#let mag(key) = R(data, key).replace("-", "").replace("+", "")
#let sci(value) = {
  let (mantissa, exponent) = value.split("e")
  $#mantissa times 10^(#int(exponent))$
}

// Print the magnitude of a float with a fixed number of decimals.
#let fixed(x, digits) = {
  let unit = calc.pow(10, digits)
  let scaled = int(calc.round(calc.abs(x) * unit))
  let fraction = str(calc.rem(scaled, unit))
  str(calc.quo(scaled, unit)) + "." + "0" * (digits - fraction.len()) + fraction
}
#let whole(x) = str(int(calc.round(x)))
#let scientific(x) = {
  let exponent = int(calc.floor(calc.log(calc.abs(x))))
  $#fixed(x / calc.pow(10.0, exponent), 2) times 10^(#exponent)$
}

// Theorem and audit counts come from the Lean sources and must match the receipts.
#let count_lines(path, prefix) = read(path).matches(regex("(?m)^" + prefix)).len()
#let static_path = "../lean/FormalGenP10StaticCertificate.lean"
#let dynamic_path = "../lean/FormalGenP10DynCertificate.lean"
#let n_static = count_lines(static_path, "theorem ")
#let n_static_declared = count_lines(static_path, "#print axioms ")
#let n_static_upstream = count_lines(static_path, "#print axioms FormalGen\\.")
#let n_dynamic = count_lines(dynamic_path, "theorem ")
#let n_dynamic_declared = count_lines(dynamic_path, "#print axioms ")
#let n_dynamic_upstream = count_lines(dynamic_path, "#print axioms FormalGen\\.")
#let n_trivial = count_lines(dynamic_path, "theorem defined_.*: True := by")
#let n_library = count_lines("../lean/OptoFormalWave3/PresbyopiaStack.lean", "theorem ")
#let n_bridge = count_lines("../lean/Projects/P10.lean", "theorem ")
#let n_audited = count_lines("../lean/Projects/P10Audit.lean", "#print axioms ")
#assert.eq((str(n_static), str(n_static_declared)), (data.fg_static_theorems, data.fg_static_audited))
#assert.eq((str(n_dynamic), str(n_dynamic_declared)), (data.fg_dyn_theorems, data.fg_dyn_audited))
#assert.eq((n_static, n_static_declared, n_static_upstream), (28, 54, 8))
#assert.eq((n_dynamic, n_dynamic_declared, n_dynamic_upstream, n_trivial), (52, 97, 14, 7))
#assert.eq((n_library, n_bridge, n_audited), (9, 3, 12))
#assert.eq(str(n_library + n_bridge), data.custom_lean_count)
#assert.eq((n_audited, audit.axioms.len(), receipt.custom_lean_theorems), (audit.audited_count, n_audited, n_audited))
#assert(audit.passed and audit.axioms.values().all(list => list == ("propext", "Classical.choice", "Quot.sound")))
#let audit_source = read("../lean/Projects/P10Audit.lean")
#for name in audit.axioms.keys() { assert(audit_source.contains("#print axioms " + name)) }
// The namespace wrappers repeat the emitted theorems and contain no audit commands.
#assert.eq(count_lines("../lean/Projects/P10StaticCert.lean", "theorem "), n_static)
#assert.eq(count_lines("../lean/Projects/P10DynCert.lean", "theorem "), n_dynamic)
#assert.eq(count_lines("../lean/Projects/P10StaticCert.lean", "#print axioms "), 0)
#assert.eq(count_lines("../lean/Projects/P10DynCert.lean", "#print axioms "), 0)
#let digests = receipt.files_sha256
#assert.eq(data.formalgen_static.certificate_sha256, digests.at("lean/FormalGenP10StaticCertificate.lean"))
#assert.eq(data.formalgen_dyn.certificate_sha256, digests.at("lean/FormalGenP10DynCertificate.lean"))
#assert(data.formalgen_static.accepted and data.formalgen_dyn.accepted and receipt.vendor_clean)
#assert.eq(receipt.vendor_commit.slice(0, 8), data.vendor_commit_short)
#assert.eq(digests.at("paper/paper.pdf").slice(0, 8), "58d03f9e")
#assert.eq(digests.at("paper/paper.typ").slice(0, 8), "e31c8d3f")
#assert.eq(digests.at("evidence/results.json").slice(0, 8), "324d0db5")

// Every gate must pass, and each stored observation must lie inside its declared threshold.
#assert.eq((checks.checks.len(), checks.total_count, checks.passed_count, limits.len()), (22, 22, 22, 19))
#assert(checks.all_passed and receipt.all_passed)
#assert.eq((data.checks_passed, receipt.checks_passed), ("22/22", "22/22"))
#for (key, limit) in limits {
  let row = checks.checks.at(key)
  assert.eq(row.expected, limit)
  assert(row.passed)
  for (kind, bound) in limit {
    if kind == "must_be" { assert.eq(row.observed, bound) } else if kind.starts-with("max") {
      assert(row.observed <= bound)
    } else { assert(row.observed >= bound) }
  }
}
#assert.eq((review.initial_verdict, review.verdict, review.second_review_loop), ("BLOCKED", "APPROVED", false))
#assert.eq(review.blocking_findings_closed.len(), 5)
#assert.eq(review.post_fix_replay.receipt_sha256, receipt.workspace_receipt_sha256)

// Study inputs that the text states as plain numbers.
#assert.eq((expected.wavelength_nm, expected.mfcl_rc_mm, expected.mfcl_add_D, expected.monovision_add_D), (555.0, 1.2, 2.0, 1.75))
#assert.eq((expected.day_luminance_cd_m2, expected.dusk_luminance_cd_m2, expected.dusk_safety_eta_min), (400.0, 3.0, 0.25))
#let worker = read("../sim/p10_sandbox_worker.py")
#for line in (
  "D0_DAY_MM = 3.40", "D0_DUSK_MM = 5.20", "SCE_RHO_MM2 = 0.05", "I0_PROXY_TD = 15.0",
  "t_half_abs_min=10.0", "t_half_el_hr=1.50", "dose_scale_ec50=3.50", "D_min_mm=1.95", "ciliary_shift_max_D=0.50",
  "t_half_abs_min=8.0", "t_half_el_hr=3.40", "dose_scale_ec50=5.50", "D_min_mm=1.60", "ciliary_shift_max_D=0.00",
) { assert(worker.contains(line)) }

// Raw solver output at full precision. The rounded receipts must agree with it.
#let raw = data.sim.summary
#let pilo = data.sim.pk_trajectories.pilocarpine_1p25
#let ace = data.sim.pk_trajectories.aceclidine_1p75
#let wave = data.sim.wave_gci
#let ode_pilo = data.sim.ode_gci.pilocarpine_1p25
#let ode_ace = data.sim.ode_gci.aceclidine_1p75
#for (key, value, digits) in (
  ("cn_base_dist", raw.cn_base_dist_mtf15, 3), ("cn_ace_dist", raw.cn_ace_dist_mtf15, 3),
  ("cd_base_dist", raw.cd_base_dist_mtf15, 3), ("cd_ace_dist", raw.cd_ace_dist_mtf15, 3),
  ("mono_ace_dist", raw.mono_ace_dist_mtf15, 3), ("mono_ace_int", raw.mono_ace_interm_mtf15, 3),
  ("phase_disable_ratio", raw.phase_disable_ratio, 2), ("max_nyquist_cycles", raw.max_nyquist_cycles_per_cell, 3),
  ("wave_p", wave.gci.p_obs, 3), ("wave_gci_pct", wave.gci.gci_fine_pct, 3),
  ("wave_coarse_gci_pct", wave.coarse_64_128_256_gci.gci_fine_pct, 3),
  ("ode_ace_p", ode_ace.gci_A_aq_1h.p_obs, 2), ("ode_dusk_p", ode_ace.gci_dusk_loss_exp.p_obs, 2),
  ("ace_reopen_25_hr", ace.t_dusk_reopen_25pct_hr, 2), ("pilo_reopen_25_hr", pilo.t_dusk_reopen_25pct_hr, 2),
  ("ace_below_25_hr", ace.dusk_below_25pct_duration_hr, 2), ("pilo_below_25_hr", pilo.dusk_below_25pct_duration_hr, 2),
  ("ace_loss_peak_dusk_pct", 100 * (1 - ace.eta_peak_dusk), 1), ("pilo_loss_peak_dusk_pct", 100 * (1 - pilo.eta_peak_dusk), 1),
) { assert.eq(fixed(value, digits), R(data, key)) }
#assert.eq((mag("cn_ace_dist_chg_pct"), mag("cd_ace_dist_gain_pct"), mag("cn_asph_ace_chg_pct")), (raw.cn_ace_dist_change_pct, raw.cd_ace_dist_gain_pct, raw.cn_aspheric_ace_dist_change_pct).map(x => fixed(x, 1)))

// Closed forms that do not use the simulator.
#let hill(baseline, floor, u) = baseline - (baseline - floor) * u * u / (1 + u * u)
#let nadir_hours(absorb_min, eliminate_hr) = {
  let (ka, ke) = (calc.ln(2) / (absorb_min * 60), calc.ln(2) / (eliminate_hr * 3600))
  calc.ln(ka / ke) / (ka - ke) / 3600
}
#let (nadir_pilo, nadir_ace) = (nadir_hours(10.0, 1.5), nadir_hours(8.0, 3.4)).map(x => fixed(x, 3))
#assert.eq((nadir_pilo, nadir_ace), ("0.594", "0.648"))
// Smallest retention that the Hill map reaches on the FormalGen domain.
#let retention_low = calc.pow(hill(6.5, 1.4, 50.0) / 6.5, 2)
#assert.eq(fixed(retention_low, 4), "0.0465")
#let cone_k = 0.05 * calc.ln(10)
#let cone_diameter = 2 * calc.sqrt(-calc.ln(1 - 0.25 * (1 - calc.exp(-cone_k * 5.2 * 5.2 / 4))) / cone_k)
#assert(calc.abs(cone_diameter - ace.dusk_safe_sce_D_mm) < 1e-9)
#assert.eq((fixed(cone_diameter, 2), fixed(cone_diameter, 4)), (R(data, "dusk_safe_sce_D_mm"), "2.2465"))
#assert.eq(fixed(calc.log(0.25), 3), "0.602")

// Unified pupil formula for age 50, binocular viewing, and a circular 60 degree field (Watson and Yellott, 2012).
#let field_area = calc.pi * 30 * 30
#let predicted_pupil(luminance) = {
  let f = calc.pow(luminance * field_area / 846, 0.41)
  let base = 7.75 - 5.75 * f / (f + 2)
  base + (50 - 28.58) * (0.02132 - 0.009562 * base)
}
#let (predicted_day, predicted_dusk) = (predicted_pupil(400.0), predicted_pupil(3.0))
#assert.eq((whole(field_area), fixed(predicted_day, 2), fixed(predicted_dusk, 2)), ("2827", "2.48", "4.05"))
#let (pilo_alt, ace_alt) = (hill(predicted_dusk, 1.95, pilo.u_peak), hill(predicted_dusk, 1.60, ace.u_peak))
#assert(ace_alt < predicted_dusk / 2 and predicted_dusk / 2 < pilo_alt)
#assert.eq((fixed(pilo_alt, 2), fixed(ace_alt, 2), fixed(predicted_dusk / 2, 2)), ("2.21", "1.70", "2.02"))

// Exact MTF of a clear circular pupil at 15 cpd.
#let clear_mtf(diameter) = {
  let s = 15 / (diameter * 1e-3 / 555e-9 * calc.pi / 180)
  2 / calc.pi * (calc.acos(s).rad() - s * calc.sqrt(1 - s * s))
}
#let focus = data.sim.through_focus
#let at_distance(state, lens) = focus.at(state).modalities.at(lens).at(2)
#let (clear_day, clear_nadir) = (clear_mtf(3.4), clear_mtf(ace.D_peak_day_mm))
#let clear_offsets = (
  at_distance("day_baseline", "unaided").mtf15 / clear_day - 1,
  at_distance("day_ace_peak", "unaided").mtf15 / clear_nadir - 1,
).map(x => fixed(100 * x, 2))
#assert.eq((fixed(clear_day, 4), fixed(clear_nadir, 4)), ("0.8220", "0.6422"))
#assert.eq(clear_offsets, ("0.24", "0.24"))

// Index of the production grid, taken from the two coarser steps of the refined triplet.
#let gci_production = 125 * calc.abs((wave.gci.f3 - wave.gci.f2) / wave.gci.f2) / (calc.pow(2.0, wave.gci.p_obs) - 1)
#assert.eq(fixed(gci_production, 2), "0.60")
#assert(wave.gci.gci_fine_pct < 0.5 and gci_production > 0.5 and wave.coarse_64_128_256_gci.gci_fine_pct > 0.5)

// Without ciliary defocus, the center-near lens at vergence V mirrors the center-distance lens at 2 D - V.
#for state in ("day_baseline", "day_ace_peak", "dusk_baseline", "dusk_ace_peak") {
  let lenses = focus.at(state).modalities
  for i in range(13) { assert(calc.abs(lenses.cn_mfcl.at(i).mtf15 - lenses.cd_mfcl.at(12 - i).mtf15) < 1e-9) }
}
#let closed_ratios = data.sim.pupil_sweep.filter(row => row.D_mm <= 2.4).map(row => row.cd_dist_mtf15 / row.cn_dist_mtf15)
#let (ratio_low, ratio_high) = (calc.min(..closed_ratios), calc.max(..closed_ratios)).map(whole)
#assert.eq((ratio_low, ratio_high), ("9", "139"))
#let open_fraction = 1 - calc.pow(2.4 / 3.4, 2)
#let mono_drop = raw.mono_ace_dist_mtf15 - at_distance("day_baseline", "unaided").mtf15
#assert.eq((fixed(mono_drop, 3), whole(-100 * mono_drop / at_distance("day_baseline", "unaided").mtf15)), ("0.180", "22"))
#let centering = 1.2 - ace.D_peak_day_mm / 2
#assert.eq(fixed(centering, 2), "0.36")

#let repo = "https://github.com/hamiltoneyeinc/p10-presbyopia-pharmaco-stack"

#show: opto_paper.with(
  title: "The Miotic–Multifocal Paradox and Mesopic Illuminance Window in Presbyopia Pharmaco-Optical Co-Management",
  running_title: "Miotic–Multifocal Paradox and Mesopic Illuminance Window",
  subtitle: [Lean 4.12.0 Concentric-Aperture Analysis and Numerical PK/PD–Fourier Optics Modeling],
  authors: ("Christopher Hamilton, O.D.",),
  affiliations: ("Hamilton Eye, Brandon, Florida, USA",),
  orcid: "0009-0007-5367-8615",
  email: "christopherhamiltonresearch@gmail.com",
  date: "December 17, 2026 (v1.1.0; first released December 9, 2026)",
  doi: "10.5281/zenodo.25334309",
  concept_doi: "10.5281/zenodo.25052827",
  keywords: (
    "presbyopia",
    "aceclidine",
    "pilocarpine",
    "multifocal contact lens",
    "monovision",
    "miotic",
    "retinal illuminance",
    "Stiles-Crawford effect",
    "FormalGen",
    "Lean 4",
  ),
  abstract: [
    Topical miotics and multifocal contact lenses both treat presbyopia through the pupil. We ask how adding a miotic changes exposed lens zones and monochromatic contrast across center-near lenses, center-distance lenses, and monovision. Lean 4 proofs linked to FormalGen establish the zone-masking geometry for an ideal centered two-zone lens: once the pupil fits inside the central zone, a center-near lens loses its distance zone and a center-distance lens loses its near zone, leaving only the central power in the asymptotic coherent model. A simulation at 555 nm then couples two illustrative drug profiles to Fourier optics. At the modeled daytime aceclidine nadir (a #R(data, "ace_D_peak_day") mm pupil), distance contrast at 15 cycles per degree falls by #mag("cn_ace_dist_chg_pct")% with the center-near lens and rises by #mag("cd_ace_dist_gain_pct")% with the center-distance lens, whose near contrast falls to #R(data, "cd_ace_near2"). Monovision has no zone cutoff, yet its distance contrast falls from #R(data, "mono_base_dist") to #R(data, "mono_ace_dist"). In a dusk scenario with a 5.20 mm baseline pupil, peak aceclidine removes #R(data, "ace_loss_peak_dusk_pct")% of geometric retinal illuminance. Retention returns to an illustrative 25% benchmark at #R(data, "ace_reopen_25_hr") h, against #R(data, "pilo_reopen_25_hr") h for pilocarpine 1.25%. Baseline pupils and drug parameters are assumed inputs, not patient measurements; with a smaller formula-predicted dusk pupil, pilocarpine never crosses the benchmark. Clinical outcomes are unassessed, and this study sets no driving threshold or prescribing schedule.
  ],
)

= Introduction

Presbyopia is managed with simultaneous-image and monovision contact lenses @charman2014 and with topical miotics, which extend depth of field through the small-aperture effect @marcos1999 @charman2019. The U.S. Food and Drug Administration (FDA) approved pilocarpine hydrochloride 1.25% (VUITY, NDA 214028) in 2021 and updated its labeling in 2023 @fda2021 @fda2023. In July 2025 it approved aceclidine 1.44% free base, which equals 1.75% aceclidine hydrochloride (VIZZ, NDA 218585) @fda2025 @ozyol2025. Both labels include precautions for dim light and night driving @fda2023 @fda2025.

The GEMINI 1 trial of pilocarpine measured the proportion of participants who gained at least three lines of mesopic, high-contrast, binocular distance-corrected near acuity without losing more than five letters of distance acuity @waring2022. A pooled analysis of GEMINI 1 and 2 studied eyes after laser vision correction @lievens2024. We address a different, optical question. A pupil samples the zones of a multifocal contact lens (MFCL), and this dependence is well established @charman2014 @charman2019. Does a miotic therefore change distance and near optics uniformly across center-near (CN), center-distance (CD), and monovision corrections? And how do longer and shorter pupil constriction profiles change retinal illuminance at dusk?

We prove the zone geometry with unmodified upstream FormalGen @marom2026 and companion Lean 4.12.0 modules. We then couple two illustrative pharmacokinetic and pharmacodynamic (PK/PD) profiles to a Fourier-optics model of monochromatic contrast. @fig:zones previews the result. Below a 2.40 mm pupil, only the central zone of the ideal lens remains exposed, and the two multifocal designs respond in opposite directions.

#figure(
  image("figures/fig1_zone_masking.pdf", width: 100%),
  caption: [Opposite effects of one small pupil on two multifocal designs. (a) Lens zones at true scale, with a central zone of 2.40 mm diameter. The baseline pupil contains nearly equal areas of both zones. The modeled daytime aceclidine pupil contains the central zone only. (b) Modulation transfer function (MTF) at 15 cycles per degree (cpd) for a distant target. Below 2.40 mm the center-distance lens coincides with the unaided eye, and the center-near lens keeps little distance contrast. The same two multifocal curves also give near contrast at +2.00 D with the designs exchanged. No ciliary defocus is included.],
) <fig:zones>

= Formal Model

== FormalGen Compositions

*Static composition.* The first stage maps a baseline pupil diameter $D_0$, a floor diameter $D_"min" < D_0$, and a dimensionless drug input $u$ to a constricted diameter $D_m$ and a pupil radius $R_p$. It uses a Hill $E_"max"$ response with exponent 2. The second stage returns the geometric retention of retinal illuminance $eta$ and the fractional loss:

$ D_m = D_0 - (D_0 - D_"min") u^2 / (1 + u^2), quad R_p = D_m / 2, quad eta = (D_m / D_0)^2, quad L_"loss" = 1 - eta. $

The declared domain is $D_0 in [3.0, 6.5]$ mm, $D_"min" in [1.4, 2.4]$ mm, and $u in [0, 50]$, in SI units. Domain preservation proves $D_m in [1.4, 6.5]$ mm, $R_p in [0.70, 3.25]$ mm, $eta in [0.04, 1.00]$, and $L_"loss" in [0, 0.96]$. The closed form gives a smallest retention of about #fixed(retention_low, 4) in this domain, so the proved lower limit is slightly loose.

*Dynamic composition.* The two-compartment Bateman model describes a precorneal depot $A_"dep"$ and an aqueous exposure $A_"aq"$, both dimensionless and normalized to the initial depot:

$ (d A_"aq") / (d t) = k_a A_"dep" - k_e A_"aq", quad (d A_"dep") / (d t) = -k_a A_"dep", quad (A_"aq" (0), A_"dep" (0)) = (0, 1). $

The rates satisfy $k_a in [0.0005, 0.0030]$ s#super[−1], $k_e in [3 times 10^(-5), 3 times 10^(-4)]$ s#super[−1], and $k_a > k_e$. These limits correspond to absorption half-lives of about 3.85 to 23.10 min and elimination half-lives of about 0.642 to 6.418 h. The linear map

$ alpha(A_"aq", A_"dep") = (y_1, y_2) = (A_"dep", (k_a - k_e) A_"aq" + k_a A_"dep") $

sends the open box $(-0.1, 2.0)^2$ into $(-0.1, 2.0) times (-0.002, 0.015)$ (with $y_1$ dimensionless and $y_2$ in s#super[−1]). It also carries each trajectory, at any time when its state lies in the first box, to the decoupled modes $dot(y)_1 = -k_a y_1$ and $dot(y)_2 = -k_e y_2$. The artifact proves both statements. It does not prove that either box is invariant under the flow. The map is invertible on $RR^2$ when $k_a != k_e$, which is elementary algebra and not one of the theorems.

Unmodified upstream FormalGen (commit #std.raw(R(data, "vendor_commit_short")), Apache-2.0) accepts both compositions under Lean 4.12.0 with Mathlib. The static artifact contains #R(data, "fg_static_theorems") theorems and audits the axioms of #R(data, "fg_static_audited") declarations, #n_static_upstream of them from FormalGen's own library. The dynamic artifact contains #R(data, "fg_dyn_theorems") theorems and audits #R(data, "fg_dyn_audited") declarations, #n_dynamic_upstream from the library. Neither contains `sorry`, and both use only the standard axioms `propext`, `Classical.choice`, and `Quot.sound`. Among the dynamic theorems, #n_trivial definedness statements read only `True`, because the maps contain no division. The artifact also states the modal map twice and proves the two copies equal, which is a consistency check.

== Companion Theorems

The library module `OptoFormalWave3.PresbyopiaStack` proves #n_library theorems, and `Projects.P10` adds #n_bridge bridges to FormalGen's emitted `Candidate` maps. The file `Projects/P10Audit.lean` audits the axioms of all #R(data, "custom_lean_count") theorems, which @tbl:theorems states. The central closed form is

#[
  #set math.equation(numbering: "(1)")
  $ A_"aq" (t) = k_a / (k_a - k_e) (e^(-k_e t) - e^(-k_a t)). $ <eq:bateman>
]

#figure(
  table(
    columns: (2.75in, 1fr),
    align: left + top,
    toprule,
    table.header([*Lean theorem*], [*Proved statement*]),
    midrule,
    [`bateman_pk_exact_solution_ode`],
    [For $k_a != k_e$ and every real $t$, the derivative of @eq:bateman is $k_a e^(-k_a t) - k_e A_"aq" (t)$.],
    [`bateman_pk_pos_for_pos_time`],
    [If $0 < k_e < k_a$ and $t > 0$, then $A_"aq" (t) > 0$.],
    [`hill_pupil_bounds_and_antitone`],
    [If $D_"min" < D_0$ and $0 <= u_1 < u_2$, then $D_"min" < D(u_2) < D(u_1) <= D_0$.],
    [`retinal_illuminance_quadratic_loss`],
    [For $D_0 > 0$, halving the pupil gives $eta = 1\/4$, a loss of exactly 75%. For $0 < D_1 < D_2$, $eta$ is smaller at $D_1$.],
    [`dusk_illuminance_penalty_amplification`],
    [If $D_m > 0$ and $0 < D_"day" < D_"dusk"$, then $1 - (D_m\/D_"day")^2 < 1 - (D_m\/D_"dusk")^2$.],
    [`dusk_safety_reopening_threshold_iff`],
    [For $D_m, D_0 > 0$ and $eta_"min" >= 0$, $eta_"min" <= (D_m\/D_0)^2$ if and only if $D_0 sqrt(eta_"min") <= D_m$.],
    [`miotic_multifocal_zone_shutdown_paradox`],
    [If $R_p <= r_c$, then $f_"CN,dist" = 0$, $f_"CN,near" = 1$, $S_"CN,dist" = 0$, $f_"CD,near" = 0$, $f_"CD,dist" = 1$, and $S_"CD,dist" = 1$.],
    [`cn_vs_cd_opposite_pupil_monotonicity`],
    [If $0 < r_c <= R_1 < R_2$, constriction from $R_2$ to $R_1$ strictly lowers $f_"CN,dist"$ and strictly raises $f_"CD,dist"$. At $R_1$ the two sum to 1.],
    [`monovision_no_radial_zone_shutdown`],
    [The active-zone fraction of a single-vision lens is 1 for every $R_p > 0$. This holds by definition.],
    midrule,
    [`p10_fg_static_bridge_illuminance_and_bounds`],
    [On valid inputs, the emitted $D_m$ and $eta$ equal the library formulas, and $0.04 <= eta <= 1$.],
    [`p10_fg_static_bridge_cn_shutdown_trigger`],
    [If the emitted $R_p$ is at most $r_c$, then $f_"CN,dist" = S_"CN,dist" = f_"CD,near" = 0$ and $S_"CD,dist" = 1$.],
    [`p10_fg_dyn_bridge_bateman_conjugacy`],
    [On valid inputs, the emitted coordinates are $A_"dep"$ and $(k_a - k_e) A_"aq" + k_a A_"dep"$ and lie in the declared modal box.],
    bottomrule,
  ),
  caption: [Machine-checked theorems (Lean 4.12.0). The symbols $f$ and $S$ are the zone area fractions and asymptotic coherent intensities defined below. Names that begin with `p10` belong to `Projects.P10`, and all others belong to the library module. Every proof uses standard axioms only and contains no `sorry`. The words "safety" and "paradox" in the names are labels and not clinical claims.],
) <tbl:theorems>

The optics and kinetics behind these statements are classical. The contribution is their machine-checked composition. The bridges cover the static formulas, the zone cutoff, and the algebraic form of the modal map. No bridge links @eq:bateman to FormalGen's dynamic system, and the reopening, baseline, monotonicity, and monovision results are library theorems only.

== Zone Masking

Let a centered lens have a central zone of radius $r_c$ and one surrounding zone. The outer zone covers the fraction $f_"out" = max(0, 1 - (r_c \/ R_p)^2)$ of the pupil area. In the CN design the outer zone carries the distance correction, and in the CD design it carries the near add:

$ f_"CN,dist" = f_"out", quad f_"CN,near" = 1 - f_"out", quad f_"CD,dist" = 1 - f_"out", quad f_"CD,near" = f_"out". $

The theorems also use an asymptotic coherent intensity $S = f_"dist"^2$. It assumes uniform unit amplitude, normalization to the unobstructed coherent peak, and a defocused zone whose field integrates to zero. This limit is not the finite-defocus MTF computed below. For any pupil with $0 < R_p <= r_c$, the CN distance zone and the CD near zone both vanish, which gives the normalized distance values 0 and 1. The fraction and intensity definitions come from the module `OptoFormalWave2.MyopiaTolerance` of a companion study @hamilton2026.

The threshold equivalence converts an illuminance benchmark into a pupil diameter. We use $eta_"min" = 0.25$, an attenuation of 75% or about 0.602 log units. For the dusk baseline of 5.20 mm, retention meets the benchmark if and only if $D_m >= 2.60$ mm. A wider baseline always means a larger fractional loss at the same constricted diameter.

= Numerical Model

== Pupil Dynamics

We integrate the Bateman equations over 12 hours with a fourth-order Runge-Kutta (RK4) method in double precision with JAX. The Hill input is $u(t) = S A_"aq" (t)$, where $S$ maps exposure to the Hill scale. A ciliary term $C_"cil" (u) = C_"max" u^2 \/ (1 + u^2)$ adds defocus for pilocarpine only. @tbl:profiles lists the inputs and the resulting pupils. The parameters are phenomenological. They are not measurements of human ocular pharmacokinetics or validated estimates of clinical duration.

#figure(
  table(
    columns: (2.5fr, 1.2fr, 1.5fr),
    align: (left, center, center),
    toprule,
    table.header([*Quantity*], [*Pilocarpine 1.25%*], [*Aceclidine 1.75% HCl \ (1.44% free base)*]),
    midrule,
    [Absorption half-life (input)], [10 min], [8 min],
    [Elimination half-life (input)], [1.50 h], [3.40 h],
    [Hill scale $S$ (input)], [3.50], [5.50],
    [Pupil floor $D_"min"$ (input)], [1.95 mm], [1.60 mm],
    [Ciliary amplitude $C_"max"$ (input)], [+0.50 D], [0.00 D],
    midrule,
    [Time of smallest pupil, 75 s grid (closed form)], [#R(data, "pilo_t_peak_hr") h (#nadir_pilo h)], [#R(data, "ace_t_peak_hr") h (#nadir_ace h)],
    [Smallest pupil, day (3.40 mm baseline)], [#R(data, "pilo_D_peak_day") mm], [#R(data, "ace_D_peak_day") mm],
    [Smallest pupil, dusk (5.20 mm baseline)], [#R(data, "pilo_D_peak_dusk") mm], [#R(data, "ace_D_peak_dusk") mm],
    [Ciliary defocus at the smallest pupil], [+#R(data, "pilo_cil_peak") D], [#fixed(ace.ciliary_peak_D, 2) D],
    [Dusk pupil at 8 h], [#fixed(pilo.D_8h_dusk_mm, 2) mm], [#R(data, "ace_D_8h_dusk") mm],
    [Time with pupil at most 2.40 mm, day], [#R(data, "pilo_cn_shutdown_day_hr") h], [#R(data, "ace_cn_shutdown_day_hr") h],
    [Time with pupil at most 2.40 mm, dusk], [#fixed(pilo.cn_shutdown_duration_dusk_hr, 2) h], [#fixed(ace.cn_shutdown_duration_dusk_hr, 2) h],
    bottomrule,
  ),
  caption: [Assumed drug profiles (upper block) and modeled pupils after one dose (lower block). At or below 2.40 mm, the outer zone of the ideal step lens is completely hidden.],
) <tbl:profiles>

The baseline pupils are also inputs. They represent an observer with wide pupils, 3.40 mm at 400 cd/m² by day and 5.20 mm at 3 cd/m² at dusk. They were neither measured nor derived from the formula of #cite(<watson2012>, form: "prose"). For a binocular observer aged 50 years and a circular field of 60° (#whole(field_area) deg²), that formula predicts smaller pupils of about #fixed(predicted_day, 2) and #fixed(predicted_dusk, 2) mm. The first lies below the FormalGen limit of 3.0 mm.

The choice matters. At a dusk baseline of #fixed(predicted_dusk, 2) mm, the 25% benchmark corresponds to about #fixed(predicted_dusk / 2, 2) mm. The modeled pilocarpine pupil then reaches only #fixed(pilo_alt, 2) mm and never crosses it, while the aceclidine pupil reaches #fixed(ace_alt, 2) mm and still does.

== Wave-Optics Solver

A two-dimensional scalar Fourier model computes the optical MTF at 15 cpd and 555 nm for centered circular pupils. The lens has $r_c = 1.20$ mm and a near add $A_0 = +2.00$ D. For target vergence $V$, the optical path combines $W_"base" (r) = 1/2 (V - C_"cil") r^2$ with a lens term of

$ W_"lens" (r) = -1/2 A_0 (r^2 - r_c^2) $

in the near zone and zero in the distance zone, so the phase is continuous at the zone boundary. Monovision pairs a distance eye with an eye that carries +1.75 D, and we report the better eye at each vergence. This envelope is not a model of neural binocular summation.

Each pupil cell averages the field over a 4×4 midpoint grid. Production runs use $N =$ #R(data, "production_n_pupil") cells per axis and zero-padding by a factor of 4, which gives a 1024×1024 transform. The MTF is read from the two grid axes by linear interpolation. Without ciliary defocus, the CN lens at vergence $V$ has the same MTF as the CD lens at $A_0 - V$, because the two wavefronts are conjugate up to a constant.

== Numerical Checks

*Integration.* The largest RK4 error against the exact solution is about #sci(R(data, "ode_max_err")) at a step of 75 s and #sci(R(data, "ode_coarse_err")) at 300 s. @tbl:grid lists grid convergence indices (GCI) for a refinement ratio of 2, following #cite(<celik2008>, form: "prose"). The exposure at 1 h converges near fourth order. The 12-hour light-loss exposure combines RK4 with the trapezoidal rule, and its observed orders do not match either nominal order. Its small indices are therefore not proof of asymptotic convergence.

#figure(
  table(
    columns: (2.5fr, 1fr, 1fr, 1fr, 0.75fr, 1.15fr),
    align: (left, center, center, center, center, center),
    toprule,
    table.header([*Quantity*], [*Coarse*], [*Medium*], [*Fine*], [*Order $p$*], [*Fine GCI (%)*]),
    midrule,
    [$A_"aq"$ at 1 h, pilocarpine], ..(ode_pilo.gci_A_aq_1h.f3, ode_pilo.gci_A_aq_1h.f2, ode_pilo.gci_A_aq_1h.f1).map(x => fixed(x, 6)), fixed(ode_pilo.gci_A_aq_1h.p_obs, 2), scientific(ode_pilo.gci_A_aq_1h.gci_fine_pct),
    [$A_"aq"$ at 1 h, aceclidine], ..(ode_ace.gci_A_aq_1h.f3, ode_ace.gci_A_aq_1h.f2, ode_ace.gci_A_aq_1h.f1).map(x => fixed(x, 6)), R(data, "ode_ace_p"), sci(R(data, "ode_ace_gci_pct")),
    [Dusk light-loss exposure (h), pilocarpine], ..(ode_pilo.gci_dusk_loss_exp.f3, ode_pilo.gci_dusk_loss_exp.f2, ode_pilo.gci_dusk_loss_exp.f1).map(x => fixed(x, 4)), fixed(ode_pilo.gci_dusk_loss_exp.p_obs, 2), scientific(ode_pilo.gci_dusk_loss_exp.gci_fine_pct),
    [Dusk light-loss exposure (h), aceclidine], ..(ode_ace.gci_dusk_loss_exp.f3, ode_ace.gci_dusk_loss_exp.f2, ode_ace.gci_dusk_loss_exp.f1).map(x => fixed(x, 4)), R(data, "ode_dusk_p"), R(data, "ode_dusk_gci_pct"),
    midrule,
    [CN distance MTF, $N = 64, 128, 256$], fixed(wave.coarse_64_128_256_gci.f3, 5), R(data, "wave_f3"), R(data, "wave_f2"), fixed(wave.coarse_64_128_256_gci.p_obs, 3), R(data, "wave_coarse_gci_pct"),
    [CN distance MTF, $N = 128, 256, 512$], R(data, "wave_f3"), R(data, "wave_f2"), R(data, "wave_f1"), R(data, "wave_p"), R(data, "wave_gci_pct"),
    bottomrule,
  ),
  caption: [Three-level convergence at a refinement ratio of 2. Time steps are 300, 150, and 75 s. The optical rows use the center-near lens with a 3.40 mm pupil. The indices describe discretization error only and not the accuracy of the model.],
) <tbl:grid>

*Optical grid.* The refined triplet gives an index of #R(data, "wave_gci_pct")% at $N = 512$. The same triplet implies about #fixed(gci_production, 2)% at the production grid, and the coarser triplet gives #R(data, "wave_coarse_gci_pct")% there. The test covers one lens and one pupil. It does not bound the error of production sweeps, in particular where the MTF is close to zero.

*Conservation and sampling.* The largest Parseval residual is about #sci(R(data, "parseval_max")). The steepest phase slope in the reported sweeps is about #R(data, "max_nyquist_cycles") cycles per cell, below the sampling limit of 0.50. This checks aliasing and not the discretization of hard edges. Switching off the lens phase turns the CN lens into a clear pupil and raises its baseline MTF #R(data, "phase_disable_ratio")-fold.

*Exact reference.* For a clear pupil the incoherent MTF is known exactly. It is #fixed(clear_day, 4) at 3.40 mm and #fixed(clear_nadir, 4) at #fixed(ace.D_peak_day_mm, 3) mm, against simulated values of #R(data, "un_base_dist") and #R(data, "un_ace_dist"). Both simulated values are about #clear_offsets.at(0)% too high. An offset of this size is consistent with partly filled cells at the pupil edge, which lower the zero-frequency normalization.

= Results

== Daytime Contrast

@fig:focus and @tbl:mtf compare the corrections at 400 cd/m². At the aceclidine nadir the pupil is smaller than the central zone, and the two multifocal designs diverge. CN distance MTF falls from #R(data, "cn_base_dist") to #R(data, "cn_ace_dist"), a decrease of #mag("cn_ace_dist_chg_pct")%. CD distance MTF rises from #R(data, "cd_base_dist") to #R(data, "cd_ace_dist"), an increase of #mag("cd_ace_dist_gain_pct")%. The CD gain restores the unaided value for this pupil and does not exceed it. Its cost is near contrast at +2.00 D, which falls to #R(data, "cd_ace_near2").

#figure(
  image("figures/fig2_through_focus.pdf", width: 100%),
  caption: [Through-focus contrast by day, sampled every 0.25 D. (a) At baseline, both multifocal designs split contrast between distance (0 D) and near (+2.00 D). (b) With pilocarpine, the modeled ciliary defocus of +#R(data, "pilo_cil_peak") D also moves every peak toward near. (c) With aceclidine, each multifocal design keeps only the focus of its central zone. The center-distance lens coincides with the unaided eye in (b) and (c), and monovision coincides with both near 0 D.],
) <fig:focus>

#figure(
  table(
    columns: (2.35fr, 1fr, 1fr, 1.45fr, 1.45fr, 1fr),
    align: (left, center, center, center, center, center),
    toprule,
    table.header(
      [*Correction*],
      [*Baseline \ 0 D*],
      [*Pilocarpine \ 0 D*],
      [*Aceclidine \ 0 D*],
      [*Aceclidine \ +1.25 D*],
      [*Aceclidine \ +2.00 D*],
    ),
    midrule,
    [Unaided], R(data, "un_base_dist"), R(data, "pilo_un_cil_dist"), R(data, "un_ace_dist"), R(data, "un_ace_int"), R(data, "un_ace_near2"),
    [Center-near MFCL], R(data, "cn_base_dist"), R(data, "cn_pilo_dist"), [#R(data, "cn_ace_dist") (#signed(R(data, "cn_ace_dist_chg_pct"))%)], R(data, "cn_ace_int"), R(data, "cn_ace_near2"),
    [Center-distance MFCL], R(data, "cd_base_dist"), R(data, "cd_pilo_dist"), [#R(data, "cd_ace_dist") (#R(data, "cd_ace_dist_gain_pct")%)], R(data, "cd_ace_int"), R(data, "cd_ace_near2"),
    [Monovision, better eye], R(data, "mono_base_dist"), R(data, "mono_pilo_dist"), R(data, "mono_ace_dist"), [#R(data, "mono_ace_int") (#R(data, "mono_ace_int_gain"))], R(data, "mono_ace_near2"),
    midrule,
    [Smooth aspheric CN profile], R(data, "cn_asph_base_dist"), [not run], [#R(data, "cn_asph_ace_dist") (#signed(R(data, "cn_asph_ace_chg_pct"))%)], [not run], R(data, "cn_asph_ace_near2"),
    bottomrule,
  ),
  caption: [Modeled daytime MTF at 15 cpd for a 3.40 mm baseline pupil and at each drug's smallest pupil (#R(data, "pilo_D_peak_day") mm with +#R(data, "pilo_cil_peak") D of ciliary defocus, and #R(data, "ace_D_peak_day") mm with none). Parentheses give the change from baseline, in percent or in MTF units. Changes are computed from unrounded values.],
) <tbl:mtf>

The CD lens then has about #R(data, "cd_over_cn_ace_ratio") times the distance MTF of the CN lens, and about #R(data, "cd_over_cn_pilo_ratio") times at the pilocarpine nadir. These ratios divide by values close to zero and depend strongly on pupil size. Across the sampled pupils at or below 2.40 mm in @fig:zones(b), the ratio ranges from about #ratio_low to #ratio_high. The sign of the contrast is stable, but its size is not.

The finite-defocus results also differ from the asymptotic limit. With #fixed(100 * open_fraction, 1)% of the baseline pupil in the distance zone, the limit predicts an intensity of #fixed(open_fraction * open_fraction, 3), and the simulated peak intensity is #fixed(at_distance("day_baseline", "cn_mfcl").strehl, 3). At the aceclidine nadir the limit is 0, and the simulation gives #fixed(at_distance("day_ace_peak", "cn_mfcl").strehl, 3).

After one modeled dose, the daytime pupil stays at or below 2.40 mm for #R(data, "ace_cn_shutdown_day_hr") h with aceclidine and #R(data, "pilo_cn_shutdown_day_hr") h with pilocarpine. During that time, the ideal CN lens exposes only its near zone.

== Profile and Defocus Checks

*Smooth profile.* A sharp zone edge is an idealization. We therefore test one smoothly tapered CN power profile, $A(r) = A_0 \/ (1 + (r\/r_c)^4)$ with the same $A_0$ and $r_c$. The local vergence relation $W'_"lens" (r) = -r A(r)$ with $W_"lens" (0) = 0$ gives

$ W_"lens" (r) = -1/2 A_0 r_c^2 arctan(r^2 / r_c^2). $

Its distance MTF falls from #R(data, "cn_asph_base_dist") to #R(data, "cn_asph_ace_dist"), a decrease of #mag("cn_asph_ace_chg_pct")%, and its near MTF at +2.00 D is #R(data, "cn_asph_ace_near2"). The direction persists without a hard edge, but the size is smaller. One profile does not establish the result for commercial lenses.

*Monovision.* Single-vision lenses have no radial zone to lose. At the aceclidine nadir, the better-eye distance MTF still falls from #R(data, "mono_base_dist") to #R(data, "mono_ace_dist"), a diffraction loss of #fixed(mono_drop, 3) or about 22%. Contrast rises from #R(data, "mono_base_int") to #R(data, "mono_ace_int") at +1.25 D and reaches #R(data, "mono_ace_near2") at +2.00 D.

*Ciliary defocus.* Part of the pilocarpine effect is defocus and not pupil size. Setting the assumed +#R(data, "pilo_cil_peak") D to zero raises the unaided distance MTF at its nadir from #R(data, "pilo_un_cil_dist") to #R(data, "pilo_un_nocil_dist").

== Dusk Illuminance

Geometric retinal illuminance is $L pi D^2 \/ 4$ in trolands (Td), for luminance $L$ in cd/m² and diameter $D$ in mm. We also weight the pupil by a centered Stiles-Crawford effect of the first kind (SCE-I) @stiles1933, $w(r) = 10^(-rho r^2)$, with an assumed $rho = 0.05$ mm#super[−2] @charman2019. The effective area and the diameter at which it retains 25% of its baseline value are

$ A_"eff" (D) = pi / k (1 - e^(-k D^2 \/ 4)), quad k = rho ln 10, $

$ D_"SCE,25" = 2 sqrt((-ln[1 - 0.25 (1 - e^(-k D_0^2 \/ 4))]) / k) approx #fixed(cone_diameter, 4) "mm". $

Neither measure separates rod from cone detection, and we do not compute an SCE-weighted MTF. @fig:dusk shows both over 12 hours at 3 cd/m² and a 5.20 mm baseline, and @tbl:dusk gives the values.

#figure(
  image("figures/fig3_dusk_retention.pdf", width: 100%),
  caption: [Modeled dusk pupil and illuminance after one dose at 3 cd/m². (a) The pupil reopens past the geometric benchmark (2.60 mm, dashed) at #R(data, "pilo_reopen_25_hr") h with pilocarpine and #R(data, "ace_reopen_25_hr") h with aceclidine. It passes the cone-weighted benchmark (#R(data, "dusk_safe_sce_D_mm") mm, dotted) at #R(data, "ace_reopen_sce_25_hr") h with aceclidine, and pilocarpine never reaches that line. (b) Retained illuminance, with each measure relative to its own baseline. Colors match (a). The 25% line is an illustrative optical threshold and not a driving limit.],
) <fig:dusk>

#figure(
  table(
    columns: (2.55fr, 0.95fr, 1.1fr, 1.1fr, 1.3fr),
    align: (left, center, center, center, center),
    toprule,
    table.header([*Dusk quantity*], [*Baseline*], [*Pilocarpine*], [*Aceclidine*], [*Aceclidine − pilocarpine*]),
    midrule,
    [Smallest pupil (mm)], [5.20], R(data, "pilo_D_peak_dusk"), R(data, "ace_D_peak_dusk"), signed(R(data, "delta_D_peak_dusk")),
    [Geometric retention $eta$ (%)], [100.0], R(data, "pilo_eta_peak_dusk_pct"), R(data, "ace_eta_peak_dusk_pct"), [#signed(R(data, "delta_eta_peak_dusk_pp")) points],
    [Geometric illuminance (Td)], R(data, "dusk_td_base"), R(data, "pilo_td_peak_dusk"), R(data, "ace_td_peak_dusk"), signed(R(data, "delta_td_peak_dusk")),
    [Cone-weighted retention $eta_"SCE"$ (%)], [100.0], R(data, "pilo_eta_sce_peak_dusk_pct"), R(data, "ace_eta_sce_peak_dusk_pct"), [#signed(R(data, "delta_eta_sce_peak_dusk_pp")) points],
    [Cone-weighted illuminance (effective Td)], R(data, "dusk_td_sce_base"), R(data, "pilo_td_sce_peak_dusk"), R(data, "ace_td_sce_peak_dusk"), signed(R(data, "delta_td_sce_peak_dusk")),
    midrule,
    [Return to $eta = 0.25$ (h after dose)], [no crossing], R(data, "pilo_reopen_25_hr"), R(data, "ace_reopen_25_hr"), [+#R(data, "reopen_diff_hr")],
    [Time with $eta < 0.25$ (h)], [0.00], R(data, "pilo_below_25_hr"), R(data, "ace_below_25_hr"), [+#R(data, "below_diff_hr")],
    [Return to $eta_"SCE" = 0.25$ (h after dose)], [no crossing], [no crossing], R(data, "ace_reopen_sce_25_hr"), [not applicable],
    [Time with $eta_"SCE" < 0.25$ (h)], [0.00], R(data, "pilo_below_sce_25_hr"), R(data, "ace_below_sce_25_hr"), [+#R(data, "below_sce_diff_hr")],
    bottomrule,
  ),
  caption: [Modeled dusk values at 3 cd/m² with a 5.20 mm baseline pupil. The upper block holds at the smallest pupil. Cone-weighted values are relative to the cone-weighted baseline and assume $rho = 0.05$ mm#super[−2]. Differences are computed from unrounded values. Because pilocarpine never crosses $eta_"SCE" = 0.25$, no between-drug cone-weighted reopening difference exists; the preserved worker encodes no crossing as `0.0` and reports `reopen_sce_diff_hr = 4.83`, which equals the aceclidine time alone.],
) <tbl:dusk>

At the smallest pupil, aceclidine removes #R(data, "ace_loss_peak_dusk_pct")% of geometric illuminance (a drop of #fixed(ace.td_base_dusk - ace.td_peak_dusk, 2) Td) and #R(data, "ace_loss_sce_peak_dusk_pct")% of cone-weighted illuminance. Pilocarpine removes #R(data, "pilo_loss_peak_dusk_pct")% of geometric illuminance (#fixed(pilo.td_base_dusk - pilo.td_peak_dusk, 2) Td). Geometric retention stays below the benchmark for #R(data, "ace_below_25_hr") h with aceclidine and #R(data, "pilo_below_25_hr") h with pilocarpine, which is #R(data, "below_diff_hr") h longer. It also returns to the benchmark #R(data, "reopen_diff_hr") h later. At 8 h, the aceclidine pupil is #R(data, "ace_D_8h_dusk") mm and retains #R(data, "ace_eta_8h_dusk_pct")%.

Zone masking persists at dusk. At the aceclidine nadir, the optical distance MTF is #R(data, "dusk_ace_cd_dist_opt") for the CD lens and #R(data, "dusk_ace_cn_dist_opt") for the CN lens. These values describe optics only. We do not estimate perceived contrast in dim light.

= Scope and Limits

@tbl:scope separates what is proved, what is simulated, and what remains a clinical question.

#figure(
  table(
    columns: (1.35in, 1fr),
    align: left + top,
    toprule,
    table.header([*Evidence layer*], [*Scope and status in this study*]),
    midrule,
    [Mathematically proved \ (Lean 4.12.0)],
    [The derivative identity and positivity of the Bateman aqueous term, Hill constriction, quadratic geometric retention and its dependence on the baseline, the threshold equivalence, and complementary zone masking in the asymptotic coherent model. Three bridges cover the static formulas, the zone cutoff, and the modal map. The proofs do not validate physiological inputs or numerical optics.],
    [Numerically simulated \ (JAX PK/PD and 2D Fourier optics)],
    [RK4 error of about #sci(R(data, "ode_max_err")), the clear-pupil MTF within about #clear_offsets.at(0)%, a CN distance index of #R(data, "wave_gci_pct")% at $N = 512$ and about #fixed(gci_production, 2)% at the production grid, one smooth aspheric profile, and geometric and cone-weighted dusk durations for two assumed drug profiles.],
    [Clinical and \ psychophysical],
    [Not addressed. The study has no patients, no measured pupils, and no drug assays. It establishes neither a prescribing schedule nor a night-driving threshold. Follow each product's labeling for dim-light precautions and contact lens use.],
    bottomrule,
  ),
  caption: [Separation of proved geometry, numerical modeling, and clinical questions that this study does not answer.],
) <tbl:scope>

*Optical model.* The pupils are circular, centered, and monochromatic at 555 nm. The model omits ocular higher-order aberrations, chromatic blur, contact lens decentration, tear-film scatter, binocular summation, and neural adaptation to luminance.

*Centering.* Zone masking depends on alignment. The modeled #R(data, "ace_D_peak_day") mm pupil stays inside the 2.40 mm central zone only if the two centers are within about #fixed(centering, 2) mm of each other. A larger shift exposes part of the outer zone.

*Verified code.* The Lean theorems concern real numbers. The Python solver and the demonstration script are tested but not formally verified. The script evaluates the closed forms for one aceclidine profile at dusk, and its status labels are not clinical alerts.

*Unused output.* The worker also stores a luminance-scaled contrast proxy with an assumed constant of 15 Td (the receipt keys that end in `_eff`). It is not calibrated, and no result in this paper uses it.

*Gate history.* All #checks.total_count recorded checks pass. The file `evidence/expected.json` holds #limits.len() thresholds and labels them as frozen before the simulation, but the public record cannot confirm that order. Three further checks cover GCI validity, the smooth profile (a decrease of at least 50%), and phase sampling. An internal adversarial review first blocked the work on #review.blocking_findings_closed.len() issues. One was that the 64, 128, 256 triplet, which the worker's header still names, gave an optical index of #R(data, "wave_coarse_gci_pct")% and missed the 0.50% gate. The authoring pipeline then raised the production grid from 128 to #R(data, "production_n_pupil") cells, and the gate now uses the 128, 256, 512 triplet with an unchanged threshold. The study was replayed afterward. The review record gives a final verdict of approved and also states that no second review round took place.

= Conclusion and Discussion

A miotic and a multifocal lens are often discussed as two independent ways to gain depth of field. In this model they are not independent, because the drug chooses which part of the lens the eye uses. The relevant design number is the ratio of the constricted pupil to the central zone. When it falls below one, a multifocal lens becomes a single-vision lens for the power at its center.

This view separates two effects that a single acuity score would mix. One is geometric and depends on the design: the CN wearer is left with near power and the CD wearer with distance power. The other is diffraction and dimming, which no lens design avoids. Monovision escapes the first effect and not the second.

The dusk results show how much a duration depends on its baseline. The benchmark is relative, so a wide-pupil observer crosses it easily, and an observer with the predicted pupil may not cross it at all with the shorter profile. A single number of hours therefore cannot describe a population.

The predictions can be tested directly. We propose pupillometry at calibrated luminance before and after each drug, combined with through-focus contrast measurements on center-near and center-distance wearers and recorded lens centration. For a centered step-zone CN lens with a 2.40 mm, +2.00 D central zone, measuring distance contrast at 15 cpd far above the simulated nadir value of #R(data, "cn_ace_dist") at a #R(data, "ace_D_peak_day") mm pupil (failing to fall sharply from the 3.40 mm baseline of #R(data, "cn_base_dist")) would contradict the step-zone optical model. A test must specify pupil size and spatial frequency, because finite-frequency contrast is not strictly monotone across the cutoff: in our sweep, CN distance MTF at 15 cpd rises locally from 0.0162 at 2.60 mm to 0.0445 at 2.00 mm before dropping further. Such data could also replace the assumed drug parameters.

= Disclosures and Availability

*Financial disclosures.* The author has no financial interest in any pharmaceutical or contact lens manufacturer.

*Commercial disclosures.* The author is developing separate proprietary software for clinical co-management across multiple drugs and lens products. That software is not part of this release. The repository also describes commercial licensing in `LICENSE-COMMERCIAL.md`.

*Availability.* Proofs, axiom audits, simulation code, a demonstration script, and receipts are distributed under Apache-2.0 at #link(repo) (Zenodo DOI #doi_link("10.5281/zenodo.25334309")\; concept DOI #doi_link("10.5281/zenodo.25052827")). FormalGen is at #link("https://github.com/lamm-mit/FormalGen").

*Missing build inputs.* The public tree does not contain everything needed to rebuild the proofs or replay the full study. Rebuilding the proofs also requires a Lean project with Mathlib, FormalGen's `Static` and `Dyn` modules, and the imported module `OptoFormalWave2.MyopiaTolerance`. That module is public in the companion repository @hamilton2026, but the receipts here store no digest that ties the proofs to one version of it. The full replay also requires the replay script (`verify_p10.sh`), the FormalGen model files, and the sandbox runner. The simulation worker, `sim/p10_sandbox_worker.py`, runs on its own with JAX when it is given an output path. Its raw output is stored at full precision under the key `sim` in `evidence/results.json`.

*Reproduction.* The figures (Python 3 with `numpy`, `matplotlib`, and the Liberation Sans font) and this document (Typst 0.15.1) can be regenerated from the repository root:

```bash
python3 paper/make_figures.py
typst compile --root . --creation-timestamp 1797465600 paper/paper.typ paper/paper.pdf
```

The figure script first recomputes the pupil dynamics, the pupil sweep, the grid study, and the headline contrasts with NumPy. It stops if any of them disagrees with the raw output or if a rounded receipt disagrees with its raw value. It reads the through-focus curves from the receipts. The Parseval residual depends on the transform library and is checked only against its gate.

#set list(tight: true, spacing: 0.16em)
*Version history.* Version 1.1.0 revises the text and figures and leaves the proofs, study code, and receipts of v1.0.0 (#doi_link("10.5281/zenodo.25052828")) unchanged. It corrects or clarifies the following points in the v1.0.0 text:

- *Theorem names.* Version 1.0.0 named none of the #R(data, "custom_lean_count") companion theorems. @tbl:theorems now names all of them.
- *Reopening threshold.* Version 1.0.0 stated this equivalence for $D_m >= 0$. The Lean theorem assumes $D_m > 0$.
- *Bateman theorem.* Version 1.0.0 described a proof of the exact solution of the system. Lean proves the derivative identity of the aqueous term. The depot equation and the initial values follow directly from the definitions but are not stated as theorems.
- *Bridges.* Version 1.0.0 said that the bridges connect the companion statements to the static and dynamic maps. They cover the items listed above only. The source comment on the first bridge also claims a loss of at most 0.96, which the FormalGen artifact proves and the bridge does not state.
- *Dynamic artifact.* Version 1.0.0 did not state that the invertibility of the modal map is not machine-checked, that #n_trivial definedness theorems are trivial, or that the two compared routes are identical.
- *Monovision.* The theorem on the zero cutoff holds by definition of the active-zone fraction.
- *Clear-pupil offset.* Version 1.0.0 attributed the difference of about 0.002 from the exact MTF to averaging over radial frequency bins. The code does no radial averaging. The offset is the same #clear_offsets.at(0)% at both pupils, which matches the expected effect of partly filled edge cells.
- *Convergence.* The history of the optical gate is new in the text, as are the pilocarpine rows of @tbl:grid and the caution on the light-loss orders.
- *Contrast ratio.* Version 1.0.0 gave the ratio of about 24 without noting its dependence on pupil size.
- *Baseline pupils.* Comments in the worker attribute 3.40 and 5.20 mm to #cite(<watson2012>, form: "prose"). As v1.0.0 already said, they are scenario inputs. The aceclidine result at the predicted dusk pupil and the position of the predicted daytime pupil outside the FormalGen domain are new.
- *Cone-weighted reopening difference.* Because pilocarpine never crosses $eta_"SCE" = 0.25$, a between-drug reopening delay is undefined (@tbl:dusk). The preserved worker encodes no crossing as `0.0` and subtracts it from aceclidine's crossing time, yielding `reopen_sce_diff_hr = 4.83`, which the v1.0.0 README wrote as `+4.83 h`; `4.83 h` is the aceclidine time after dose alone.
- *Contrast proxy.* Version 1.0.0 did not mention the unused luminance-scaled output.
- *Availability.* Version 1.0.0 said that the materials were available by request and that no public archive existed. The released repository subset (proofs, simulation code, demo, and receipts) is public, while the missing rebuild inputs listed above are excluded.
- *Figures.* Three pure vector drawings (`paper/figures/*.pdf`) replace the duplicate raster copies in `paper/` (preserved verbatim in `evidence/`). @fig:zones(a), the baseline and pilocarpine panels of @fig:focus, and @fig:dusk(b) are new. @tbl:grid replaces the convergence plot.

The preserved `evidence/receipt.json` lists digests for three files that differ from the `SHA256SUMS` of the v1.0.0 release: the PDF (`58d03f9e...` against `f94f1e91...`), the manuscript source (`e31c8d3f...` against `ac8752b6...`), and `evidence/results.json` (`324d0db5...` against `3ed2d9fc...`). The release does not record the reason. The other #(digests.len() - 3) listed digests agree. The PubMed identifiers of v1.0.0 are retained in `paper/refs.yml`.
#assert.eq(digests.len(), 13)

#show bibliography: set text(size: 8.3pt)
#show bibliography: set par(leading: 0.44em, spacing: 0.22em)
#bibliography("refs.yml", style: "harvard-cite-them-right", title: [References])
