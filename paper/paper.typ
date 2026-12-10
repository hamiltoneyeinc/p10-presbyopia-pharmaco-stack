#import "opto_paper.typ": opto_paper, R

#let data = json("../evidence/results.json")

#show: opto_paper.with(
  title: "The Miotic–Multifocal Paradox and Mesopic Illuminance Window in Presbyopia Pharmaco-Optical Co-Management",
  header_title: "Miotic–Multifocal Paradox & Mesopic Illuminance Window",
  subtitle: "Lean 4.12.0 Concentric-Aperture Analysis and Numerical PK/PD–Fourier Optics Modeling",
  authors: ("Christopher Hamilton, O.D.",),
  affiliations: ("Hamilton Eye, Brandon, Florida, USA", "christopherhamiltonresearch@gmail.com"),
  date: "December 9, 2026",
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
    The U.S. FDA approved pilocarpine hydrochloride 1.25% (VUITY, NDA 214028) in 2021 and aceclidine 1.44% free base (1.75% aceclidine HCl; VIZZ, NDA 218585) in July 2025 for presbyopia. A practical optical question is whether adding a topical miotic changes distance and near image quality uniformly across common contact-lens corrections—center-near multifocal contact lenses (CN-MFCL), center-distance multifocal contact lenses (CD-MFCL), and monovision lenses. Building on established concentric-aperture optics and small-aperture depth-of-field theory (Marcos, Moreno & Navarro, 1999; Charman, 2014, 2019), we prove a complementary zone-masking theorem for ideal concentric lenses in unmodified upstream FormalGen (Lean 4.12.0 + Mathlib; Marom & Buehler, 2026) and companion Lean 4 modules, and separately simulate monochromatic finite-defocus optical contrast and modeled retinal illuminance using a float64 JAX two-compartment Bateman PK/PD and 2D scalar Fourier wave-optics solver. FormalGen checks both a dynamic forward linear modal intertwining of the two-compartment Bateman ocular PK ODE (#R(data, "fg_dyn_theorems") theorems, #R(data, "fg_dyn_audited") audited declarations) and a static Hill $E_"max"$ ($n = 2$) pupil-constriction and geometric retinal-illuminance composition over $D_0 in [3.0, 6.5]$ mm and $u in [0, 50]$ (#R(data, "fg_static_theorems") theorems, #R(data, "fg_static_audited") audited declarations). Companion Lean modules (#R(data, "custom_lean_count") audited theorems under standard axioms only) prove: (1) exact Bateman ODE solution and strict positivity for $t > 0$; (2) strict antitone Hill constriction, quadratic geometric retention $eta = (D_m / D_0)^2$, and fractional loss $1 - eta$; (3) *baseline dependence of fractional geometric loss*, showing wider baseline pupils suffer strictly larger fractional loss for the same constricted diameter; (4) exact *illuminance reopening threshold equivalence* $eta_"min" lt.eq (D_m / D_0)^2 <==> D_0 sqrt(eta_"min") lt.eq D_m$ ($D_0 > 0, D_m gt.eq 0, eta_"min" gt.eq 0$); (5) *complementary concentric-zone masking*, proving that for any positive centered pupil contained within the central zone ($0 < R_p lt.eq r_c$), the outer distance zone of a CN-MFCL and the outer near-add zone of a CD-MFCL each contribute zero geometric area (giving normalized distance-focus values $0$ and $1$ in the stated asymptotic coherent model, distinct from finite-defocus MTF); and (6) opposite open-ring monotonicity across $0 < r_c lt.eq R_1 < R_2$ and zero radial cutoff for monovision. In our float64 JAX solver (fine $Delta t = 75$ s Bateman RK4 exact error $4.80 times 10^(-7)$, 3-step $r = 2.0$ RK4 Celik GCI $5.02 times 10^(-6)%$ at $p =$ #R(data, "ode_ace_p") on aceclidine $A_"aq" (1" h")$\; discrete FFT Parseval residual $4.48 times 10^(-16)$\; worst reported pupil phase slope #R(data, "max_nyquist_cycles") cycles/cell $< 0.50$ at $N =$ #R(data, "production_n_pupil")\; $4 times 4$ cell-midpoint quadrature `128 → 256 → 512` baseline CN-MFCL GCI #R(data, "wave_gci_pct")% at $N = 512$ and ≈0.60% at the production grid $N = 256$), specifying wider-pupil scenario inputs of $3.40$ mm (daytime, $400$ cd/m#super[2]) and $5.20$ mm (dusk, $3$ cd/m#super[2]), the modeled daytime aceclidine nadir ($D =$ #R(data, "ace_D_peak_day") mm $< 2 r_c = 2.40$ mm) decreases CN-MFCL distance MTF(15 cpd) by $86.2%$ (#R(data, "cn_base_dist") $->$ #R(data, "cn_ace_dist")) while increasing CD-MFCL distance MTF(15 cpd) by $68.2%$ (#R(data, "cd_base_dist") $->$ #R(data, "cd_ace_dist"), about 24 times as large as CN-MFCL), and shifting the best-eye monovision envelope from #R(data, "mono_base_dist") to #R(data, "mono_ace_dist") at distance while lifting intermediate ($+1.25$ D) from #R(data, "mono_base_int") to #R(data, "mono_ace_int"). One smoothly tapered aspheric CN-MFCL profile also shows a $50.7%$ daytime distance-MTF decrease (#R(data, "cn_asph_base_dist") $->$ #R(data, "cn_asph_ace_dist")). Under the modeled dusk scenario ($3$ cd/m#super[2], $D_0 = 5.20$ mm), peak aceclidine ($D =$ #R(data, "ace_D_peak_dusk") mm) reduces geometric retinal illuminance by #R(data, "ace_loss_peak_dusk_pct")% (#R(data, "dusk_td_base") $->$ #R(data, "ace_td_peak_dusk") Td; illustrative cone-weighted Stiles–Crawford I loss #R(data, "ace_loss_sce_peak_dusk_pct")%, #R(data, "dusk_td_sce_base") $->$ #R(data, "ace_td_sce_peak_dusk") eff-Td). Geometric retention rises back to the modeled $eta = 0.25$ benchmark ($D = 2.60$ mm) at #R(data, "ace_reopen_25_hr") h for aceclidine versus #R(data, "pilo_reopen_25_hr") h for pilocarpine 1.25% (#R(data, "reopen_diff_hr") h later; duration with $eta < 0.25$ is #R(data, "ace_below_25_hr") h vs. #R(data, "pilo_below_25_hr") h, #R(data, "below_diff_hr") h longer). Percent changes, ratios, and time differences are computed from unrounded values prior to display rounding.
  ],
  epistemic_note: [
    Lean 4 proves algebraic ODE forward intertwining, Hill constriction bounds, quadratic geometric retention, threshold equivalence, and ideal concentric-aperture zone-masking laws (where asymptotic coherent Strehl is an area-weighted coherent model distinct from finite-defocus wave-optics MTF); Lean checks of the static and dynamic maps do not validate physiological inputs or numerical optics. The float64 JAX solver evaluates idealized monochromatic ($555$ nm) centered circular pupils without ocular higher-order aberrations, chromatic blur, contact lens decentration, tear-film scatter, or neural luminance adaptation. Baseline pupils of $3.40$ mm ($400$ cd/m#super[2]) and $5.20$ mm ($3$ cd/m#super[2]) are explicit scenario inputs—neither measured nor derived from Watson & Yellott (2012), whose age-50 binocular 60° field predictions are smaller (≈2.48 mm and ≈4.05 mm)—and the two-compartment Bateman PK parameters ($t_(1/2,"abs"), t_(1/2,"el"), S, D_"min"$) are phenomenological inputs defining illustrative drug profiles rather than human aqueous tap assays or validated clinical durations. The $eta = 0.25$ ($-0.60$ log-unit) benchmark is a model-defined optical threshold, not a night-driving clearance limit or clinical prescribing schedule.
  ],
)

= Introduction

Presbyopia management spans two widely studied modalities: *simultaneous-image and monovision contact lenses* (Charman, 2014) and *topical cholinergic miotics* that extend depth of field via the small-aperture effect (Marcos, Moreno & Navarro, 1999; Charman, 2019). Pilocarpine HCl 1.25% (VUITY, NDA 214028) was approved by the U.S. FDA in 2021 (updated labeling in 2023; FDA, 2021, 2023); the Phase 3 GEMINI 1 randomized trial assessed the proportion of participants achieving at least a 3-line gain in mesopic, high-contrast, binocular distance-corrected near visual acuity without losing more than 5 letters of distance acuity (Waring et al., 2022), and a pooled GEMINI 1 and 2 subgroup analysis evaluated post–laser-vision-correction eyes (Lievens et al., 2024). In July 2025, the FDA approved aceclidine ophthalmic solution 1.44% free base (equivalent to 1.75% aceclidine HCl; VIZZ, NDA 218585; FDA, 2025; Özyol, 2025). Both product labels include dim-light vision and night-driving precautions (FDA, 2023, 2025).

Pupil-dependent sampling of simultaneous-vision contact-lens zones and small-aperture depth-of-field behavior are well-established principles in visual optics (Charman, 2014, 2019). The practical question examined here is whether adding a topical miotic alters distance and near optics uniformly across center-near multifocal, center-distance multifocal, and monovision designs, and how longer- versus shorter-acting modeled pupil constriction profiles affect mesopic geometric and cone-weighted retinal illuminance.

We formalize a centered step-zone aperture model using unmodified upstream FormalGen (Marom & Buehler, 2026) and companion Lean 4.12.0 proofs, and couple it to two illustrative phenomenological Bateman PK/PD drug profiles in an independent float64 JAX 2D scalar Fourier wave-optics solver. Below the $2.40$ mm central-zone cutoff in the ideal step-zone design, only the central optical zone remains exposed: at the modeled daytime aceclidine nadir ($1.67$ mm), center-near distance MTF(15 cpd) decreases from #R(data, "cn_base_dist") to #R(data, "cn_ace_dist") ($86.2%$ drop) while center-distance distance MTF increases from #R(data, "cd_base_dist") to #R(data, "cd_ace_dist") ($68.2%$ gain), whereas monovision exhibits zero radial zone cutoff. These optical simulations characterize physical aperture-zone mechanics and do not establish clinical benefit or harm.

= Machine-Checked PK/PD & Concentric-Aperture Theorems (Lean 4.12.0 + FormalGen)

== Unmodified FormalGen Dynamic & Static Composition Proofs

We run both unmodified upstream FormalGen proof generators (Apache-2.0, no admitted proof obligations reported, standard Lean axioms `propext`, `Classical.choice`, `Quot.sound` only):

1. *Dynamic Aqueous PK Forward Intertwining (dynamic proof):* Models the two-compartment Bateman ocular PK ODE for dimensionless precorneal depot state $A_"dep"$ and dimensionless aqueous exposure proxy $A_"aq"$ (normalized to the initial depot):
   $ (d A_"aq") / (d t) = k_a A_"dep" - k_e A_"aq", quad (d A_"dep") / (d t) = -k_a A_"dep", $
   over rate constants $k_a in [0.0005, 0.0030]$ s#super[-1] ($t_(1/2,"abs") approx 3.85$–$23.10$ min), $k_e in [3 times 10^(-5), 3 times 10^(-4)]$ s#super[-1] ($t_(1/2,"el") approx 0.642$–$6.418$ h), with $k_a > k_e$ and open physical state box $"dom"_"phys" = (-0.1, 2.0)^2$ enclosing $(A_"aq" (0), A_"dep" (0)) = (0, 1)$. For $k_a != k_e$, the linear map $alpha(A_"aq", A_"dep") = (y_1, y_2) = (A_"dep", (k_a - k_e) A_"aq" + k_a A_"dep")$ (where $y_2$ has units of s#super[-1]) is invertible on $RR^2$; FormalGen checks that its restriction to $"dom"_"phys"$ maps inside $"dom"_"mod" = (-0.1, 2.0) times (-0.002, 0.015)$ and intertwines trajectories onto decoupled exponential modes $dot(y)_1 = -k_a y_1, dot(y)_2 = -k_e y_2$ (#R(data, "fg_dyn_theorems") theorems, #R(data, "fg_dyn_audited") audited declarations; box inclusion checks forward intertwining, not global forward invariance of the full box).
2. *Hill $E_"max"$ Pupil Constriction & Retinal Illuminance (static composition proof):* Composes two exact-SI (`m`, `1`) static maps over baseline pupil $D_0 in [3.0, 6.5]$ mm, floor $D_"min" in [1.4, 2.4]$ mm ($D_"min" < D_0$), and dimensionless Hill input $u in [0, 50]$ (in the numerical simulation, $u(t) = S A_"aq" (t)$ where $S$ maps normalized exposure to the Hill scale):
   - *Hill pupil map:* Computes Hill $n = 2$ constricted diameter $D_m = D_0 - (D_0 - D_"min") u^2 / (1 + u^2)$ and pupil radius $R_p = D_m / 2$, proving $D_m in [1.4, 6.5]$ mm and $R_p in [0.70, 3.25]$ mm across the full domain.
   - *Geometric illuminance map:* Computes geometric retinal illuminance retention $eta = (D_m / D_0)^2$ and fractional light loss $L_"loss" = 1 - eta$, proving $eta in [0.04, 1.00]$ and $L_"loss" in [0.00, 0.96]$ everywhere (#R(data, "fg_static_theorems") theorems, #R(data, "fg_static_audited") audited declarations).

== Companion Lean 4 Optical & PK/PD Proofs

Companion Lean 4.12.0 modules (9 domain theorems and 3 bridge theorems linking companion statements to the generated FormalGen maps; #R(data, "custom_lean_count") audited theorems under standard axioms only) prove six exact laws:

1. *Bateman ODE & Positivity:* Closed-form $A_"aq" (t) = (k_a / (k_a - k_e))(e^(-k_e t) - e^(-k_a t))$ satisfies the exact Bateman derivative identity for all $t in RR$ ($k_a != k_e$) and stays strictly positive for all $t > 0$ when $0 < k_e < k_a$.
2. *Hill Constriction Monotonicity:* For $D_"min" < D_0$ and $0 lt.eq u_1 < u_2$, $D_"min" < D(u_2) < D(u_1) lt.eq D_0$.
3. *Quadratic Geometric Retention & Baseline Dependence of Fractional Loss:* Halving pupil diameter reduces geometric retinal illuminance by exactly $75%$ ($eta = 1/4$, fractional loss $1 - eta = 3/4$). For the *same* constricted diameter $D_m > 0$, a wider baseline $D_"dusk" > D_"day" > 0$ strictly amplifies *fractional* geometric light loss relative to each baseline:
   $ 1 - (D_m / D_"day")^2 < 1 - (D_m / D_"dusk")^2. $
4. *Illuminance Reopening Threshold Equivalence:* For $D_0 > 0, D_m gt.eq 0$, and any retention benchmark $eta_"min" gt.eq 0$ (here $eta_"min" = 0.25$, a $75%$ geometric attenuation / $-0.602$ log-unit drop), retention meets the benchmark *if and only if*
   $ eta_"min" lt.eq (D_m / D_0)^2 <==> D_0 sqrt(eta_"min") lt.eq D_m. $
   For the scenario mesopic baseline $D_0 = 5.20$ mm, $eta gt.eq 0.25$ requires $D_m gt.eq 2.60$ mm.
5. *Complementary Concentric-Zone Masking:* Coupled directly to our verified concentric-aperture area-fraction library, let $f_"out" (r_c, R_p) = max(0, 1 - (r_c / R_p)^2)$ denote the outer-ring geometric area fraction, with center-near distance fraction $f_"CN,dist" = f_"out" (r_c, R_p)$, near fraction $f_"CN,near" = 1 - f_"out" (r_c, R_p)$, and complementary center-distance fractions $f_"CD,dist" = 1 - f_"out" (r_c, R_p)$, $f_"CD,near" = f_"out" (r_c, R_p)$. Under unit-amplitude uniform pupil illumination normalized to the unobstructed coherent peak, in the large-defocus asymptotic coherent limit where the defocused zone integrates to zero ($S_"coh,dist" = f_"dist"^2$):
   - For any positive centered pupil $0 < R_p lt.eq r_c$ in the ideal step-zone model, *simultaneously*:
     $ f_"CN,dist" = 0, quad S_"coh,CN,dist" = 0, quad f_"CD,near" = 0, quad S_"coh,CD,dist" = 1. $
   - For $0 < r_c lt.eq R_1 < R_2$, constriction from $R_2$ to $R_1$ strictly *decreases* $f_"CN,dist"$ and strictly *increases* $f_"CD,dist"$, with exact complementary sum $f_"CN,dist" + f_"CD,dist" = 1$.
6. *Monovision Zero Radial Cutoff & FormalGen Bridges:* Uniform single-vision monovision maintains active-zone fraction $1$ for every $R_p > 0$ (no radial cutoff), and three bridge theorems connect the companion statements to FormalGen's emitted static and dynamic maps.

= Independent Float64 JAX PK/PD & 2D Fourier Wave-Optics Modeling

== Phenomenological PK/PD Inputs, Sampling Checks & 3-Grid Celik Convergence

We integrate the two-compartment Bateman PK ODE via independent float64 JAX RK4 over $12$ hours ($Delta t = 300 -> 150 -> 75$ s, uniform $r = 2.0$) using phenomenological parameters defining two illustrative drug profiles (not measured human ocular PK parameters or validated estimates of clinical duration):

- *Modeled Pilocarpine 1.25% Profile:* $t_(1/2,"abs") = 10$ min, $t_(1/2,"el") = 1.50$ h, $S = 3.50$, $D_"min" = 1.95$ mm, plus a modeled ciliary defocus term $C_"cil" (u) = C_"max" u^2 / (1 + u^2)$ with amplitude $C_"max" = +0.50$ D entering the base pupil wavefront as $W_"base" (r) = 0.5 (V - C_"cil") r^2$, yielding daytime nadir $D =$ #R(data, "pilo_D_peak_day") mm and $+0.44$ D ciliary shift at $t =$ #R(data, "pilo_t_peak_hr") h on the $75$ s grid (closed-form nadir $0.594$ h).
- *Modeled Aceclidine 1.75% HCl / 1.44% Free-Base Profile:* $t_(1/2,"abs") = 8$ min, $t_(1/2,"el") = 3.40$ h, $S = 5.50$, $D_"min" = 1.60$ mm, with ciliary defocus amplitude set to $0.00$ D, yielding daytime nadir $D =$ #R(data, "ace_D_peak_day") mm at $t =$ #R(data, "ace_t_peak_hr") h on the $75$ s grid (closed-form nadir $0.648$ h) and dusk diameter #R(data, "ace_D_8h_dusk") mm at $8$ h.

*Scenario baseline pupils:* We specify baseline pupil diameters of $3.40$ mm (daytime, $400$ cd/m#super[2]) and $5.20$ mm (dusk, $3$ cd/m#super[2]) as explicit scenario inputs representing a wider-pupil presbyopic observer. Neither diameter was measured or derived from Watson & Yellott (2012): for a 50-year-old binocular observer viewing a $60 degree$ circular field ($2827$ deg#super[2]), Watson & Yellott (2012) predicts smaller pupils (≈2.48 mm at $400$ cd/m#super[2] and ≈4.05 mm at $3$ cd/m#super[2]); at a $4.05$ mm dusk baseline, the geometric $25%$ benchmark shifts proportionally to ≈2.02 mm, where the modeled pilocarpine profile ($2.21$ mm nadir) would no longer cross below $25%$.

Finite-defocus optical MTF is computed via an independent 2D scalar Fourier wave-optics propagator ($lambda = 555$ nm, pupil array zero-padded by a factor of $4$ per axis before FFT, continuous-phase concentric boundary at $r_c = 1.20$ mm [$2 r_c = 2.40$ mm], MFCL near add $+2.00$ D, monovision $+1.75$ D non-dominant eye evaluated via best-eye MTF envelope). Each pupil cell is averaged by $4 times 4$ cell-midpoint quadrature:

- *ODE Exact Agreement & 3-Step RK4 GCI:* Maximum float64 RK4 error against the exact Bateman solution is $4.80 times 10^(-7)$ at $Delta t = 75$ s ($1.60 times 10^(-4)$ at $300$ s). Uniform $r = 2.0$ Celik GCI (Celik et al., 2008) on aceclidine $A_"aq" (1" h")$ yields monotone $p_"obs" =$ #R(data, "ode_ace_p"), fine GCI $5.02 times 10^(-6)%$; trapezoidal integration of 12-h aceclidine geometric dusk light-loss exposure yields monotone $p_"obs" =$ #R(data, "ode_dusk_p"), fine GCI #R(data, "ode_dusk_gci_pct")%.
- *Wave-Optics Residuals, Phase Sampling & 3-Grid GCI:* Maximum discrete FFT Parseval residual across all evaluations is $4.48 times 10^(-16)$. For an unobstructed $3.40$ mm pupil at $555$ nm, the exact analytical incoherent MTF at $15$ cpd is $0.8220$ versus simulated #R(data, "un_base_dist") (difference $0.0020$ from discrete radial frequency-bin averaging; likewise $0.6422$ vs. #R(data, "un_ace_dist") at $1.674$ mm). For the baseline CN-MFCL distance MTF test, the `128 → 256 → 512` triplet yields monotone #R(data, "wave_f3") $->$ #R(data, "wave_f2") $->$ #R(data, "wave_f1") ($p_"obs" =$ #R(data, "wave_p")), giving a fine-grid Celik GCI of #R(data, "wave_gci_pct")% at $N = 512$ and a medium-grid estimate of ≈0.60% at $N = 256$ (#R(data, "wave_coarse_gci_pct")% on the `64 → 128 → 256` triplet). Reported production sweeps run at $N =$ #R(data, "production_n_pupil") ($1024 times 1024$ padded FFT); this convergence test does not establish a universal $0.50%$ bound for production sweeps across near-zero MTF states. The worst reported local pupil phase slope at $N = 256$ is #R(data, "max_nyquist_cycles") cycles/cell ($< 0.50$ sampling limit, which checks aliasing rather than hard-edge discretization error). Disabling the MFCL phase profile at baseline $3.40$ mm shifts CN-MFCL distance MTF by #R(data, "phase_disable_ratio")×.

#figure(
  image("../evidence/fig1_p10_paradox_throughfocus_and_pupil.png", width: 95%),
  caption: [(A) Modeled daytime ($400$ cd/m#super[2]) through-focus monochromatic optical MTF at 15 cpd ($N =$ #R(data, "production_n_pupil")) at the aceclidine nadir ($D =$ #R(data, "ace_D_peak_day") mm $< 2 r_c = 2.40$ mm). CN-MFCL distance MTF decreases by $86.2%$ (#R(data, "cn_base_dist") $->$ #R(data, "cn_ace_dist")) while CD-MFCL distance MTF increases by $68.2%$ (#R(data, "cd_base_dist") $->$ #R(data, "cd_ace_dist")) with near $+2.0$ D MTF at #R(data, "cd_ace_near2"). Best-eye monovision envelope shifts from #R(data, "mono_base_dist") to #R(data, "mono_ace_dist") at distance and lifts intermediate ($+1.25$ D) to #R(data, "mono_ace_int"). (B) Pupil-diameter sweep ($1.4$–$5.2$ mm) showing complementary focal assignments under phase conjugation for matched pupils and paired defocus values $V in {0, +2.0}$ D at zero ciliary shift.],
)

== Quantitative Optical Contrasts & Smooth-Aspheric Profile Check

Table 1 summarizes modeled daytime monochromatic MTF(15 cpd) ($N =$ #R(data, "production_n_pupil")) at baseline ($3.40$ mm), pilocarpine nadir (#R(data, "pilo_D_peak_day") mm with $+0.44$ D ciliary defocus), and aceclidine nadir (#R(data, "ace_D_peak_day") mm, $0.00$ D ciliary defocus).

#figure(
  table(
    columns: (27%, 12%, 12%, 17%, 18%, 14%),
    inset: 4.3pt,
    align: (left, center, center, center, center, center),
    stroke: 0.4pt + luma(170),
    fill: (x, y) => if y == 0 { rgb("#e9eff5") } else { none },
    [*Modality*], [*Base Dist (0 D)*], [*Pilo Dist (0 D)*], [*Ace Dist (0 D)*], [*Ace Interm (+1.25 D)*], [*Ace Near (+2.0 D)*],
    [Unaided Presbyope], [#R(data, "un_base_dist")], [#R(data, "pilo_un_cil_dist")], [#R(data, "un_ace_dist")], [#R(data, "un_ace_int")], [#R(data, "un_ace_near2")],
    [Center-Near MFCL (+2.0 D)], [#R(data, "cn_base_dist")], [#R(data, "cn_pilo_dist")], [#R(data, "cn_ace_dist") (#R(data, "cn_ace_dist_chg_pct")%)], [#R(data, "cn_ace_int")], [#R(data, "cn_ace_near2")],
    [Center-Distance MFCL (+2.0 D)], [#R(data, "cd_base_dist")], [#R(data, "cd_pilo_dist")], [#R(data, "cd_ace_dist") (#R(data, "cd_ace_dist_gain_pct")%)], [#R(data, "cd_ace_int")], [#R(data, "cd_ace_near2")],
    [Monovision Envelope (0 / +1.75 D)], [#R(data, "mono_base_dist")], [#R(data, "mono_pilo_dist")], [#R(data, "mono_ace_dist")], [#R(data, "mono_ace_int") (#R(data, "mono_ace_int_gain"))], [#R(data, "mono_ace_near2")],
  ),
  caption: [Modeled daytime ($400$ cd/m#super[2], $D_0 = 3.40$ mm) monochromatic 2D Fourier optical MTF(15 cpd) ($N =$ #R(data, "production_n_pupil")). Percent changes and ratios in prose were computed from unrounded values prior to display rounding.],
)

Three modeled optical contrasts emerge:

1. *Opposite-Sign MFCL Divergence:* At the modeled daytime aceclidine nadir (#R(data, "ace_D_peak_day") mm $< 2.40$ mm), CN-MFCL distance MTF(15 cpd) decreases by $86.2%$ (#R(data, "cn_base_dist") $->$ #R(data, "cn_ace_dist"))—exposing only the central $+2.00$ D near zone for #R(data, "ace_cn_shutdown_day_hr") h after one modeled dose (versus #R(data, "pilo_cn_shutdown_day_hr") h for pilocarpine)—whereas CD-MFCL distance MTF(15 cpd) increases by $68.2%$ (#R(data, "cd_base_dist") $->$ #R(data, "cd_ace_dist"), about 24 times as large as CN-MFCL under both modeled drugs), while CD-MFCL near $+2.0$ D MTF drops to #R(data, "cd_ace_near2").
2. *Smooth-Aspheric Center-Near Profile Check:* Evaluating one smoothly tapered $C^infinity$ center-near profile $A(r) = A_0 / (1 + (r / r_c)^4)$ with $A_0 = +2.00$ D, $r_c = 1.20$ mm, and local ray-vergence wavefront $W'_"lens" (r) = -r A(r)$, $W_"lens" (0) = 0$ giving $W_"lens" (r) = -0.5 A_0 r_c^2 arctan(r^2 / r_c^2)$ shows a $50.7%$ daytime distance-MTF decrease (#R(data, "cn_asph_base_dist") $->$ #R(data, "cn_asph_ace_dist"), near $+2.0$ D MTF #R(data, "cn_asph_ace_near2")) in this smooth center-near profile.
3. *Best-Eye Monovision Envelope & Ciliary-Defocus Sensitivity:* Monovision has no radial zone cutoff; at the modeled aceclidine nadir, the best-eye envelope changes from #R(data, "mono_base_dist") to #R(data, "mono_ace_dist") at distance (a $0.180$ or ≈22% diffraction decrease from the smaller pupil), increases from #R(data, "mono_base_int") to #R(data, "mono_ace_int") at $+1.25$ D intermediate, and reaches #R(data, "mono_ace_near2") at $+2.00$ D near (this best-eye envelope is not a neural binocular summation model). Setting pilocarpine's assumed $+0.44$ D ciliary defocus term to zero raises unaided nadir distance MTF from #R(data, "pilo_un_cil_dist") to #R(data, "pilo_un_nocil_dist"), isolating the optical effect of removing that defocus term in this simulation.

== Mesopic Illuminance Window: Geometric vs. Cone-Weighted SCE-I Estimates

Geometric retinal illuminance is $L pi D^2 / 4$ in photopic Trolands for luminance $L$ in cd/m#super[2] and pupil diameter $D$ in mm, giving geometric retention $eta = (D_m / D_0)^2$. Separately, for an illustrative centered Stiles–Crawford effect of the first kind (SCE-I; Stiles & Crawford, 1933) cone-directionality model $w(r) = 10^(-rho r^2)$ with assumed $rho = 0.05$ mm#super[-2] (Charman, 2019), effective area is $A_"eff" (D) = (pi / k)(1 - e^(-k D^2 / 4))$ where $k = rho ln 10$. Setting $(A_"eff" (D)) / (A_"eff" (D_0)) = 0.25$ gives:
$ D_"SCE,25" = 2 sqrt((-ln[1 - 0.25(1 - e^(-k D_0^2 / 4))]) / k) approx 2.2465" mm" $
(shown as #R(data, "dusk_safe_sce_D_mm") mm in Table 2 and Figure 2A). Neither calculation partitions rod versus cone psychophysical detection or produces an SCE-weighted MTF.

#figure(
  table(
    columns: (31%, 11%, 14%, 17%, 13%, 14%),
    inset: 4.1pt,
    align: (left, center, center, center, center, center),
    stroke: 0.4pt + luma(170),
    fill: (x, y) => if y == 0 { rgb("#e9eff5") } else { none },
    [*Modeled Dusk Metric ($3$ cd/m#super[2], $D_0 = 5.20$ mm)*], [*Baseline*], [*Pilocarpine 1.25%*], [*Aceclidine 1.75% HCl*], [*Delta (Ace $-$ Pilo)*], [*Notes*],
    [Pupil diameter at peak miosis (mm)], [5.20], [#R(data, "pilo_D_peak_dusk")], [#R(data, "ace_D_peak_dusk")], [#R(data, "delta_D_peak_dusk") mm], [PK & Hill response],
    [Geometric retention $eta$ (%)], [100.0%], [#R(data, "pilo_eta_peak_dusk_pct")%], [#R(data, "ace_eta_peak_dusk_pct")% (-#R(data, "ace_loss_peak_dusk_pct")%)], [#R(data, "delta_eta_peak_dusk_pp") pp], [Quadratic $(D / D_0)^2$],
    [Geometric Trolands (Td)], [#R(data, "dusk_td_base")], [#R(data, "pilo_td_peak_dusk")], [#R(data, "ace_td_peak_dusk")], [#R(data, "delta_td_peak_dusk") Td], [Drops 50.67 / 56.51 Td],
    [SCE-I cone retention $eta_"SCE"$ (%)], [100.0%], [#R(data, "pilo_eta_sce_peak_dusk_pct")%], [#R(data, "ace_eta_sce_peak_dusk_pct")% (-#R(data, "ace_loss_sce_peak_dusk_pct")%)], [#R(data, "delta_eta_sce_peak_dusk_pp") pp], [Assumed $rho = 0.05$ mm#super[-2]],
    [SCE-I effective Trolands (eff-Td)], [#R(data, "dusk_td_sce_base")], [#R(data, "pilo_td_sce_peak_dusk")], [#R(data, "ace_td_sce_peak_dusk")], [#R(data, "delta_td_sce_peak_dusk") eff-Td], [Rel. to SCE baseline],
    [Reopening $eta gt.eq 0.25$ ($D gt.eq 2.60$ mm)], [No crossing], [#R(data, "pilo_reopen_25_hr") h], [#R(data, "ace_reopen_25_hr") h], [+#R(data, "reopen_diff_hr") h], [Reopening crossing],
    [Time with $eta < 0.25$ (h)], [0.00 h], [#R(data, "pilo_below_25_hr") h], [#R(data, "ace_below_25_hr") h], [+#R(data, "below_diff_hr") h], [Duration below 0.25],
    [Reopening $eta_"SCE" gt.eq 0.25$ ($D gt.eq 2.25$ mm)], [No crossing], [No crossing], [#R(data, "ace_reopen_sce_25_hr") h], [Not applicable], [Cone crossing],
    [Time with $eta_"SCE" < 0.25$ (h)], [0.00 h], [0.00 h], [#R(data, "ace_below_sce_25_hr") h], [+#R(data, "below_sce_diff_hr") h], [Cone duration],
  ),
  caption: [Modeled mesopic dusk ($3$ cd/m#super[2], scenario $D_0 = 5.20$ mm) geometric and illustrative SCE-I cone-weighted illuminance metrics ($D_"SCE,25" approx 2.2465$ mm, displayed as $2.25$ mm). Differences were computed from unrounded values prior to rounding.],
)

Under the modeled dusk scenario, peak aceclidine reduces cone-weighted SCE-I flux by #R(data, "ace_loss_sce_peak_dusk_pct")% relative to the SCE-I baseline (#R(data, "ace_loss_peak_dusk_pct")% geometric loss). Geometric retention stays below $eta < 0.25$ for #R(data, "ace_below_25_hr") h (rising back to $0.25$ at #R(data, "ace_reopen_25_hr") h post-dose), versus #R(data, "pilo_below_25_hr") h for pilocarpine (rising back to $0.25$ at #R(data, "pilo_reopen_25_hr") h)—#R(data, "below_diff_hr") h longer below the benchmark and #R(data, "reopen_diff_hr") h later to reopen. Under SCE-I cone weighting, aceclidine remains below $eta_"SCE" < 0.25$ for #R(data, "ace_below_sce_25_hr") h (reopening at #R(data, "ace_reopen_sce_25_hr") h), whereas pilocarpine never drops below $eta_"SCE" = 0.25$. At the modeled aceclidine dusk nadir, purely optical distance MTF(15 cpd) is #R(data, "dusk_ace_cd_dist_opt") for CD-MFCL and #R(data, "dusk_ace_cn_dist_opt") for CN-MFCL; the simulation does not estimate perceived contrast under dim illumination.

#figure(
  image("../evidence/fig2_p10_pkpd_dusk_safety_and_gci.png", width: 95%),
  caption: [(A) 12-hour modeled dusk ($3$ cd/m#super[2], scenario $D_0 = 5.20$ mm) Bateman PK/PD pupil diameter plotted against geometric illuminance retention $eta = (D / D_0)^2$ ($eta = 25%$ at $D = 2.60$ mm) and the illustrative SCE-I cone-weighted line at $D_"SCE,25" approx 2.2465$ mm (note $2.25$ mm corresponds to $25%$ on the separate SCE-I scale, not on the geometric right axis). Aceclidine's geometric retention rises back to $0.25$ at #R(data, "ace_reopen_25_hr") h (duration below threshold #R(data, "ace_below_25_hr") h) vs. #R(data, "pilo_reopen_25_hr") h (#R(data, "pilo_below_25_hr") h) for pilocarpine. (B) Uniform $r = 2.0$ 3-grid Celik convergence for aceclidine Bateman RK4 $A_"aq" (1" h")$ ($p =$ #R(data, "ode_ace_p")) and $4 times 4$ cell-midpoint quadrature baseline CN-MFCL MTF (`128 → 256 → 512`, $p =$ #R(data, "wave_p"), fine GCI #R(data, "wave_gci_pct")% at $N = 512$, ≈0.60% at production $N = 256$).],
)

= Verification Scope, Limitations, and Disclosures

#figure(
  table(
    columns: (25%, 75%),
    inset: 4.5pt,
    stroke: 0.4pt + luma(170),
    fill: (x, y) => if y == 0 { rgb("#e9eff5") } else { none },
    [*Epistemic Layer*], [*Scope & Verification Status in This Study*],
    [Mathematically Proved (Lean 4.12.0)], [Exact Bateman ODE solution and positivity, Hill constriction monotonicity, quadratic geometric retention and baseline dependence of fractional loss, $eta_"min"$ reopening threshold equivalence, complementary concentric-zone masking for $0 < R_p lt.eq r_c$ (asymptotic coherent model), and monovision zero radial cutoff, linked via three bridge theorems to FormalGen's static and dynamic proof artifacts (standard axioms only; does not validate physiological inputs or numerical optics).],
    [Numerical Modeling (JAX PK/PD + 2D FFT)], [Float64 Bateman RK4 exact residual ($4.80 times 10^(-7)$) and aceclidine 3-step GCI ($p =$ #R(data, "ode_ace_p")); discrete FFT Parseval residual ($4.48 times 10^(-16)$), analytical diffraction MTF check ($0.8220$ vs. $0.824$), $N = 256$ worst phase slope (#R(data, "max_nyquist_cycles") cycles/cell $< 0.50$), `128 → 256 → 512` CN-MFCL GCI (#R(data, "wave_gci_pct")% at $N = 512$, ≈0.60% at production $N = 256$), one smooth-aspheric profile ($50.7%$ drop), and geometric plus illustrative SCE-I dusk durations.],
    [Clinical & Psychophysical Boundaries], [Idealized monochromatic ($555$ nm) centered pupils omit higher-order aberrations, chromatic blur, contact lens decentration, tear-film scatter, binocular summation, and neural adaptation. Baseline pupils (3.40 and 5.20 mm) are explicit scenario inputs (not Watson–Yellott predictions), PK parameters are phenomenological inputs rather than human aqueous assays, and $eta = 0.25$ is an illustrative optical threshold. The model does not establish a prescribing schedule or night-driving threshold; follow each product's labeling for dim-light precautions and contact-lens use.],
  ),
  caption: [Explicit separation of formally proved concentric-aperture/PK mathematics, numerical modeling, and clinical boundaries.],
)

== Reproducibility, Licensing, and Disclosures

All Lean 4.12.0 companion proofs, the author-supplied FormalGen map specifications and generated proof artifacts (built on unmodified upstream FormalGen under Apache-2.0; Marom & Buehler, 2026), the Bateman PK/PD and 2D Fourier simulation scripts, and raw numerical tables are currently available by request (Apache-2.0); a versioned public archive has not yet been posted. *Commercial and financial disclosures:* The author is developing separate proprietary multi-drug, multi-SKU clinical co-management software outside this open-research preprint. The author has no financial interest in any pharmaceutical or contact lens manufacturer.

= References

#set text(size: 8.4pt)
#set par(leading: 0.42em)

1. Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008). Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. _Journal of Fluids Engineering_, 130(7), 078001. DOI: `10.1115/1.2960953`.
2. Charman, W. N. (2014). Developments in the correction of presbyopia I: spectacle and contact lenses. _Ophthalmic and Physiological Optics_, 34(1), 8–29. DOI: `10.1111/opo.12091`, PMID: `24205890`.
3. Charman, W. N. (2019). Pinholes and presbyopia: solution or sideshow? _Ophthalmic and Physiological Optics_, 39(1), 1–10. DOI: `10.1111/opo.12594`, PMID: `30628739`.
4. Lievens, C. W., Hom, M. M., McLaurin, E. B., Yuan, J., Safyan, E., & Liu, H. (2024). Pilocarpine HCl 1.25% for treatment of presbyopia after laser vision correction: pooled analysis of two phase 3 randomized trials (GEMINI 1 and 2). _Journal of Cataract & Refractive Surgery_, 50(1), 57–63. DOI: `10.1097/j.jcrs.0000000000001313`, PMID: `37702453`.
5. Marcos, S., Moreno, E., & Navarro, R. (1999). The depth-of-field of the human eye from objective and subjective measurements. _Vision Research_, 39(12), 2039–2049. DOI: `10.1016/s0042-6989(98)00317-4`, PMID: `10343788`.
6. Marom, L., & Buehler, M. J. (2026). FormalGen: Agentic formalization and verification of physical mechanisms for compositional design. _arXiv:2611.41809_, `https://github.com/lamm-mit/FormalGen` (Apache-2.0).
7. Özyol, P. (2025). Pharmacological pinhole in presbyopia treatment: a brief history from pilocarpine to aceclidine. _Turkish Journal of Ophthalmology_, 55(6), 350–351. DOI: `10.4274/tjo.galenos.2025.36524`.
8. Stiles, W. S., & Crawford, B. H. (1933). The luminous efficiency of rays entering the eye pupil at different points. _Proceedings of the Royal Society of London. Series B_, 112(778), 428–450. DOI: `10.1098/rspb.1933.0020`.
9. U.S. Food and Drug Administration. (2021). _VUITY (pilocarpine hydrochloride ophthalmic solution) 1.25% Prescribing Information_ (Original Approval), NDA 214028. Drugs\@FDA.
10. U.S. Food and Drug Administration. (2023). _VUITY (pilocarpine hydrochloride ophthalmic solution) 1.25% Prescribing Information_ (Supplement S-002 Revision), NDA 214028. Drugs\@FDA.
11. U.S. Food and Drug Administration. (2025). _VIZZ (aceclidine ophthalmic solution) 1.44% Prescribing Information_, NDA 218585. Drugs\@FDA.
12. Waring, G. O. IV, Price, F. W. Jr, Wirta, D., McCabe, C., Moshirfar, M., Guo, Q., Gore, A., Liu, H., Safyan, E., & Robinson, M. R. (2022). Safety and efficacy of AGN-190584 in individuals with presbyopia: the GEMINI 1 phase 3 randomized clinical trial. _JAMA Ophthalmology_, 140(4), 363–371. DOI: `10.1001/jamaophthalmol.2022.0059`, PMID: `35238902`.
13. Watson, A. B., & Yellott, J. I. (2012). A unified formula for light-adapted pupil size. _Journal of Vision_, 12(10), 12:1–16. DOI: `10.1167/12.10.12`, PMID: `23012448`.
