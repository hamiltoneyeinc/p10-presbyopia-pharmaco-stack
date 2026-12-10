import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic
import OptoFormalWave2.MyopiaTolerance

namespace OptoFormalWave3.PresbyopiaStack

open OptoFormalWave2

/-- Exact closed-form 2-compartment Bateman ocular aqueous drug mass (normalized to unit dose):
`A_aq(t) = (k_a / (k_a - k_e)) * (exp(-k_e * t) - exp(-k_a * t))`. -/
noncomputable def batemanAq (k_a k_e t : ℝ) : ℝ :=
  (k_a / (k_a - k_e)) * (Real.exp (-k_e * t) - Real.exp (-k_a * t))

/-- Corneal depot exponential washout `A_dep(t) = exp(-k_a * t)`. -/
noncomputable def batemanDep (k_a t : ℝ) : ℝ :=
  Real.exp (-k_a * t)

/-- Hill Emax (n = 2) pharmacodynamic pupil diameter `D_m(u)` (SI: m). -/
noncomputable def hillPupilDiam (D_0 D_min u : ℝ) : ℝ :=
  D_0 - (D_0 - D_min) * (u * u) / (1 + u * u)

/-- Geometric retinal illuminance retention ratio `(D_m / D_0)^2` (dimensionless). -/
noncomputable def retinalIlluminanceRatio (D_m D_0 : ℝ) : ℝ :=
  (D_m / D_0) ^ 2

/-- Center-Near MFCL outer distance-zone pupil area fraction (directly reusing frozen
`OptoFormalWave2.physicalConcentricTreatFrac`). -/
noncomputable def cnDistFrac (r_c R_p : ℝ) : ℝ :=
  physicalConcentricTreatFrac r_c R_p

/-- Center-Near MFCL inner near-add pupil area fraction `1 - cnDistFrac`. -/
noncomputable def cnNearFrac (r_c R_p : ℝ) : ℝ :=
  1 - physicalConcentricTreatFrac r_c R_p

/-- Center-Distance MFCL outer near-add pupil area fraction (directly reusing frozen
`OptoFormalWave2.physicalConcentricTreatFrac`). -/
noncomputable def cdNearFrac (r_c R_p : ℝ) : ℝ :=
  physicalConcentricTreatFrac r_c R_p

/-- Center-Distance MFCL inner distance-zone pupil area fraction `1 - cdNearFrac`. -/
noncomputable def cdDistFrac (r_c R_p : ℝ) : ℝ :=
  1 - physicalConcentricTreatFrac r_c R_p

/-- Uniform single-vision / monovision eye active-zone fraction (1 for every positive pupil). -/
noncomputable def monovisionActiveFrac (R_p : ℝ) : ℝ :=
  if 0 < R_p then 1 else 0

/-- 1. Exact Bateman 2-compartment PK ODE verification:
`d/dt [batemanAq k_a k_e t] = k_a * batemanDep k_a t - k_e * batemanAq k_a k_e t`. -/
theorem bateman_pk_exact_solution_ode
    (k_a k_e t : ℝ) (hne : k_a - k_e ≠ 0) :
    HasDerivAt (fun s => batemanAq k_a k_e s)
      (k_a * batemanDep k_a t - k_e * batemanAq k_a k_e t) t := by
  unfold batemanAq batemanDep
  have h1 : HasDerivAt (fun s => Real.exp (-k_e * s)) (Real.exp (-k_e * t) * (-k_e)) t := by
    convert (Real.hasDerivAt_exp (-k_e * t)).comp t ((hasDerivAt_id t).const_mul (-k_e)) using 1
    · ring
  have h2 : HasDerivAt (fun s => Real.exp (-k_a * s)) (Real.exp (-k_a * t) * (-k_a)) t := by
    convert (Real.hasDerivAt_exp (-k_a * t)).comp t ((hasDerivAt_id t).const_mul (-k_a)) using 1
    · ring
  have hsub := h1.sub h2
  have hmul := hsub.const_mul (k_a / (k_a - k_e))
  convert hmul using 1
  field_simp [hne]
  ring

/-- 2. Strict positivity of Bateman aqueous concentration for all `t > 0` when `0 < k_e < k_a`. -/
theorem bateman_pk_pos_for_pos_time
    (k_a k_e t : ℝ) (hke : 0 < k_e) (hka : k_e < k_a) (ht : 0 < t) :
    0 < batemanAq k_a k_e t := by
  unfold batemanAq
  have hka_pos : 0 < k_a := hke.trans hka
  have hdiff_pos : 0 < k_a - k_e := sub_pos.mpr hka
  have hfac : 0 < k_a / (k_a - k_e) := div_pos hka_pos hdiff_pos
  have hexp : Real.exp (-k_a * t) < Real.exp (-k_e * t) := by
    apply Real.exp_lt_exp.mpr
    nlinarith only [hka, ht]
  exact mul_pos hfac (sub_pos.mpr hexp)

/-- 3. Hill Emax (n = 2) pupil constriction bounds and strict antitone monotonicity:
for `D_min < D_0` and `0 ≤ u_1 < u_2`, `D_min < D(u_2) < D(u_1) ≤ D_0`. -/
theorem hill_pupil_bounds_and_antitone
    (D_0 D_min u_1 u_2 : ℝ) (hD : D_min < D_0) (hu1 : 0 ≤ u_1) (hu : u_1 < u_2) :
    D_min < hillPupilDiam D_0 D_min u_2 ∧
    hillPupilDiam D_0 D_min u_2 < hillPupilDiam D_0 D_min u_1 ∧
    hillPupilDiam D_0 D_min u_1 ≤ D_0 := by
  unfold hillPupilDiam
  have hd1 : 0 < 1 + u_1 * u_1 := by nlinarith only [hu1]
  have hd2 : 0 < 1 + u_2 * u_2 := by nlinarith only [hu1, hu]
  have hgap : 0 < D_0 - D_min := sub_pos.mpr hD
  refine ⟨?_, ?_, ?_⟩
  · have hlt : (u_2 * u_2) / (1 + u_2 * u_2) < 1 := by
      rw [div_lt_one hd2]; linarith
    have hmul : (D_0 - D_min) * (u_2 * u_2) / (1 + u_2 * u_2) < D_0 - D_min := by
      rw [mul_div_assoc]
      calc (D_0 - D_min) * ((u_2 * u_2) / (1 + u_2 * u_2))
          < (D_0 - D_min) * 1 := mul_lt_mul_of_pos_left hlt hgap
        _ = D_0 - D_min := mul_one _
    linarith
  · have hfrac : (u_1 * u_1) / (1 + u_1 * u_1) < (u_2 * u_2) / (1 + u_2 * u_2) := by
      rw [div_lt_div_iff hd1 hd2]
      nlinarith only [hu1, hu]
    have hmul :
        (D_0 - D_min) * ((u_1 * u_1) / (1 + u_1 * u_1)) <
        (D_0 - D_min) * ((u_2 * u_2) / (1 + u_2 * u_2)) :=
      mul_lt_mul_of_pos_left hfrac hgap
    rw [← mul_div_assoc, ← mul_div_assoc] at hmul
    linarith
  · have hnn : 0 ≤ (D_0 - D_min) * (u_1 * u_1) / (1 + u_1 * u_1) := by positivity
    linarith

/-- 4. Quadratic retinal illuminance loss: halving pupil cuts retinal illuminance by 75%
(`eta = 1/4`), and retention increases strictly with miotic pupil diameter. -/
theorem retinal_illuminance_quadratic_loss
    (D_0 D_1 D_2 : ℝ) (hD0 : 0 < D_0) (hD1 : 0 < D_1) (h12 : D_1 < D_2) :
    retinalIlluminanceRatio (D_0 / 2) D_0 = 1 / 4 ∧
    retinalIlluminanceRatio D_1 D_0 < retinalIlluminanceRatio D_2 D_0 := by
  unfold retinalIlluminanceRatio
  constructor
  · field_simp [hD0.ne']; ring
  · have hq1 : 0 < D_1 / D_0 := div_pos hD1 hD0
    have hqlt : D_1 / D_0 < D_2 / D_0 := div_lt_div_of_pos_right h12 hD0
    nlinarith only [hq1, hqlt]

/-- 5. Dusk Penalty Amplification Theorem:
For the exact same constricted miotic pupil `D_m > 0`, a wider mesopic/dusk baseline pupil
`D_dusk > D_day > 0` suffers strictly lower retinal illuminance retention and strictly greater
fractional light loss than a photopic daytime baseline pupil. -/
theorem dusk_illuminance_penalty_amplification
    (D_m D_day D_dusk : ℝ) (hDm : 0 < D_m) (hday : 0 < D_day) (hwider : D_day < D_dusk) :
    retinalIlluminanceRatio D_m D_dusk < retinalIlluminanceRatio D_m D_day ∧
    (1 - retinalIlluminanceRatio D_m D_day) < (1 - retinalIlluminanceRatio D_m D_dusk) := by
  unfold retinalIlluminanceRatio
  have hdusk : 0 < D_dusk := hday.trans hwider
  have hq_dusk : 0 < D_m / D_dusk := div_pos hDm hdusk
  have hq_lt : D_m / D_dusk < D_m / D_day := div_lt_div_of_pos_left hDm hday hwider
  have hsq : (D_m / D_dusk) ^ 2 < (D_m / D_day) ^ 2 := by nlinarith only [hq_dusk, hq_lt]
  exact ⟨hsq, by linarith only [hsq]⟩

/-- 6. Exact Dusk-Safety Reopening Threshold Equivalence:
Retinal illuminance retention meets safety floor `eta_min ≥ 0` if and only if
`D_m ≥ D_0 * sqrt(eta_min)`. -/
theorem dusk_safety_reopening_threshold_iff
    (D_m D_0 eta_min : ℝ) (hDm : 0 < D_m) (hD0 : 0 < D_0) (heta : 0 ≤ eta_min) :
    eta_min ≤ retinalIlluminanceRatio D_m D_0 ↔ D_0 * Real.sqrt eta_min ≤ D_m := by
  unfold retinalIlluminanceRatio
  have hq : 0 ≤ D_m / D_0 := (div_pos hDm hD0).le
  have hsq_eq : (Real.sqrt eta_min) ^ 2 = eta_min := Real.sq_sqrt heta
  have hsr_nn : 0 ≤ Real.sqrt eta_min := Real.sqrt_nonneg eta_min
  constructor
  · intro hge
    have hqr : Real.sqrt eta_min ≤ D_m / D_0 := by
      by_contra hlt
      push_neg at hlt
      have : (D_m / D_0) ^ 2 < (Real.sqrt eta_min) ^ 2 := by nlinarith only [hq, hlt]
      linarith
    have := (le_div_iff₀ hD0).mp hqr
    linarith
  · intro hge
    have hqr : Real.sqrt eta_min ≤ D_m / D_0 := by
      rw [le_div_iff₀ hD0]; linarith
    have : (Real.sqrt eta_min) ^ 2 ≤ (D_m / D_0) ^ 2 := by nlinarith only [hsr_nn, hqr]
    linarith

/-- 7. Miotic–Multifocal Zone-Shutdown Paradox Theorem (coupled directly to
`OptoFormalWave2.physicalConcentricTreatFrac` and `OptoFormalWave2.coherentStrehlAsymp`):
Whenever pharmacological miosis constricts pupil radius `R_p ≤ r_c`:
(a) Center-Near MFCL suffers 100% outer distance-zone shutdown (`cnDistFrac = 0`, `cnNearFrac = 1`)
    and its asymptotic coherent distance Strehl collapses to `0`;
(b) Center-Distance MFCL suffers 100% outer near-add shutdown (`cdNearFrac = 0`, `cdDistFrac = 1`)
    and its asymptotic coherent distance Strehl surges to `1`. -/
theorem miotic_multifocal_zone_shutdown_paradox
    (r_c R_p : ℝ) (hshut : R_p ≤ r_c) :
    cnDistFrac r_c R_p = 0 ∧
    cnNearFrac r_c R_p = 1 ∧
    coherentStrehlAsymp (cnNearFrac r_c R_p) = 0 ∧
    cdNearFrac r_c R_p = 0 ∧
    cdDistFrac r_c R_p = 1 ∧
    coherentStrehlAsymp (cdNearFrac r_c R_p) = 1 := by
  have h0 : physicalConcentricTreatFrac r_c R_p = 0 :=
    (physical_photopic_blackout_and_bridge r_c R_p).1 hshut
  unfold cnDistFrac cnNearFrac cdNearFrac cdDistFrac coherentStrehlAsymp
  rw [h0]
  norm_num

/-- 8. Opposite Pupil-Monotonicity Crossover Theorem (CN-MFCL vs. CD-MFCL):
Across any open-ring constriction `r_c ≤ R_1 < R_2` (from baseline `R_2` down to constricted `R_1`),
CN-MFCL distance-zone fraction strictly decreases while CD-MFCL distance-zone fraction strictly
increases, with exact complementary swap `cnDistFrac + cdDistFrac = 1`. -/
theorem cn_vs_cd_opposite_pupil_monotonicity
    (r_c R_1 R_2 : ℝ) (hrc : 0 < r_c) (hR1 : r_c ≤ R_1) (h12 : R_1 < R_2) :
    cnDistFrac r_c R_1 < cnDistFrac r_c R_2 ∧
    cdDistFrac r_c R_2 < cdDistFrac r_c R_1 ∧
    cnDistFrac r_c R_1 + cdDistFrac r_c R_1 = 1 := by
  have hmono := concentric_treat_frac_bounds_mono r_c R_1 R_2 hrc hR1 h12
  have hR2gt : r_c < R_2 := lt_of_le_of_lt hR1 h12
  have h2_eq : physicalConcentricTreatFrac r_c R_2 = concentricTreatFrac r_c R_2 :=
    (physical_photopic_blackout_and_bridge r_c R_2).2 hR2gt
  have h1_eq : physicalConcentricTreatFrac r_c R_1 = concentricTreatFrac r_c R_1 := by
    by_cases heq : R_1 = r_c
    · rw [heq]
      rw [(physical_photopic_blackout_and_bridge r_c r_c).1 le_rfl]
      unfold concentricTreatFrac
      simp [hrc.ne']
    · have hgt : r_c < R_1 := lt_of_le_of_ne hR1 (Ne.symm heq)
      exact (physical_photopic_blackout_and_bridge r_c R_1).2 hgt
  unfold cnDistFrac cdDistFrac
  rw [h1_eq, h2_eq]
  refine ⟨hmono.2.1, by linarith only [hmono.2.1], by ring⟩

/-- 9. Monovision Zero-Zone-Shutdown Theorem:
Uniform single-vision monovision optics maintain constant active-zone fraction `1` for every
positive pupil radius `R_p > 0` (zero radial shutdown boundary under miosis). -/
theorem monovision_no_radial_zone_shutdown (R_p : ℝ) (hRp : 0 < R_p) :
    monovisionActiveFrac R_p = 1 := by
  unfold monovisionActiveFrac
  simp [hRp]

end OptoFormalWave3.PresbyopiaStack
