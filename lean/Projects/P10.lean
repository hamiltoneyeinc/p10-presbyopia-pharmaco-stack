import OptoFormalWave3.PresbyopiaStack
import Projects.P10StaticCert
import Projects.P10DynCert

namespace Projects.P10

open OptoFormalWave2
open OptoFormalWave3.PresbyopiaStack

/-- Bridge 1: Unmodified FormalGen `P10StaticFG.Candidate` agrees identically with
`hillPupilDiam` and `retinalIlluminanceRatio` and certifies strictly positive illuminance
retention `≥ 0.04` and bounded light loss `≤ 0.96` across the entire clinical domain. -/
theorem p10_fg_static_bridge_illuminance_and_bounds
    (p : P10StaticFG.LeanStaticComposition.O0)
    (x : P10StaticFG.LeanStaticComposition.O1)
    (hp : P10StaticFG.LeanStaticComposition.ValidParameters p)
    (hx : P10StaticFG.LeanStaticComposition.ValidO1 p x) :
    (P10StaticFG.LeanStaticComposition.Candidate p x).c0 = hillPupilDiam p.c0 p.c1 x.c0 ∧
    (P10StaticFG.LeanStaticComposition.Candidate p x).c2 =
      retinalIlluminanceRatio (hillPupilDiam p.c0 p.c1 x.c0) p.c0 ∧
    (4 / 100 : ℝ) ≤ (P10StaticFG.LeanStaticComposition.Candidate p x).c2 ∧
    (P10StaticFG.LeanStaticComposition.Candidate p x).c2 ≤ 1 := by
  have h1 := P10StaticFG.LeanStaticComposition.preserves_map_0 p x hp hx
  have h2 := P10StaticFG.LeanStaticComposition.preserves_map_1 p
      (P10StaticFG.LeanStaticComposition.map_0 p x) hp h1
  have hDm : (P10StaticFG.LeanStaticComposition.Candidate p x).c0 = hillPupilDiam p.c0 p.c1 x.c0 := by
    simp only [P10StaticFG.LeanStaticComposition.Candidate,
      P10StaticFG.LeanStaticComposition.map_0,
      P10StaticFG.LeanStaticComposition.map_1, hillPupilDiam]
  have heta : (P10StaticFG.LeanStaticComposition.Candidate p x).c2 =
      retinalIlluminanceRatio (hillPupilDiam p.c0 p.c1 x.c0) p.c0 := by
    simp only [P10StaticFG.LeanStaticComposition.Candidate,
      P10StaticFG.LeanStaticComposition.map_0,
      P10StaticFG.LeanStaticComposition.map_1,
      hillPupilDiam, retinalIlluminanceRatio]
    ring
  simp only [P10StaticFG.LeanStaticComposition.ValidO3] at h2
  norm_num at h2
  rcases h2 with ⟨_, _, _, _, heta_lo, heta_hi, _, _, _⟩
  exact ⟨hDm, heta, by dsimp only [P10StaticFG.LeanStaticComposition.Candidate]; linarith only [heta_lo], heta_hi⟩

/-- Bridge 2: Whenever unmodified FormalGen `P10StaticFG.Candidate` produces pupil radius
`R_p = Candidate.c1 ≤ r_c`, both CN-MFCL distance-zone shutdown (`cnDistFrac = 0`,
coherent distance Strehl `= 0`) and CD-MFCL near-add shutdown (`cdNearFrac = 0`,
coherent distance Strehl `= 1`) trigger simultaneously. -/
theorem p10_fg_static_bridge_cn_shutdown_trigger
    (p : P10StaticFG.LeanStaticComposition.O0)
    (x : P10StaticFG.LeanStaticComposition.O1)
    (r_c : ℝ)
    (hshut : (P10StaticFG.LeanStaticComposition.Candidate p x).c1 ≤ r_c) :
    cnDistFrac r_c (P10StaticFG.LeanStaticComposition.Candidate p x).c1 = 0 ∧
    coherentStrehlAsymp (cnNearFrac r_c (P10StaticFG.LeanStaticComposition.Candidate p x).c1) = 0 ∧
    cdNearFrac r_c (P10StaticFG.LeanStaticComposition.Candidate p x).c1 = 0 ∧
    coherentStrehlAsymp (cdNearFrac r_c (P10StaticFG.LeanStaticComposition.Candidate p x).c1) = 1 := by
  have hpar := miotic_multifocal_zone_shutdown_paradox r_c
      (P10StaticFG.LeanStaticComposition.Candidate p x).c1 hshut
  exact ⟨hpar.1, hpar.2.2.1, hpar.2.2.2.1, hpar.2.2.2.2.2⟩

/-- Bridge 3: Unmodified FormalGen `P10DynFG.Candidate` maps any Bateman PK state
`(A_aq, A_dep)` to the exact decoupled modal coordinates `(y_1, y_2)` preserving the
verified modal domain (`-0.002 < y_2 < 0.015`). -/
theorem p10_fg_dyn_bridge_bateman_conjugacy
    (p : P10DynFG.LeanStaticComposition.O0)
    (x : P10DynFG.LeanStaticComposition.O1)
    (hp : P10DynFG.LeanStaticComposition.ValidParameters p)
    (hx : P10DynFG.LeanStaticComposition.ValidO1 p x) :
    (P10DynFG.LeanStaticComposition.Candidate p x).c0 = x.c1 ∧
    (P10DynFG.LeanStaticComposition.Candidate p x).c1 = (p.c0 - p.c1) * x.c0 + p.c0 * x.c1 ∧
    P10DynFG.LeanStaticComposition.ValidO2 p (P10DynFG.LeanStaticComposition.Candidate p x) := by
  have h1 := P10DynFG.LeanStaticComposition.preserves_map_0 p x hp hx
  have hc0 : (P10DynFG.LeanStaticComposition.Candidate p x).c0 = x.c1 := by
    simp only [P10DynFG.LeanStaticComposition.Candidate,
      P10DynFG.LeanStaticComposition.map_0]
  have hc1 : (P10DynFG.LeanStaticComposition.Candidate p x).c1 =
      (p.c0 - p.c1) * x.c0 + p.c0 * x.c1 := by
    simp only [P10DynFG.LeanStaticComposition.Candidate,
      P10DynFG.LeanStaticComposition.map_0]
  exact ⟨hc0, hc1, h1⟩

end Projects.P10
