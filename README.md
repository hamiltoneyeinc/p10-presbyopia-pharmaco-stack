# The Miotic–Multifocal Paradox and Mesopic Illuminance Window in Presbyopia Pharmaco-Optical Co-Management

> **Status: Preprint — not yet peer reviewed.** All formal Lean 4 theorems verify mathematical properties of the stated optical/physical models (`[propext, Classical.choice, Quot.sound]` only); numerical solvers and modeled witnesses are not clinical prescribing directives or regulatory clearances.

**Author:** Christopher Hamilton, O.D. (`christopherhamiltonresearch@gmail.com`)  

## Verified Key Findings
- **Dual Unmodified FormalGen Proof Artifacts (`84c9d2a5`):**
  - `continuous_chain` (`Dyn.lean`): 52 Lean 4.12.0 theorems and 97 audited declarations (`accepted = True`, zero `sorry`, standard axioms only), proving exact linear modal conjugacy of the 2-compartment Bateman ocular PK ODE.
  - `static_maps` (`Static.lean`): 28 Lean 4.12.0 theorems and 54 audited declarations (`accepted = True`, zero `sorry`, standard axioms only), proving Hill $E_{max}$ ($n = 2$) pupil constriction and quadratic retinal illuminance loss (`eta in [0.04, 1.00]`).
- **Lean 4.12.0 Clinical Theorems (`OptoFormalWave3.PresbyopiaStack` + `Projects.P10`, 12 audited theorems coupled directly to `OptoFormalWave2.MyopiaTolerance`):**
  - Exact Bateman PK ODE solution and strict positivity for $t > 0$.
  - Strict antitone Hill constriction, quadratic illuminance loss, **Dusk Penalty Amplification**, and exact **Dusk-Safety Reopening Equivalence** (`eta_min <= (D_m / D_0)^2 <-> D_0 * sqrt(eta_min) <= D_m`).
  - **Miotic–Multifocal Zone-Shutdown Paradox:** Whenever miosis drives pupil radius `R_p <= r_c`, Center-Near MFCL suffers 100% distance-zone shutdown (`cnDistFrac = 0`, asymptotic coherent distance Strehl `= 0`) while Center-Distance MFCL undergoes the exact opposite swap (`cdNearFrac = 0`, coherent distance Strehl `= 1`), with opposite open-ring monotonicity and zero radial shutdown for monovision.
- **Independent Float64 JAX Bateman PK/PD & 2D Fourier Wave-Optics Solver (`bwrap --unshare-net`, `22/22` checks passed):**
  - Bateman RK4 exact error `4.80e-07`, 3-step `r = 2.0` RK4 Celik GCI `5.02e-06%` (`p_obs = 4.27`); Parseval conservation `4.48e-16`; 4×4 subcell-averaged 3-grid `r = 2.0` wave-optics Celik GCI `0.197%` (`p_obs = 1.622`); active phase-disable ratio `4.21x`.
  - **Daytime Paradox at Peak Aceclidine (`D = 1.67 mm < 2.40 mm`):** CN-MFCL distance MTF(15 cpd) collapses `-86.2%` (`0.196 -> 0.027`) while CD-MFCL surges `+68.2%` (`0.383 -> 0.644`, `23.9x` higher than CN-MFCL); smooth aspheric CN-MFCL still drops `-50.7%`; monovision preserves `0.644` distance MTF and lifts intermediate (`+1.25 D`) MTF by `+0.447`.
  - **Dusk-Safety Window (`3 cd/m^2`, `D_0 = 5.20 mm`):** Peak aceclidine (`D = 1.75 mm`) eliminates `88.7%` geometric/rod retinal illuminance (`63.71 -> 7.20 Td`) and `84.4%` cone-weighted Stiles–Crawford I illuminance (`44.27 -> 6.90 eff-Td`), delaying dusk reopening (`eta >= 0.25`, `D >= 2.60 mm`) to `6.21 h` vs `1.46 h` for pilocarpine 1.25% (`+4.76 h`; `+4.83 h` SCE-I cone-weighted).

---

## Licensing & Inquiries

Open-research repository (Apache-2.0). Commercial licensing inquiries: `christopherhamiltonresearch@gmail.com`.
