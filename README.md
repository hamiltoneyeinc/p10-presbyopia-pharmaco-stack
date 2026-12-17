# The Miotic–Multifocal Paradox and Mesopic Illuminance Window in Presbyopia Pharmaco-Optical Co-Management

> **Status: Preprint — not yet peer reviewed.** All formal Lean 4 theorems verify mathematical properties of the stated optical/pharmacodynamic models (`[propext, Classical.choice, Quot.sound]` only); numerical solvers and modeled scenarios show no clinical benefit or harm and set no driving threshold or prescribing schedule.

**Author:** Christopher Hamilton, O.D. (ORCID [0009-0007-5367-8615](https://orcid.org/0009-0007-5367-8615); `christopherhamiltonresearch@gmail.com`)

[Paper (PDF)](paper/paper.pdf) · [Typst source](paper/paper.typ) · [Figure script](paper/make_figures.py) · [Results](evidence/results.json) · [Checks](evidence/checks.json) · [Expected gates](evidence/expected.json) · [Historical receipt](evidence/receipt.json) · [Lean audit](evidence/lean_audit.json) · [Demo](demo/single_drug_presbyopia_demo.py) · [Lean proofs](lean/) · [License](LICENSE)

- **Preprint PDF (10 pages, v1.1.0):** [`paper/paper.pdf`](paper/paper.pdf) (SHA-256 `0609918244cce7ec6b805dc2011154f4c420e441161c565bc0af0fc6cbb3ee41`)
- **Zenodo DOI (`v1.1.0`):** [`10.5281/zenodo.25334309`](https://doi.org/10.5281/zenodo.25334309) (evergreen concept DOI: [`10.5281/zenodo.25052827`](https://doi.org/10.5281/zenodo.25052827); historical `v1.0.0`: [`10.5281/zenodo.25052828`](https://doi.org/10.5281/zenodo.25052828))

## Abstract
Topical miotics and multifocal contact lenses both treat presbyopia through the pupil. We ask how adding a miotic changes exposed lens zones and monochromatic contrast across center-near lenses, center-distance lenses, and monovision. Lean 4 proofs linked to FormalGen establish the zone-masking geometry for an ideal centered two-zone lens: once the pupil fits inside the central zone, a center-near lens loses its distance zone and a center-distance lens loses its near zone, leaving only the central power in the asymptotic coherent model. A simulation at 555 nm then couples two illustrative drug profiles to Fourier optics. At the modeled daytime aceclidine nadir (a 1.67 mm pupil), distance contrast at 15 cycles per degree falls by 86.2% with the center-near lens and rises by 68.2% with the center-distance lens, whose near contrast falls to 0.027. Monovision has no zone cutoff, yet its distance contrast falls from 0.824 to 0.644. In a dusk scenario with a 5.20 mm baseline pupil, peak aceclidine removes 88.7% of geometric retinal illuminance. Retention returns to an illustrative 25% benchmark at 6.21 h, against 1.46 h for pilocarpine 1.25%. Baseline pupils and drug parameters are assumed inputs, not patient measurements; with a smaller formula-predicted dusk pupil, pilocarpine never crosses the benchmark. Clinical outcomes are unassessed, and this study sets no driving threshold or prescribing schedule.

## Verified Key Findings (Assumed Inputs & Idealized Optical Models — Not Clinical Guidance)
- **Dual Unmodified FormalGen Proof Artifacts (`84c9d2a5`):**
  - Static artifact (`lean/FormalGenP10StaticCertificate.lean`): 28 Lean 4.12.0 theorems and 54 audited declarations (including 8 from FormalGen's library; `accepted = True`, zero `sorry`, standard axioms only), proving Hill `E_max` (`n = 2`) pupil constriction and geometric retinal illuminance retention `eta in [0.04, 1.00]`.
  - Dynamic artifact (`lean/FormalGenP10DynCertificate.lean`): 52 Lean 4.12.0 theorems and 97 audited declarations (including 14 from FormalGen's library; `accepted = True`; 7 definedness theorems state only `True`, the two compared routes are identical, and invertibility of the linear modal map on `R^2` is elementary algebra not proved in Lean).
- **Library (`OptoFormalWave3.PresbyopiaStack`, 9 theorems importing `OptoFormalWave2.MyopiaTolerance`) & Bridges (`Projects.P10`, 3 bridges; all 12 audited in `lean/Projects/P10Audit.lean`):**
  - The 3 bridges tie FormalGen's emitted maps to the static Hill/retention formulas, the zone cutoff (`R_p <= r_c`), and the algebraic form of the Bateman modal map.
  - The 9 library theorems cover the aqueous Bateman derivative identity and positivity (`t > 0`, `0 < k_e < k_a`), strict antitone Hill constriction, quadratic illuminance loss and baseline-width penalty amplification, the reopening threshold equivalence (`eta_min <= (D_m / D_0)^2 <-> D_0 * sqrt(eta_min) <= D_m` for `D_m, D_0 > 0`, `eta_min >= 0`), complementary zone masking (`R_p <= r_c`) and opposite open-ring monotonicity for CN vs. CD designs, and unity active-zone fraction for monovision (by definition).
- **Independent Float64 JAX Bateman PK/PD & 2D Scalar Fourier Wave-Optics Modeling (`bwrap` sandbox, 22/22 recorded checks passed):**
  - **Checks & grid refinement:** RK4 max error approximately `4.80e-07` (`75 s` step); Parseval residual approximately `4.48e-16`; steepest phase slope approximately `0.285 cycles/cell < 0.50`; phase-off CN baseline MTF gain `4.21x`; clear-pupil MTF is about `0.24%` high relative to analytical theory (`0.23763%` at baseline, `0.24014%` at aceclidine nadir). Optical 3-grid refinement (`128 -> 256 -> 512`) gives `p = 1.622` and fine GCI `0.197%` at `N = 512` (the production `N = 256` grid implies about `0.60%`, and the coarser `64 -> 128 -> 256` triplet gives `0.510%`). Dusk 12-hour light-loss exposure convergence orders (`4.96` pilocarpine, `3.13` aceclidine) do not demonstrate asymptotic order.
  - **Daytime zone masking (`400 cd/m^2`, assumed `3.40 mm` baseline pupil, `2.40 mm` central zone):** At modeled aceclidine nadir (`1.67 mm`), CN distance MTF(15 cpd) falls `-86.2%` (`0.196 -> 0.027`) while CD rises `+68.2%` (`0.383 -> 0.644`, with near MTF at `+2.00 D` falling to `0.027`); CD/CN distance ratio is `23.9x` at this pupil (ranging `9x` to `139x` across sampled pupils `<= 2.40 mm`). A smooth aspheric CN profile still drops `-50.7%` (`0.108 -> 0.053`). Monovision has no zone cutoff, dropping from `0.824` to `0.644` at distance while lifting `+1.25 D` intermediate MTF by `+0.447` (`0.014 -> 0.461`).
  - **Dusk illuminance window (`3 cd/m^2`, assumed `5.20 mm` baseline pupil, illustrative `25%` retention benchmark):** Peak aceclidine (`1.75 mm`) removes `88.7%` geometric (`63.71 -> 7.20 Td`) and `84.4%` cone-weighted Stiles–Crawford I illuminance (`44.27 -> 6.90 eff-Td`). Geometric retention returns to `25%` (`D = 2.60 mm`) at `6.21 h` for aceclidine vs. `1.46 h` for pilocarpine (`+4.76 h` later; below `25%` for `6.15 h` vs. `1.23 h`). Cone-weighted retention crosses `25%` (`D = 2.25 mm`) at `4.83 h` for aceclidine and never crosses for pilocarpine (a between-drug cone-weighted reopening delay is therefore undefined; the preserved worker encodes no crossing as `0.0` and reports `reopen_sce_diff_hr = 4.83`, which is the aceclidine time alone). Under Watson–Yellott (2012) predicted pupils (`2.48 mm` day, `4.05 mm` dusk at age 50, `60°` field), pilocarpine never crosses the `25%` dusk benchmark.

## Verify Released Artifacts & Reproduce Figures, Paper & Demo (Offline)
To verify the integrity of the downloaded release files without rebuilding:

```bash
sha256sum -c SHA256SUMS
```

To regenerate the three pure vector figures (which recompute pupil dynamics, the pupil sweep, the grid study, and headline contrasts in NumPy and verify 97 rounded receipt values) and manuscript PDF from source (requires Python 3.12+ with `numpy`, `matplotlib` — release PDFs were rendered with `matplotlib 3.11.2` and embed its producer string — the `Liberation Sans` system font, and `typst 0.15.1`):

```bash
python3 paper/make_figures.py
typst compile --root . --creation-timestamp 1797465600 paper/paper.typ paper/paper.pdf
```

To run the standalone closed-form dusk-illuminance demonstration script:

```bash
bash demo/run_open_demo.sh
```

*(Note on `demo/single_drug_presbyopia_demo.py`: evaluates closed-form expressions for one assumed aceclidine profile at dusk; its status labels are illustrative and are not clinical alerts.)*

External-environment proof & solver replay commands (not self-contained in this public archive; require the unbundled inputs listed below):

```bash
# Standalone JAX Bateman PK/PD + 2D Fourier worker:
python3 sim/p10_sandbox_worker.py /tmp/p10_raw.json
# Inside an external Lean 4.12.0 + Mathlib + FormalGen (Static & Dyn) + OptoFormalWave2.MyopiaTolerance project:
lake build OptoFormalWave3.PresbyopiaStack Projects.P10 Projects.P10Audit
# Historical full-replay entry point recorded in evidence/receipt.json is the unbundled verify_p10.sh.
```

*(Note on byte-for-byte regeneration and historical receipts: Using a different `matplotlib` version updates the PDF producer metadata inside `paper/figures/*.pdf` and changes the SHA-256 digests of regenerated PDFs relative to `SHA256SUMS`, even when plotted geometry matches. In `v1.1.0`, the two duplicate raster copies `paper/fig1_p10_paradox_throughfocus_and_pupil.png` and `paper/fig2_p10_pkpd_dusk_safety_and_gci.png` are removed from `paper/` while their byte-identical archival copies remain preserved in `evidence/`. The preserved `evidence/receipt.json` lists different digests from v1.0.0 `SHA256SUMS` for `paper/paper.pdf` (`58d03f9e...` vs `f94f1e91...`), `paper/paper.typ` (`e31c8d3f...` vs `ac8752b6...`), and `evidence/results.json` (`324d0db5...` vs `3ed2d9fc...`); the other 10 listed digests agree.)*

## Release History
- **v1.1.0 (2026-12-17):** Rewrites the manuscript to Rule 18 house style with clickable DOI and URL links across all 14 references (`paper/refs.yml`, preserving PubMed IDs and Celik `p. 078001`), replaces duplicate `paper/*.png` copies (retained verbatim in `evidence/`) with three pure `Liberation Sans` vector PDFs (`paper/make_figures.py`, verifying 97 rounded receipt values and recomputing dynamics/sweeps/grids), adds Figure 1(a) zone diagram, Figure 2 baseline/pilocarpine panels, and Figure 3(b) illuminance curves, and corrects v1.0.0 inaccuracies on `D_m > 0` reopening precondition, exact bridge scope (3 of 12 theorems), Bateman proof scope, 7 trivial dynamic theorems and unproved modal invertibility, `0.24%` clear-pupil offset cause, optical grid gate history (`0.510%` coarse vs `0.197%` fine), dusk exposure convergence orders, pupil-size dependence of the `~24x` contrast ratio (`9x–139x`), Watson–Yellott baseline pupil sensitivity, undefined cone-weighted reopening difference (`reopen_sce_diff_hr = 4.83` encodes no crossing as `0.0` so `4.83 h` is the aceclidine time alone), unused `_eff` contrast proxy, 3-file receipt digest discrepancy, and missing rebuild inputs. All v1.0.0 Lean files, study code, demo, and evidence receipts are preserved unchanged.
- **v1.0.0 (2026-12-09):** First public release (`10.5281/zenodo.25052828`).

## Citation
```bibtex
@misc{hamilton2026p10presbyopia,
  author    = {Hamilton, Christopher},
  title     = {The Miotic--Multifocal Paradox and Mesopic Illuminance Window in Presbyopia Pharmaco-Optical Co-Management},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.1.0},
  doi       = {10.5281/zenodo.25334309},
  url       = {https://doi.org/10.5281/zenodo.25334309}
}
```

---

## Licensing & Inquiries

Open-research repository (Apache-2.0). Commercial licensing options are described in `LICENSE-COMMERCIAL.md`. Inquiries: `christopherhamiltonresearch@gmail.com`.
