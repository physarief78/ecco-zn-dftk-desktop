# Changelog

## v1.1.0 (2026-12-16)

Unified archival release aligned with the *Computational Materials Science* submission. Preserves all 243 original `v1.0.0` campaign files intact and adds the following materials:

### 1. 126-atom follow-up calculations (`followup/`)
- Two matched twin/Zn pairs at 126 atoms (`5.56%` Zn), separate from the 23-record campaign ledger:
  - Sampling star `kC` at $\sigma = 0.003$~Ha (`c126_twin_kC_t003`, `c126_zn1_kC_t003`): 9/9 scored audit comparisons within tolerance.
  - Gaussian broadening $\sigma = 0.005$~Ha at star `kA` (`c126_twin_kA_t005`, `c126_zn1_kA_t005`): 7/9 local checks within tolerance; cell moment and spin-up population exceed tolerance via smearing-tail occupation transfer.
- Standard-library audit script `followup/refill.py` and reference stdout `followup/refill_results.txt` verifying all 141 input SHA-256 hashes, Tables 3 and S11 comparisons, fixed-spectrum refilling fractions (`76.4%` and `91.1%`), and Table S12 atomic-sphere moment partition.
- Three spin-resolved Kohn–Sham spectra (`followup/portable/*.csv`) and two portable warm-start density/Hubbard occupation binary sets (`followup/portable/c126_{twin,zn1}_kA_t003/{rho.bin,hubbard.bin,metadata.json}`).
- Exact local DFTK source snapshot (`followup/ecco_b5/DFTK.jl-ecco/`) and workstation Julia manifest (`followup/ecco_b5/02_dftk/ecco_zn_dilute/env_i9/`).

### 2. Traceable correction to the fixed-spin diagnostic table (`review/`)
- `review/fsm_curve_c126_corrected.csv` preserves all columns of `results/b5_trials/fsm_curve_c126_zn1_fsm3.csv` and appends `final_joint_density` and `final_joint_hubbard` extracted from the last `JOINT_RES` entry before each point summary, together with log filename, line number, and iteration index.
- Reason: the convergence exit in `src/ecco_zn_dilute/b1/coupled_solver.jl` precedes the post-mixing callback, so the cached `d_hubbard` exported by `b5/converge_fsm.jl` is unsuitable as a final raw residual.

### 3. Campaign controls, warm-start seeds, and matched regeneration drivers
- Added control records in `results/b1r/`, `results/b2r/`, and `results/b4/card_code_test.toml`, plus read-only gate replay script `src/ecco_zn_dilute/b5/gates_review.jl` (expected counts from `results/b5/gates_b5.csv`: 124 pass, 18 FAIL, 20 report, 1 missing).
- Added four compact campaign JLD2 starting states (`src/ecco_zn_dilute/data/b1r/warm_afm_k8x8x2_t003.jld2`, `src/ecco_zn_dilute/data/b5/seed_*.jld2`) and workstation manifest snapshot `src/ecco_zn_dilute/env_i9/`.
- Added matched regeneration drivers (`drivers/b5_memtest_matched.jl`, `drivers/b5_c126_matched.jl`, `drivers/b5b_afm_matched.jl`, `drivers/b5_reseed_regenerated.jl`) that explicitly set `temperature_factor_converge = 1.05` and `temperature_factor_compute = 1.20` to reproduce the Table 1 band counts (`627` at `c112`, `705` at `c126`). Note that optional Julia regeneration routes are provided for inspection and have not been re-executed during archival packaging.

### 4. Standalone manuscript and supplement figure sources (`figures_and_analysis/`)
- Added all 10 standalone TikZ/PGFPlots `.tex` figure sources (`fig1_cells.tex` through `figS4_followup.tex` and `graphical_abstract.tex`), their compiled vector PDFs in `figures_and_analysis/submitted/`, and the four Figure S4 data tables (`figures_and_analysis/data/fu_*.dat`).
- Includes final figure refinements for submission: linearised $1/c = N_{\mathrm{Cu}}/n_{\mathrm{Zn}}$ ladder axis with top $c$ (%) ticks in Figure 5a (`fig7_split.tex`), high-contrast unfilled orange follow-up markers and colour-matched slope labels (`1×`, `10×`, `20×`) in Figure 3d (`fig4_c126.tex`), direct convergence-target annotations across Figures 3a, S3, and S4, and full open-circle legend entries in Figure S4 (`figS4_followup.tex`).

## v1.0.0 (2026-12-11)

Initial public release (`10.5281/zenodo.25084045`): 23 verified campaign DFT+$U$ calculations (28–126 atoms), coupled solver and FSM Julia stack, PseudoDojo pseudopotentials, verbatim workstation logs, observable cards, spin-density maps, and Python/PowerShell performance and figure-data extraction scripts.
