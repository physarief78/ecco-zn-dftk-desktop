# Desktop Plane-Wave DFT+$U$ Reproducibility Package: Zn-Substituted $\mathrm{Eu}_{1.85}\mathrm{Ce}_{0.15}\mathrm{CuO}_4$ in DFTK

[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-blue.svg)](LICENSE)

This repository archives the study-specific Julia solver stack, workflow drivers, PseudoDojo pseudopotentials, certified verification records, raw per-step timing and memory logs, converged analysis tables, and portable figure-data extraction scripts accompanying the manuscript:

> **Memory optimisation and certified self-consistent solvers for desktop plane-wave DFT+$U$ supercell calculations of Zn-substituted $\mathrm{Eu}_{1.85}\mathrm{Ce}_{0.15}\mathrm{CuO}_4$**  
> Muhammad Arief Mulyana, Daffa Syafiq Shiddiq, Budi Adiperdana\*, and Risdiana  
> *Department of Physics, Faculty of Mathematics and Natural Sciences, Universitas Padjadjaran, Sumedang 45363, West Java, Indonesia*  
> (\*Corresponding author: `budi.adiperdana@phys.unpad.ac.id`)

---

## Companion DFTK Fork

The underlying plane-wave DFT+$U$ calculations use our public fork of [DFTK.jl](https://github.com/JuliaMolSim/DFTK.jl):

- **Branch:** [`physarief78/DFTK.jl` (`fractional-electrons`)](https://github.com/physarief78/DFTK.jl/tree/fractional-electrons)
- **Baseline revision (28–112-atom series):** [`17818135a2adc2cac0ba3e19b6626d8cb4cbd3fb`](https://github.com/physarief78/DFTK.jl/tree/17818135a2adc2cac0ba3e19b6626d8cb4cbd3fb)
- **Public snapshot with non-integer electron counts & first-step `src/interpolation.jl` memory fix (126-atom extension):** [`d4fc61858ba1d1112a317bd8de85d01996978c99`](https://github.com/physarief78/DFTK.jl/tree/d4fc61858ba1d1112a317bd8de85d01996978c99)

`src/ecco_zn_dilute/env/Project.toml` pins DFTK directly to commit `d4fc6185` via Julia's `[sources]` table.

---

## Repository Layout

```text
.
├── drivers/                          # Top-level Julia workflow drivers
│   ├── b5_c126.jl                    # 126-atom probe, twin, and Zn production/FSM workflow
│   ├── b5_memtest.jl                 # Controlled first-SCF-step A/B memory benchmark
│   ├── b5_gate1.jl                   # Independent unmodified-SCF certification runner
│   ├── b5_reseed.jl                  # Continuation reseeding driver for stalled Zn supercells
│   ├── b5b_afm.jl                    # Spin-translation AFM-projected twin solver driver
│   └── b5b_tol.jl                    # Tolerance and convergence verification driver
├── src/
│   ├── benchmark_afm14/
│   │   └── build_structure.jl        # T'-structure Eu1.85Ce0.15CuO4 unit cell builder (I4/mmm)
│   └── ecco_zn_dilute/
│       ├── env/Project.toml          # Julia 1.13+ environment pinned to DFTK @ d4fc6185
│       ├── b1/                       # Coupled (rho, n) Anderson solver (coupled_solver.jl, common.jl, analysis.jl)
│       ├── b1r/                      # Shared reference utilities
│       ├── b2r/                      # Supercell AFM projector (afm_solver.jl), local observables & level alignment
│       ├── b3/                       # One-band vacancy Hartree-Fock model (hf_vacancy.jl)
│       ├── b4/                       # Supercell builders & series analysis
│       ├── b5/                       # Production workflow: cells_b5.jl, driver.jl, converge_fsm.jl (two-Fermi-level FSM),
│       │                             #   gates_b5.jl, kset_design.jl, analysis_b5.jl, bench.jl, affinity.jl, sizing_b5.jl
│       └── data/                     # Scalar-relativistic ONCVPSP PBE pseudopotentials (PseudoDojo): Cu, Eu, O, Zn
├── results/
│   ├── b5/                           # 23 verification_*.toml records, 11 observable card_*.toml files, local_*.csv,
│   │                                 #   full-FFT-grid spin-density maps (dmap_*.csv), sizing.csv, ksets.toml,
│   │                                 #   machine.toml, probe_*.toml, memtest_*.toml, bench_i9.csv
│   ├── b5_trials/                    # Fixed-spin-moment free-energy curve CSVs (c126 & c28 replay tests)
│   └── b4/                           # 37.5% reference card (card_c56_zn3_k2x2x2s_t003.toml)
├── logs/
│   ├── b5/                           # Verbatim driver, benchmark, verification, and per-job SCF timing/memory logs
│   ├── b5_trials/                    # Fixed-spin-moment and mixer/seed trial logs
│   └── solver_trials/                # Diagnostic AFM and continuation solver-trial logs
├── figures_and_analysis/
│   ├── data/                         # Extracted figure-ready .dat tables & timeline.tex used in the manuscript
│   └── scripts/                      # Portable Python & PowerShell scripts reproducing figure data from logs/ & results/
├── CITATION.cff                      # Machine-readable citation metadata (GitHub / Zenodo)
├── .zenodo.json                      # Zenodo deposit metadata
├── LICENSE                           # MIT (code) + CC BY 4.0 (data, logs, pseudopotentials)
└── SHA256SUMS.txt                    # Cryptographic integrity manifest
```

> **Note on raw wavefunction binaries (`.jld2`):** Binary wavefunction and checkpoint archives (~60.5 GB total across 72 `.jld2` files) are omitted to keep this archival package lightweight (~7 MB compressed). Every converged observable, verification residual, local charge/moment table, full-plane spin-density map (`dmap_*.csv`), and per-step SCF log is included, and any calculation can be regenerated from the Julia drivers and pseudopotentials provided here.

---

## Quick Start

### 1. Reproduce Performance, Memory, Scaling, and Timeline Analyses (Python 3 + NumPy)

No DFT re-execution is needed to reproduce every scaling fit, memory-model coefficient, wall-time accounting table, and plot dataset from the verbatim workstation logs:

```bash
cd figures_and_analysis/scripts
python parse_jobs.py perf
python analyse_perf.py ../reproduced_data
python analyse_perf2.py ../reproduced_data
```

On Windows PowerShell, you can also re-extract the SCF residual/moment histories and periodically tiled 2D spin-density maps directly from `logs/` and `results/`:

```powershell
.\extract_hist.ps1 -OutDir ..\reproduced_data
.\extract_dmap.ps1 -InCsv ..\..\results\b5\dmap_c126_zn1_kA_t003.csv -OutDat ..\reproduced_data\dmap_c126_kA.dat -Step 4 -HalfSpan 0.75
```

See [`figures_and_analysis/README.md`](figures_and_analysis/README.md) for a file-by-file mapping to manuscript figures and tables.

### 2. Instantiate the Julia / DFTK Environment

Tested with **Julia 1.13.3**, **DFTK 0.8.2 (fork commit `d4fc6185`)**, **Intel Core i9-13900K**, **64 GB DDR5-4800**, and **Windows 11 Pro** (also compatible with Linux workstations):

```bash
julia --project=src/ecco_zn_dilute/env -e 'using Pkg; Pkg.instantiate()'
```

Recommended threading environment for memory-bandwidth-bound desktop plane-wave runs (8 P-cores, 16 threads, 1 FFTW thread):

```bash
export JULIA_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export DFTK_FFTW_NUM_THREADS=1
```

Example: run the controlled first-SCF-step memory benchmark or inspect supercell sizing:

```bash
julia --project=src/ecco_zn_dilute/env src/ecco_zn_dilute/b5/sizing_b5.jl
julia --project=src/ecco_zn_dilute/env drivers/b5_memtest.jl
```

---

## Data Integrity

All source files, pseudopotentials, verification TOML records, and figure-ready datasets are checksummed in [`SHA256SUMS.txt`](SHA256SUMS.txt). To verify integrity:

```bash
sha256sum -c SHA256SUMS.txt
```

---

## Licensing & Attribution

- **Software & scripts** (`drivers/`, `src/**/*.jl`, `figures_and_analysis/scripts/`): Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Datasets, verification records, logs, and figure tables** (`results/`, `logs/`, `figures_and_analysis/data/`): Licensed under **CC BY 4.0**.
- **Pseudopotentials** (`Cu.upf`, `Eu.upf`, `O.upf`, `Zn.upf`): Scalar-relativistic ONCVPSP PBE pseudopotentials from [PseudoDojo](https://www.pseudo-dojo.org/) (v0.4/v0.5, van Setten *et al.*, *Comput. Phys. Commun.* **226**, 39 (2018); Hamann, *Phys. Rev. B* **88**, 085117 (2013)).

If you use this code or dataset, please cite the accompanying manuscript and this archive using [`CITATION.cff`](CITATION.cff).
