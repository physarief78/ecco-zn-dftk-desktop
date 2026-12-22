# Plane-Wave DFT+$U$ Reproducibility Package: Zn-Substituted $\mathrm{Eu}_{1.85}\mathrm{Ce}_{0.15}\mathrm{CuO}_4$ in DFTK (`v1.2.0`)

[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-blue.svg)](LICENSE)

This repository is the reproducibility archive (**`v1.2.0`**) accompanying the manuscript:

> **Memory-efficient orbital initialisation and restart verification for magnetic plane-wave DFT+$U$ supercells**  
> Muhammad Arief Mulyana, Daffa Syafiq Shiddiq, Budi Adiperdana\*, and Risdiana  
> *Department of Physics, Faculty of Mathematics and Natural Sciences, Universitas Padjadjaran, Sumedang 45363, West Java, Indonesia*  
> (\*Corresponding author: `budi.adiperdana@phys.unpad.ac.id`)  
> Preprint: [arXiv:2612.17003](https://arxiv.org/abs/2612.17003)

The DOI [10.5281/zenodo.25084044](https://doi.org/10.5281/zenodo.25084044) always resolves to the latest version of this archive.

Release **`v1.2.0`** adds the isolated orbital-transfer benchmark (`followup/orbital_transfer/`), the restart ratios of all 27 accepted calculations (`review/restart_ratios.csv`) and the revised figures of the current manuscript (`figures_and_analysis/revised/`). It contains no new or changed DFT results: every data, log and code file of `v1.1.0` (`10.5281/zenodo.25270018`) is unchanged.

The manuscript calls the 23 accepted calculations the *main series*. File names and earlier notes in this archive call them the *campaign*. The numbering of the supplementary tables has also changed since `v1.1.0`:

| In `followup/refill.py` and the `v1.1.0` notes | In the current supplement |
|---|---|
| Table 3 (main article) | Table 3 |
| Table S10 | Table S11 |
| Table S11 | Table S12 |
| Table S12 | Table S13 |

Release `v1.1.0` superseded `v1.0.0` (`10.5281/zenodo.25084045`) by integrating all 126-atom follow-up calculations (`kC` sampling star and $\sigma=0.005$~Ha broadening), spin-resolved spectra and the `followup/refill.py` occupation audit, portable warm-start densities, matched regeneration drivers, the corrected fixed-spin diagnostic CSV, and all standalone TikZ/PGFPlots figure sources and submitted vector PDFs into one self-contained archive. See [`CHANGELOG.md`](CHANGELOG.md) for a detailed summary of additions and provenance notes.

---

## Companion DFTK Fork

The underlying plane-wave DFT+$U$ calculations use our public fork of [DFTK.jl](https://github.com/JuliaMolSim/DFTK.jl):

- **Branch:** [`physarief78/DFTK.jl` (`fractional-electrons`)](https://github.com/physarief78/DFTK.jl/tree/fractional-electrons)
- **Baseline revision (28–112-atom series, before the memory fix):** `17818135a2adc2cac0ba3e19b6626d8cb4cbd3fb`
- **Public snapshot with non-integer electron counts and first-step `src/interpolation.jl` memory fix (126-atom extension):** [`d4fc61858ba1d1112a317bd8de85d01996978c99`](https://github.com/physarief78/DFTK.jl/tree/d4fc61858ba1d1112a317bd8de85d01996978c99)
- **Follow-up snapshot:** `followup/ecco_b5/DFTK.jl-ecco/` preserves the exact local DFTK source tree used for the four 126-atom follow-up runs together with its MIT licence, workstation manifest (`followup/ecco_b5/02_dftk/ecco_zn_dilute/env_i9/`), and 141-file SHA-256 input manifest (`followup/c126_followup/inputs.sha256`). It differs from public commit `d4fc6185` only in `src/terms/magnetic.jl` (unused in these zero-field calculations).

`src/ecco_zn_dilute/env/Project.toml` pins DFTK directly to commit `d4fc6185` via Julia's `[sources]` table.

---

## Repository Layout

```text
.
├── drivers/                          # Campaign workflow drivers + *_matched.jl regeneration drivers
├── src/
│   ├── benchmark_afm14/              # T'-structure Eu1.85Ce0.15CuO4 unit cell builder (I4/mmm)
│   └── ecco_zn_dilute/
│       ├── env/ & env_i9/            # Julia 1.13.3 project & workstation manifest snapshots
│       ├── b1/, b1r/, b2r/, b3/, b4/, b5/  # Coupled (rho, n), AFM, one-band, FSM & verification code
│       └── data/                     # PseudoDojo ONCVPSP pseudopotentials + campaign warm-start JLD2 seeds
├── results/
│   ├── b1r/, b2r/, b4/               # Host, small-cell and 37.5% Zn control cards
│   ├── b5/                           # 23 verification_*.toml records, 11 card_*.toml files, local_*.csv,
│   │                                 #   full-FFT-grid spin-density maps (dmap_*.csv), probes & benchmarks
│   └── b5_trials/                    # Fixed-spin-moment free-energy curve CSVs
├── logs/                             # Verbatim campaign SCF timing, memory and solver-trial logs
├── review/                           # Restart ratios (restart_ratios.csv) and FSM residual correction (fsm_curve_c126_corrected.csv)
├── followup/                         # Four 126-atom follow-up runs (kC and sigma = 0.005 Ha) and transfer benchmark:
│   ├── orbital_transfer/             # Isolated orbital-transfer benchmark (Table S4): script, 288 samples, check script
│   ├── README.md                     # Detailed provenance and verification guide
│   ├── refill.py                     # Standard-library Python audit of Tables 3, S11 and S12
│   ├── refill_results.txt            # Expected reference output of refill.py
│   ├── portable/                     # Three spin-resolved spectra (CSV) + portable kA warm starts (rho.bin, hubbard.bin)
│   ├── c126_followup/                # Driver, logs, verification records, comparison tables, 141-file inputs.sha256
│   └── ecco_b5/                      # Exact local DFTK source tree and Julia manifest used for follow-ups
├── figures_and_analysis/
│   ├── *.tex                         # Standalone TikZ/PGFPlots sources for all manuscript, supplement & GA figures
│   ├── revised/                      # Revised sources, data and PDFs for the current manuscript (v1.2.0)
│   ├── submitted/                    # Compiled vector PDFs of the v1.1.0 manuscript and supplement
│   ├── data/                         # Figure-ready .dat tables (including fu_*.dat for Fig. S4) and timeline.tex
│   └── scripts/                      # Portable Python and PowerShell log/data extraction scripts
├── CHANGELOG.md                      # Additions per release, FSM correction & matched regeneration notes
├── CITATION.cff                      # Machine-readable citation metadata
├── .zenodo.json                      # Zenodo deposit metadata
├── LICENSE                           # MIT (code) + CC BY 4.0 (data, logs, pseudopotentials)
└── SHA256SUMS.txt                    # Unified SHA-256 integrity manifest for all release files
```

> **Note on raw orbital binaries:** Multi-gigabyte wavefunction orbital archives (~60.5 GB total) are omitted. Every converged observable, verification record, local charge/moment table, full-plane spin-density map, per-step SCF log, spin-resolved follow-up spectrum, and compact density/occupation warm-start seed is included.

---

## Quick Start

### 1. Check Table S4 and the 126-Atom Follow-Up Comparisons and Occupation Analysis (Python 3.11+, stdlib only)

The first script recomputes Table S4 from the 288 raw samples of the orbital-transfer benchmark:

```bash
python followup/orbital_transfer/summarise.py
```

No Julia installation or DFT re-execution is needed to verify all 141 recorded input hashes, Tables 3 and S12 comparison scores (9/9 within limits for `kC`, 7/9 for $\sigma=0.005$~Ha), fixed-spectrum refilling fractions (`76.4%` and `91.1%`), and the atomic-sphere partition of Table S13:

```bash
python followup/refill.py
```

Compare stdout against [`followup/refill_results.txt`](followup/refill_results.txt).

### 2. Reproduce Campaign Performance, Memory, Scaling, and Timeline Analyses (Python 3 + NumPy)

```bash
cd figures_and_analysis/scripts
python parse_jobs.py perf
python analyse_perf.py ../reproduced_data
python analyse_perf2.py ../reproduced_data
```

See [`figures_and_analysis/README.md`](figures_and_analysis/README.md) for the figure-to-file map and standalone LaTeX build instructions.

### 3. Instantiate the Julia / DFTK Environment (Optional DFT Regeneration)

Tested with **Julia 1.13.3**, **DFTK 0.8.2**, **Intel Core i9-13900K**, **64 GB DDR5-4800**, and **Windows 11 Pro**:

```bash
julia --project=src/ecco_zn_dilute/env -e 'using Pkg; Pkg.instantiate()'
```

Recommended threading environment for memory-bandwidth-bound desktop plane-wave runs (8 P-cores, 16 threads, 1 FFTW thread):

```bash
export JULIA_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export DFTK_FFTW_NUM_THREADS=1
```

For matched band-buffer regeneration matching Table 1 (`627` bands at `c112`, `705` bands at `c126`), see the `*_matched.jl` driver notes in [`CHANGELOG.md`](CHANGELOG.md) and [`followup/README.md`](followup/README.md).

---

## Data Integrity

Every file in this release is checksummed in [`SHA256SUMS.txt`](SHA256SUMS.txt):

```bash
sha256sum -c SHA256SUMS.txt
```

---

## Licensing & Attribution

- **Software & scripts** (`drivers/`, `src/**/*.jl`, `followup/**/*.jl`, `followup/*.py`, `figures_and_analysis/scripts/`): Licensed under the **MIT License** (see [`LICENSE`](LICENSE); the bundled DFTK source retains its upstream MIT licence in `followup/ecco_b5/DFTK.jl-ecco/LICENSE`).
- **Datasets, verification records, logs, spectra, and figure tables** (`results/`, `logs/`, `review/`, `followup/portable/`, `figures_and_analysis/data/`): Licensed under **CC BY 4.0**.
- **Pseudopotentials** (`Cu.upf`, `Eu.upf`, `O.upf`, `Zn.upf`): Scalar-relativistic ONCVPSP PBE pseudopotentials from [PseudoDojo](https://www.pseudo-dojo.org/) (v0.4/v0.5, van Setten *et al.*, *Comput. Phys. Commun.* **226**, 39 (2018); Hamann, *Phys. Rev. B* **88**, 085117 (2013)).

If you use this code or dataset, please cite the accompanying manuscript and this archive using [`CITATION.cff`](CITATION.cff).
