# Figures and Analysis Scripts

All scripts in `scripts/` read strictly read-only from `../../logs/` and `../../results/` using portable relative paths and write derived plot tables to the output folder you specify. Pre-extracted figure tables matching the published manuscript and supplement are archived in `data/` (including the four 126-atom follow-up histories `fu_*.dat`).

## Standalone Figure Sources (`v1.1.0`)

Each `.tex` file in this directory compiles standalone with `pdfLaTeX` (with `data/` present in the working directory), e.g.:

```bash
pdflatex -interaction=nonstopmode -halt-on-error fig7_split.tex
```

The submitted vector PDFs matching the manuscript and supplement are stored in `submitted/`.

| COMMAT figure | TeX stem | Inputs |
|---|---|---|
| Figure 1 | `fig1_cells` | Explicit coordinates and in-plane repeats |
| Figure 2 | `fig3_memory` | `perf_memory.dat`, `perf_extrap.dat`, model in Eq. (16) |
| Figure 3 | `fig4_c126` | `c126_*.dat`, `c126_fsm_curve.dat`, `cert_ratio.dat` |
| Figure 4 | `fig6_dmap` | `dmap_c28_k6.dat`, `dmap_c56_k4.dat`, `dmap_c112_kA.dat`, `dmap_c126_kA.dat` |
| Figure 5 | `fig7_split` | Embedded points from Zn cards, Table 3 follow-ups and one-band model |
| Figure S1 | `fig2_cost` | `perf_steps.dat` |
| Figure S2 | `figS1_timeline` | `timeline.tex` |
| Figure S3 | `fig5_conv` | `c56_*.dat`, `c112_*.dat` |
| Figure S4 | `figS4_followup` | `fu_twin_kC.dat`, `fu_zn_kC.dat`, `fu_twin_s5.dat`, `fu_zn_s5.dat` |
| Graphical abstract | `graphical_abstract` | `perf_extrap.dat`, `c126_*.dat`, `dmap_c126_kA.dat` |

## Revised Figures (`v1.2.0`)

`revised/` holds the figures of the current manuscript. The sources there compile in that directory with their own `data/` folder, and `revised/pdf/` contains the final PDFs under their manuscript names.

| Manuscript figure | Source | Change from `v1.1.0` |
|---|---|---|
| Figure 1 | `fig1_cells.tex` | None |
| Figure 2 | `revised/fig3_memory.tex` | Labels: original and revised routine |
| Figure 3 | `revised/fig4_c126.tex` | Cumulative joint steps, check positions, recorded restart values |
| Figure 4 | `revised/fig6_dmap.tex` | Diverging colour scale, black Zn markers |
| Figure 5 | `revised/fig7_split.tex` | Label positions |
| Figure S1 | `fig2_cost.tex` | None |
| Figure S2 | `revised/figS1_timeline.tex` | Labels |
| Figure S3 | `fig5_conv.tex` | None |
| Figure S4 | `figS4_followup.tex` | None |

Two data tables differ from those in `data/`. In `revised/data/c126_prod2.dat` only the step index changed: it now continues from 265 to 280. In `revised/data/cert_ratio.dat` the values of the accepted main-series calculations come from the verification records instead of rounded logs.

## Data Extraction Pipeline

1. **Parse all workstation SCF logs (`parse_jobs.py`):**
   ```bash
   cd scripts
   python parse_jobs.py perf
   ```
   Generates `perf/sections.csv` and `perf/steps.csv` from `logs/b5/jobs/`, `logs/b5_trials/`, and `logs/solver_trials/`.

2. **Fit SCF step cost, size scaling ($N^{2.75}$), and steady/peak memory models (`analyse_perf.py`):**
   ```bash
   python analyse_perf.py ../reproduced_data
   ```
   Reproduces `perf_steps.dat` (Fig. S1b), `perf_memory.dat` (Fig. 2a), and `cert_ratio.dat` (Fig. 3d).

3. **Compute campaign wall-time accounting, extrapolation curves, and timeline (`analyse_perf2.py`):**
   ```bash
   python analyse_perf2.py ../reproduced_data
   ```
   Reproduces `perf_extrap.dat` (Fig. 2b), `timeline.tex` (Fig. S2), and campaign wall-time accounting printed to stdout.

4. **Extract SCF residual/moment histories and 2D CuO$_2$ spin-density maps (`extract_hist.ps1`, `extract_dmap.ps1`):**
   - `extract_hist.ps1`: Extracts `c56_*.dat`, `c112_*.dat`, and `c126_*.dat` (Figs. 3 and S3).
   - `extract_dmap.ps1`: Subsamples (and optionally periodically tiles via `-HalfSpan 0.75` for $45^\circ$-rotated `c56` and `c126`) the full-FFT-grid `results/b5/dmap_*.csv` files into `dmap_*.dat` (Fig. 4).
