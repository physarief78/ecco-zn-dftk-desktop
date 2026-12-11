# Figures and Analysis Scripts

All scripts in `scripts/` read strictly read-only from `../../logs/` and `../../results/` using portable relative paths and write derived plot tables to the output folder you specify. Pre-extracted tables matching the published manuscript figures are archived in `data/`.

## Pipeline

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
   Reproduces `perf_steps.dat` (Fig. 2b), `perf_memory.dat` (Fig. 3a), and `cert_ratio.dat` (Fig. 4d).

3. **Compute campaign wall-time accounting, extrapolation curves, and timeline (`analyse_perf2.py`):**
   ```bash
   python analyse_perf2.py ../reproduced_data
   ```
   Reproduces `perf_extrap.dat` (Fig. 3b & Table 12), `timeline.tex` (Supplementary Material Fig. S1), and Table 5 wall-time accounting printed to stdout.

4. **Extract SCF residual/moment histories and 2D CuO$_2$ spin-density maps (`extract_hist.ps1`, `extract_dmap.ps1`):**
   - `extract_hist.ps1`: Extracts `c56_*.dat`, `c112_*.dat`, and `c126_*.dat` (Figs. 4 and 5).
   - `extract_dmap.ps1`: Subsamples (and optionally periodically tiles via `-HalfSpan 0.75` for $45^\circ$-rotated `c56` and `c126`) the full-FFT-grid `results/b5/dmap_*.csv` files into `dmap_*.dat` (Fig. 6).
