# Isolated orbital-transfer benchmark

Code and measurements for Section S4 and Table S4 of the supplement. The benchmark compares the two transfer paths of `interpolate_kpoint` in the DFTK fork with the full-grid staging of DFTK 0.8.2. It uses small synthetic orbital blocks and one CPU thread. It runs no SCF iterations and is separate from the DFT calculations in this archive.

## Files

| File | Content |
|---|---|
| `transfer_benchmark.jl` | Benchmark script, unchanged from the recorded run |
| `transfer_run_9ngZUg/samples.csv` | 288 measurements: 12 cases, 12 paired repetitions, two methods |
| `transfer_run_9ngZUg/summary.csv` | Medians, interquartile ranges and accuracy checks for the 12 cases |
| `transfer_run_9ngZUg/metadata.toml` | Versions, random seed and SHA-256 digests of the sources |
| `summarise.py` | Recomputes Table S4 from `samples.csv` (Python standard library) |

`opposite_spin`, `partial_forward` and `partial_reverse` are the rows Copy, Forward and Reverse of Table S4. The column `position` gives the order of the two methods within a pair. Cells with sides of 10 and 14 bohr use grids of 24^3 and 32^3 points. Times and allocated bytes include the QR step.

## Check the table

```bash
python followup/orbital_transfer/summarise.py
```

## Repeat the measurement

The script reads the DFTK source and the Julia environment from `followup/ecco_b5/`, which this archive already contains. It checks the digest of `src/interpolation.jl` before it starts, so keep the original line endings. It needs Julia 1.13.3. From the root of the archive:

```bash
julia +1.13.3 --startup-file=no --project=followup/ecco_b5/02_dftk/ecco_zn_dilute/env_i9 -e "using Pkg; Pkg.instantiate()"
julia +1.13.3 --startup-file=no --threads=1 --project=followup/ecco_b5/02_dftk/ecco_zn_dilute/env_i9 followup/orbital_transfer/transfer_benchmark.jl --run
```

Each run writes a new `transfer_run_*` folder. The recorded run used Windows 11 and single-threaded OpenBLAS. Times vary between machines and repetitions; the allocation savings vary much less.
