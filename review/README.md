# Derived checks

| File | Content |
|---|---|
| `restart_ratios.csv` | Final joint residuals, first restart residuals, assigned limits and the ratio A_rho for the 23 accepted main-series and four follow-up calculations |
| `fsm_curve_c126_corrected.csv` | Final raw residuals of the fixed-spin points (added in v1.1.0, see `CHANGELOG.md`) |

In `restart_ratios.csv` the columns `log_in_v1.1.0` and `record_in_v1.1.0` give the log and the verification record of each calculation. Both paths are relative to the root of the archive and are unchanged in v1.2.0. A_rho is the density residual of the first ordinary restart step divided by the final joint density residual. The three Boolean columns apply the common bounds of 1e-8, 1e-8 and 1e-7. All three are met by 20 of the 23 main-series calculations and two of the four follow-ups.
