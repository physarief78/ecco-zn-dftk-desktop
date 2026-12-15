# Manual c126 sensitivity study

**Prepared on 12 December 2026. No job has been launched.** Static syntax inspection cannot establish runtime compatibility, convergence, peak memory, or the validity of a magnetic branch. No task is scheduled. The study is separate from the completed campaign, the manuscript and its public data.

## Question and design

Does the accepted one-Zn c126 state retain its local observables and cell moment when the sampled star changes at fixed cell geometry and charge? The reference is the archived, accepted kA solution. Each comparison requires its own Zn-free reference (twin) and one-Zn calculation. Using the same origin of substitution avoids relabelling the spin sublattices.

| Case | Fractional k representative | Gaussian width (Ha) | Purpose |
|---|---|---:|---|
| Original kA | (−5/12, −1/4, 0) | 0.003 | Existing reference only |
| sampling, labelled kC | (−3/8, −1/4, 0) | 0.003 | First pair, new star, same width |
| smearing, original kA | (−5/12, −1/4, 0) | 0.005 | Optional second pair to isolate width sensitivity |

The archived [candidate list](reference/kset_candidates_c126.csv) ranks the coordinate swap (−1/4, −5/12, 0) second. It has the same model spin split and moment response as kA to the printed precision. The later [selection rule](../ecco_b5/02_dftk/ecco_zn_dilute/b5/kset_design.jl#L513) excludes such mirrors. We retain the historical B label in [ksets.toml](reference/ksets.toml) and call the third-ranked candidate kC. It has different component magnitudes. It represents **one star** of an 8×8 grid with unit total weight, giving two spin-resolved blocks. Neither A nor C passed the one-band model's robustness screen. This is a sensitivity experiment. It cannot show dense-grid convergence or identify a ground state.

## How to start later

From PowerShell in the project root, after reviewing the inputs, explicitly request only the sampling pair.

```powershell
.\c126_followup\run_pair.ps1 sampling start
```

Keep the terminal open. The launcher runs the twin, then Zn and then the analysis in separate sequential Julia processes. It stops on any execution or verification failure. With no arguments, invalid arguments, another Julia process or an occupied production lock, it refuses to launch. There is no dry-run mode, queue or automatic retry. Use the same command after a normal interruption to resume a mixed checkpoint. Already verified members are checked again from their saved records and skipped. A failed or partial verification stops the launcher for inspection. Existing accepted results are never deliberately replaced.

After completion read `reports/sampling/comparison.csv` and `reports/sampling/complete.toml`. Consider the optional width test only if it will clarify the spin population or occupation tails. It requires the completed sampling receipt and a separate manual instruction.

```powershell
.\c126_followup\run_pair.ps1 smearing start
```

The optional case uses the original kA states. Its width differs from the primary calculation. Avoid pooling its results with the two sampling points. Neither command modifies the public gates, updates the manuscript or starts the other case.

## Inputs and isolation

* The copied solver, geometry builder and pseudopotentials live in workspace/. The small reference tables, candidate list and original verification records live in reference/. The full original wavefunctions are not duplicated.
* The only production inputs needed at run time are the existing Julia 1.13.3 env_i9 environment, its DFTK fork, the original c126 kA records and the two original scfres JLD2 files. Each member reads only its own kA density and Hubbard occupations, never the old orbitals. The script checks file sizes and timestamps for the large binaries. These checks cannot detect all content changes. It checks the original summaries and verifications against the copied records. inputs.sha256 protects the small snapshots, worker, launcher, environment files and DFTK source against accidental drift.
* Local outputs go to workspace/ecco_zn_dilute/data/b5 and workspace/ecco_zn_dilute/results/b5. The copied project writes its own auxiliary directories. A separate local lock uses the same Windows mutex name as production. Do not move individual inputs or combine this tree with another experiment.
* Both cases use PBE+U, U = 7 eV on Cu, a 40 Ha cut-off, 0.15 added electrons per formula unit, the same Gaussian smearing convention, 192×192×75 FFT grid and the same cell geometry. Explicit adaptive band factors 1.05 and 1.20 select the model-based route to reproduce the reference count of 705. A changed count stops the comparison for review.

## Verification and resource limits

| Setting | Twin | Zn |
|---|---|---|
| Symmetry | AFM projection, followed by unrestricted release | Unconstrained throughout, no AFM projection or fixed spin |
| Joint density / Hubbard limits | 1e-8 / 1e-9 | 1e-7 / 1e-7 |
| Ordinary density / occupation-change limits | 1e-7 / 1e-7 plus raw release check | 5e-6 / 1e-4 |
| Ordinary verification cap | 1 step | 6 steps |
| Damping | 0.30 | 0.30 |
| Anderson history / GMRES | Original twin defaults | 20 / relative tolerance 1e-6, maximum 40 iterations |
| Joint iteration cap | 60 | 60 |

The 60-step Zn allowance is a new planning choice for a different sampling point. The short production refinement had a 30-step cap. The inherited stall guard starts at step 40 and mixed checkpoints are retained on a stall. Failure is informative. Do not loosen limits automatically. A single continuation branch can favour the starting magnetic state. A competing seed would be a separate investigation.

The launcher is for the original Windows i9 workstation. It requests 16 Julia and BLAS threads, one FFT thread, affinity 0xFFFF, per-block garbage collection and a 42G heap hint. It checks 45 GiB of available RAM, 50 GiB of commit headroom and 15 GiB of disk space before each stage. These conservative starting thresholds are operational choices. The SCF checks a 5 GiB free-memory floor at callback boundaries. The heap hint is advisory and the checks cannot prevent a transient peak. Analysis loads the two results sequentially. It has no per-iteration memory guard.

## Reading the results

Logs are under logs/sampling or logs/smearing. Each stage has a separate timestamped .log and .err. Look for JOINT_RES, SPIN_DIAG, STEP_WALL_S, VERIFY_RESULT and FOLLOWUP_END. The script publishes reports/CASE/comparison.csv and a complete.toml receipt only after checking the matching pair, analysis files and numerical fields. The receipt records the SHA-256 of the comparison and the sensitivity failures. A completed comparison may contain failed thresholds.

| Quantity | Absolute difference limit |
|---|---:|
| Zn sphere excess charge | 0.02 e |
| Aligned Zn–Cu level | 0.05 eV |
| Each Cu-class absolute moment and mean twin Cu moment | 0.01 μB |
| Net moment per Zn | 0.05 μB |
| Doped spin-up population | 0.02 e |

These match the existing B5 pair checks. Differences are new case minus original kA. Zn 3d count, Zn moment, spin-down population, spin-down edges and changes from each matched twin are descriptive. Spin split and magnetisation are algebraically related. If an individual observable exceeds its limit, retain the numerical spread and investigate that observable. Agreement at two stars establishes only the observed two-point sensitivity.
