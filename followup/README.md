# 126-atom follow-up records

This supplement contains two matched pairs completed on 14–15 December 2026. kC changes the sampling star at 0.003 Ha. The width test retains kA and uses 0.005 Ha. Each pair continues from the corresponding accepted kA twin and one-Zn reference at 0.003 Ha. The four runs are separate from the campaign ledger.

## Audit with saved data

From this directory, run `python refill.py` with Python 3.11 or later. The standard library is sufficient. The script reads files relative to its own location and prints to standard output. It does not launch Julia or alter the archive. Compare the output with [refill_results.txt](refill_results.txt). All inputs required for the follow-up audit are included in this release alongside the historical campaign and figure sources.

| Manuscript evidence | Included files |
|---|---|
| Reference cells, probes and star selection | [c126_followup/reference](c126_followup/reference) |
| Table S10 and Figure S4 | [Job summaries, verification records and local tables](c126_followup/workspace/ecco_zn_dilute/results/b5), [launcher and worker logs](c126_followup/logs) |
| Tables 3 and S11 | [Star comparison](c126_followup/reports/sampling/comparison.csv), [width comparison](c126_followup/reports/smearing/comparison.csv) and complete.toml alongside each |
| Table S12a,b and the kC two-edge estimate | [Three spin-resolved spectra](portable) and [refill.py](refill.py) |
| Table S12c | [Reference atomic spheres](reference_local.csv) and [wider-width spheres](c126_followup/workspace/ecco_zn_dilute/results/b5/local_c126_zn1_kA_t005.csv) |
| Methods and provenance | [Original manifest](c126_followup/inputs.sha256), [driver](c126_followup/worker.jl), [analysis](c126_followup/records.jl), [environment](ecco_b5/02_dftk/ecco_zn_dilute/env_i9), [local DFTK](ecco_b5/DFTK.jl-ecco) |

The calculation logs preserve the scientific values. Copies in this archive replace workstation and account names and absolute project paths with generic labels. Text encoding and line endings in these log copies have been normalised. The run input manifest is unchanged. It covers 141 files, including 109 Julia files under DFTK src. The extra source documentation, extensions and licence are supplied alongside them. The older local code stamp in the logs identifies a base revision. The actual inputs are identified by the hashes. For example, src/terms/magnetic.jl differs from the [public interpolation revision](https://github.com/physarief78/DFTK.jl/tree/d4fc61858ba1d1112a317bd8de85d01996978c99). No physical effect is inferred from this difference.

The script checks both comparison digests, all 36 signed and absolute differences, thresholds and outcomes. Expect 9/9 scored quantities within tolerance for sampling and 7/9 for width. The latter exceeded the moment and spin-up thresholds. The other nine rows per comparison are descriptive. The script checks the recorded comparisons without regenerating orbitals or projections.

Each spectrum lists 705 bands per spin at a single star of unit weight. Energies, Fermi energies and Gaussian widths are in Hartree. Occupations and electron counts are in electrons. The k coordinates are reduced. Each channel contributes one electron per fully occupied level. For each saved spectrum and each width the script bisects the common chemical potential until the summed Gaussian occupations reproduce 1173.7 electrons within 1e−9. It recovers both self-consistent moments and evaluates the difference between the two widths for each fixed spectrum. The two ratios are 76.4% and 91.1% of the self-consistent change. For the sphere partition the script subtracts the reference Zn-cell m_zn from its counterpart at 0.005 Ha, grouping by class. The interstitial term is the cell change minus the sum over spheres.

## Optional regeneration inputs

[export_records.py](export_records.py) records how the portable arrays and spectra were extracted from the retained JLD2 results with h5py and NumPy. It reads selected datasets only. Repeating the export requires the original result files, which contain multi-gigabyte orbitals. All arrays needed for the analysis above are already included.

The two folders under [portable](portable) contain the actual density and Hubbard occupations read by the original warm-start routine for the twin and Zn reference. They are the accepted kA states, distinct from intermediate Anderson iterates. Each metadata.json lists the species, fractional positions, lattice in bohr, FFT dimensions, grid volume element, reduced k coordinate, width, cutoff, electron count, spin populations and SHA-256 values. Keep all three files in each directory together.

The binaries are headerless little-endian data. In NumPy use the dtype and C-order shape in the metadata with numpy.fromfile followed by reshape. In Julia on a little-endian machine the same data have the following layout.

| File | Julia array and dimensions |
|---|---|
| rho.bin | Float64, (192, 192, 75, 2), density per bohr cubed, up then down |
| hubbard.bin | ComplexF64, (5, 5, 2, nCu, nCu), row, column, spin, Cu site i, Cu site j. Each complex number stores its real then imaginary part. nCu is 18 for the twin or 17 for Zn. |

For an independent regeneration in an isolated working tree, validate the file hashes and the density integral against the metadata. The following conversion example produces the four fields expected by ECCOB1R.read_warm. It is provided for inspection and has not been executed in Julia.

~~~julia
using JLD2
function save_seed(dir, out, nCu)
    nCu in (17,18) || error("unexpected Cu count")
    ispath(out) && error("choose a new output file")
    fft = (192,192,75)
    rho = read!(joinpath(dir, "rho.bin"), Array{Float64}(undef,fft...,2))
    blocks = read!(joinpath(dir, "hubbard.bin"),
                   Array{ComplexF64}(undef,5,5,2,nCu,nCu))
    n = [blocks[:,:,s,i,j] for s=1:2, i=1:nCu, j=1:nCu]
    JLD2.jldsave(out; ρ=rho, hubbard_n=[n], fft_size=fft, Ecut=40.0)
end
~~~

Use a new study directory and a separate driver to pass the slim warm file for the corresponding species to the same-cell initialisation routine. Reuse the settings in followup_config from worker.jl and the matching environment. For each pair generate the twin first, then the Zn result, then analyse with the matching local twin. Keep the new results separate and compare them with the supplied verification criteria. Restrict threads and memory appropriately for the target machine. The original [launcher notes](c126_followup/README.md) describe the historical workstation. The archived launcher checks for completed jobs and the sizes and timestamps of the original full production binaries. It will reject replacement files. Leave the original records and checks intact. The portable states support new initialisations without orbital files. They do not guarantee the exact iteration history or a unique magnetic branch.

