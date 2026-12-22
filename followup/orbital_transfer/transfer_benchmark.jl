# Manual CPU microbenchmark for the two collinear paths of interpolate_kpoint.
# No SCF, pseudopotentials, production checkpoints or job launchers are involved.
abspath(PROGRAM_FILE) == abspath(@__FILE__) || error("Run as a standalone script only")
ARGS == ["--run"] || error("Explicit --run is required. See README.md.")
VERSION == v"1.13.3" || error("Use the project's Julia 1.13.3 environment")
Threads.nthreads() == 1 || error("Start Julia with --threads=1")

using SHA, TOML, LinearAlgebra, Random, Statistics
const BASE = normpath(joinpath(@__DIR__, "..", "ecco_b5"))
const ENV_DIR = joinpath(BASE, "02_dftk", "ecco_zn_dilute", "env_i9")
const FORK = joinpath(BASE, "DFTK.jl-ecco")
const INTERP = joinpath(FORK, "src", "interpolation.jl")
const EXPECTED = "c1205be10a248e7d82f9cabae36368bb5e41550a8a32258f4b9f5af91d68b42b"
digest(path) = bytes2hex(sha256(read(path)))
realpath(Base.active_project()) == realpath(joinpath(ENV_DIR, "Project.toml")) ||
    error("Unexpected project. See README.md.")
digest(INTERP) == EXPECTED || error("Interpolation source changed. Review before benchmarking.")
import DFTK
realpath(pkgdir(DFTK)) == realpath(FORK) || error("Unexpected DFTK package path")
const REPS = 12
const TOL = 1e-11
const SEED = 20261221

# Dense scatter/gather, as in DFTK v0.8.2 src/interpolation.jl:86-104,
# specialised to two distinct blocks on the same basis. Use the fork's QR for both.
function dense_raw(x, basis, src, dst)
    output = similar(x, length(DFTK.G_vectors(basis, dst)), size(x, 2)) .= 0
    stage = similar(x, length(DFTK.G_vectors(basis)), size(x, 2)) .= 0
    stage[src.mapping, :] .= x
    output .= @view stage[dst.mapping, :]
    output
end
function dense(x, basis, src, dst)
    src == dst && error("A same-object shortcut would invalidate the comparison")
    @assert size(x, 1) == length(DFTK.G_vectors(basis, src))
    DFTK.ortho_qr(dense_raw(x, basis, src, dst))
end
revised(x, basis, src, dst) = DFTK.interpolate_kpoint(x, basis, src, basis, dst)

# The public transfer returns only the orthonormalised matrix. This diagnostic
# mirrors its CPU gather with the actual fork index helper, outside all timings.
function gather_raw(x, src, dst)
    src.mapping == dst.mapping && return copy(x)
    idx = DFTK._kpoint_mapping_indices(src, dst)
    out = similar(x, length(idx), size(x, 2))
    for b in axes(x, 2), j in eachindex(idx)
        i = idx[j]
        out[j, b] = iszero(i) ? zero(eltype(x)) : x[i, b]
    end
    out
end

function validate(x, basis, src, dst, same)
    @assert src != dst && (src.mapping == dst.mapping) == same
    @assert (src.coordinate == dst.coordinate) == same
    @assert (src.spin != dst.spin) == same
    # Independent oracle keyed by integer G triples, without FFT linear indices.
    from = Dict(Tuple(g) => i for (i, g) in enumerate(src.G_vectors))
    indices = [get(from, Tuple(g), 0) for g in dst.G_vectors]
    missing_rows = findall(iszero, indices)
    shared = length(indices) - length(missing_rows)
    if same
        @assert shared == size(x, 1) == length(indices)
    else
        @assert 0 < shared < min(length(indices), size(x, 1))
    end
    @assert shared >= size(x, 2)
    target = zeros(eltype(x), length(indices), size(x, 2))
    for (j, i) in enumerate(indices)
        if i > 0
            target[j, :] = x[i, :]
        end
    end
    @assert rank(target) == size(x, 2)
    ref = dense_raw(x, basis, src, dst)
    got = gather_raw(x, src, dst)
    @assert ref == target && got == target
    @assert all(iszero, view(got, missing_rows, :))
    a = dense(x, basis, src, dst)
    b = revised(x, basis, src, dst)
    @assert size(a) == size(b) == size(target)
    @assert !Base.mightalias(b, x)
    ortho = max(norm(a' * a - I), norm(b' * b - I))
    # Principal subspace residual, avoiding any nPW by nPW projector.
    subspace = norm(b - a * (a' * b)) / norm(b)
    coverage = norm(target - b * (b' * target)) / norm(target)
    zero_error = norm(view(b, missing_rows, :))
    @assert maximum((ortho, subspace, coverage, zero_error)) <= TOL
    (; shared, absent=length(missing_rows), pre_qr_error=norm(got - ref),
       ortho, subspace, coverage, zero_error)
end

function sample(f::F, x, basis, src, dst) where {F}
    GC.gc(true)
    r = @timed f(x, basis, src, dst)
    # Force use of the result outside the measured interval.
    @assert isfinite(norm(r.value))
    (; seconds=r.time, bytes=r.bytes, gc_seconds=r.gctime)
end
row(io, xs...) = println(io, join(xs, ','))
function benchmark_case(raw, summary, basis, src, dst, name, side, bands, x)
    original = copy(x)
    v = validate(x, basis, src, dst, name == "opposite_spin")
    stage_bytes = prod(basis.fft_size) * bands * sizeof(eltype(x))
    times = zeros(REPS, 2)
    alloc = zeros(Int, REPS, 2)
    for f in (dense, revised)
        sample(f, x, basis, src, dst)  # warm the timed wrappers
    end
    for repetition in 1:REPS
        order = isodd(repetition) ? (1, 2) : (2, 1)
        for (position, col) in enumerate(order)
            t = col == 1 ? sample(dense, x, basis, src, dst) :
                           sample(revised, x, basis, src, dst)
            times[repetition, col] = t.seconds
            alloc[repetition, col] = t.bytes
            row(raw, side, bands, name, repetition, position, col == 1 ? "dense" : "fork",
                t.seconds, t.bytes, t.gc_seconds)
        end
    end
    @assert x == original
    tm = [median(times[:, i]) for i in 1:2]
    ab = [median(alloc[:, i]) for i in 1:2]
    spread = [quantile(times[:, i], 0.75) - quantile(times[:, i], 0.25) for i in 1:2]
    row(summary, side, bands, name, join(basis.fft_size, "x"), length(src.mapping),
        length(dst.mapping), v.shared, v.absent, stage_bytes, v.pre_qr_error, v.ortho,
        v.subspace, v.coverage, v.zero_error, tm[1], tm[2], spread[1], spread[2],
        ab[1], ab[2], ab[1] - ab[2], tm[1] / tm[2])
    flush(raw)
    flush(summary)
end

function run_suite(raw, summary)
    println(raw, "side_bohr,bands,case,rep,position,method,seconds,julia_bytes,gc_seconds")
    println(summary, "side_bohr,bands,case,fft,pw_in,pw_out,shared,absent,stage_bytes,pre_qr_error,orthogonality_error,subspace_error,coverage_error,zero_row_error,dense_s,fork_s,dense_iqr_s,fork_iqr_s,dense_bytes,fork_bytes,bytes_saved,time_ratio_dense_over_fork")
    for (side, grid) in ((10, 24), (14, 32))
        lattice = side * Matrix{Float64}(I, 3, 3)
        model = DFTK.Model(lattice; n_electrons=2, terms=[DFTK.Kinetic()],
                           spin_polarization=:collinear, symmetries=false)
        kgrid = DFTK.ExplicitKpoints([[0.0, 0.0, 0.0], [0.375, 0.25, 0.125]])
        basis = DFTK.PlaneWaveBasis(model; Ecut=6.0, kgrid, supersampling=2.0,
                                    fft_size=(grid, grid, grid))
        ks = basis.kpoints
        @assert length(ks) == 4
        gamma = only(k for k in ks if k.spin == 1 && all(iszero, k.coordinate))
        other = only(k for k in ks if k.spin == 1 && !all(iszero, k.coordinate))
        down = only(k for k in ks if k.spin == 2 && all(iszero, k.coordinate))
        for bands in (8, 32)
            for (name, src, dst) in (("opposite_spin", gamma, down),
                                      ("partial_forward", gamma, other),
                                      ("partial_reverse", other, gamma))
                rng = Xoshiro(SEED + 1000 * side + bands + (src === other ? 100 : 0))
                x = DFTK.ortho_qr(randn(rng, ComplexF64, length(src.mapping), bands))
                benchmark_case(raw, summary, basis, src, dst, name, side, bands, x)
            end
        end
    end
end

function main()
    BLAS.set_num_threads(1)
    out = mktempdir(@__DIR__; prefix="transfer_run_", cleanup=false)
    println("Output directory: ", out)
    metadata = Dict("julia" => string(VERSION), "cpu" => Sys.CPU_NAME,
                    "os" => string(Sys.KERNEL), "threads" => Threads.nthreads(),
                    "blas" => string(BLAS.get_config()), "blas_threads" => BLAS.get_num_threads(),
                    "dftk_version" => string(pkgversion(DFTK)), "seed" => SEED,
                    "tolerance" => TOL, "repeats" => REPS, "interpolation_sha256" => digest(INTERP),
                    "qr_sha256" => digest(joinpath(FORK, "src", "common", "ortho.jl")),
                    "script_sha256" => digest(@__FILE__),
                    "manifest_sha256" => digest(joinpath(ENV_DIR, "Manifest.toml")))
    open(joinpath(out, "metadata.toml"), "w") do io
        TOML.print(io, metadata)
    end
    open(joinpath(out, "samples.csv"), "w") do raw
        open(joinpath(out, "summary.csv"), "w") do summary
            run_suite(raw, summary)
        end
    end
    write(joinpath(out, "COMPLETE.txt"), "All 12 numerical comparisons passed.\n")
    println("All 12 numerical comparisons passed. Review the measurements in summary.csv.")
end
main()
