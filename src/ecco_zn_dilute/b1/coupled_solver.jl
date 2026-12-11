# Joint density + Hubbard occupation fixed-point solvers for metallic DFT+U runs.
#
# DFTK updates `hubbard_n` outside its density-only Anderson state (see DFTK.jl#1065).
# These solvers subtype `DFTK.ScfSolver` and accelerate the joint fixed point
# `(ρ, hubbard_n)` while leaving the underlying Hamiltonian and fixed-point equations
# unchanged.

"""
    CoupledHubbardSolver(; tolerance=1e-9, history=10, anderson_threshold=Inf,
                          post_step_callback=nothing, maxcond=1e6, errorfactor=1e4)

Anderson-accelerated SCF solver on the coupled state `(√Ω_vox ρ, hubbard_n)`.
The density is scaled by `√dvol` so its Euclidean norm matches the continuous `L²` norm.
When `anderson_threshold` is finite, plain damped mixing is used while
`max(Δρ, Δn_Hub) > anderson_threshold`, switching to Anderson once below the threshold.
When `post_step_callback` is provided, it is invoked as
`post_step_callback(info, ρ_mixed, hubbard_n_mixed)` after each mixing update.
"""
struct CoupledHubbardSolver{T <: Real, Targs, F} <: DFTK.ScfSolver
    tolerance::T
    history::Int
    anderson_threshold::T
    anderson_kwargs::Targs
    post_step_callback::F
end
function CoupledHubbardSolver(; tolerance=1e-9, history::Integer=10,
                              anderson_threshold=Inf,
                              post_step_callback=nothing,
                              maxcond=1e6, errorfactor=1e4, kwargs...)
    tol, thresh = promote(float(tolerance), float(anderson_threshold))
    thresh >= 0 || throw(ArgumentError("anderson_threshold must be nonnegative."))
    history >= 0 || throw(ArgumentError("history must be nonnegative."))
    anderson_kwargs = (; m=Int(history), maxcond, errorfactor, kwargs...)
    CoupledHubbardSolver(tol, Int(history), thresh, anderson_kwargs, post_step_callback)
end
function Base.show(io::IO, solver::CoupledHubbardSolver)
    print(io, "CoupledHubbardSolver(; tolerance=", solver.tolerance,
          ", history=", solver.history)
    if isfinite(solver.anderson_threshold)
        print(io, ", anderson_threshold=", solver.anderson_threshold)
    end
    print(io, ")")
end

function _hubbard_packed_length(occupations)
    total = 0
    for manifold in occupations, block in manifold
        total += 2 * length(block)
    end
    total
end

function pack_hubbard!(values::AbstractVector{T}, occupations) where {T <: Real}
    offset = 0
    @inbounds for manifold in occupations, block in manifold
        for entry in block
            offset += 1
            values[offset] = real(entry)
        end
        for entry in block
            offset += 1
            values[offset] = imag(entry)
        end
    end
    @assert offset == length(values)
    values
end

function pack_hubbard(occupations, ::Type{T}=Float64) where {T <: Real}
    pack_hubbard!(Vector{T}(undef, _hubbard_packed_length(occupations)), occupations)
end

function unpack_hubbard(values::AbstractVector, prototype)
    offset = 1
    occupations = deepcopy(prototype)
    @inbounds for manifold in occupations, idx in eachindex(manifold)
        block = manifold[idx]
        n_entries = length(block)
        for k = 1:n_entries
            block[k] = complex(values[offset + k - 1],
                               values[offset + n_entries + k - 1])
        end
        offset += 2n_entries
    end
    @assert offset == length(values) + 1
    occupations
end

function _euclidean_diff_norm(a::AbstractVector, b::AbstractVector)
    @assert axes(a) == axes(b)
    acc = zero(real(promote_type(eltype(a), eltype(b))))
    @inbounds @simd for i in eachindex(a, b)
        acc += abs2(a[i] - b[i])
    end
    sqrt(acc)
end

function _pack_state(ρ::AbstractArray, occupations, scale_ρ::T) where {T <: Real}
    n_ρ = length(ρ)
    n_hub = _hubbard_packed_length(occupations)
    state = Vector{T}(undef, n_ρ + n_hub)
    ρ_vec = vec(ρ)
    @inbounds @simd for i = 1:n_ρ
        state[i] = ρ_vec[i] * scale_ρ
    end
    @views pack_hubbard!(state[n_ρ + 1:end], occupations)
    state
end

function _unpack_density(state::AbstractVector{T}, ρ_template::AbstractArray,
                         inv_scale_ρ::T) where {T <: Real}
    ρ = similar(ρ_template)
    ρ_vec = vec(ρ)
    n_ρ = length(ρ_vec)
    @assert length(state) >= n_ρ
    @inbounds @simd for i = 1:n_ρ
        ρ_vec[i] = state[i] * inv_scale_ρ
    end
    ρ
end

function _coupled_residual(ρ_next::AbstractArray, n_next::AbstractVector{T},
                           state::AbstractVector{T}, scale_ρ::T) where {T <: Real}
    n_ρ = length(ρ_next)
    n_hub = length(n_next)
    @assert length(state) == n_ρ + n_hub
    residual = Vector{T}(undef, n_ρ + n_hub)
    ρ_vec = vec(ρ_next)
    @inbounds @simd for i = 1:n_ρ
        residual[i] = ρ_vec[i] * scale_ρ - state[i]
    end
    @inbounds @simd for j = 1:n_hub
        residual[n_ρ + j] = n_next[j] - state[n_ρ + j]
    end
    residual
end

"""
    _damped_update!(state, ρ_next, n_next, scale_ρ, damping)

Apply a plain damped fixed-point step `state .+= damping .* residual` in place
without allocating a full-grid residual vector or output copy.
"""
function _damped_update!(state::AbstractVector{T}, ρ_next::AbstractArray,
                         n_next::AbstractVector{T}, scale_ρ::T,
                         damping::T) where {T <: Real}
    n_ρ = length(ρ_next)
    n_hub = length(n_next)
    @assert length(state) == n_ρ + n_hub
    ρ_vec = vec(ρ_next)
    @inbounds @simd for i = 1:n_ρ
        state[i] = muladd(damping, ρ_vec[i] * scale_ρ - state[i], state[i])
    end
    @inbounds @simd for j = 1:n_hub
        idx = n_ρ + j
        state[idx] = muladd(damping, n_next[j] - state[idx], state[idx])
    end
    state
end

function _reset_anderson!(acceleration::DFTK.AndersonAcceleration)
    empty!(acceleration.iterates)
    empty!(acceleration.residuals)
    empty!(acceleration.errors)
    acceleration
end

function _log_mixing_mode(iteration::Int, mode::AbstractString, max_res::Real,
                          threshold::Real; reset::Bool=false)
    suffix = reset ? " (Anderson history reset)" : ""
    @printf("MIXING_MODE iteration=%d mode=%s max_res=%.3e threshold=%.3e%s\n",
            iteration, mode, max_res, threshold, suffix)
    flush(stdout)
end

function (solver::CoupledHubbardSolver)(f, ρ0, info0; maxiter, damping)
    isnothing(info0.hubbard_n) &&
        error("CoupledHubbardSolver requires initial Hubbard occupations.")
    @assert isnothing(info0.τ)  # PBE only (no kinetic-energy density)

    T = real(eltype(ρ0))
    damping_T = T(damping)
    n_ρ = length(ρ0)
    n_hub = _hubbard_packed_length(info0.hubbard_n)
    scale_ρ = sqrt(T(info0.basis.dvol))
    inv_scale_ρ = inv(scale_ρ)

    state = _pack_state(ρ0, info0.hubbard_n, scale_ρ)
    n_next_buf = Vector{T}(undef, n_hub)
    info = info0
    acceleration = DFTK.AndersonAcceleration(; solver.anderson_kwargs...)
    anderson_active = false
    ρ_in = _unpack_density(state, ρ0, inv_scale_ρ)
    n_in = unpack_hubbard(@view(state[n_ρ + 1:end]), info0.hubbard_n)

    for iteration = 1:maxiter
        n_in_vec = @view state[n_ρ + 1:end]
        ρ_next, info_next = f(ρ_in, merge(info, (; hubbard_n=n_in)))

        # A symmetry-projected wrapper may supply a projected occupation for mixing
        # while keeping the convergence check on the raw unprojected residual.
        n_for_mixing = get(info_next, :hubbard_for_mixing, info_next.hubbard_n)
        pack_hubbard!(n_next_buf, n_for_mixing)
        residual_n = hasproperty(info_next, :raw_Hubbard_residual) ?
            info_next.raw_Hubbard_residual :
            _euclidean_diff_norm(n_next_buf, n_in_vec)

        converged = info_next.converged && residual_n < solver.tolerance
        info = merge(info_next, (; converged))
        @printf("JOINT_RES iteration=%d density=%.6e Hubbard=%.6e\n",
                iteration, last(info.history_Δρ), residual_n)
        flush(stdout)
        if info.converged || info.timedout
            break
        end

        max_res = max(T(last(info.history_Δρ)), residual_n)
        want_anderson = solver.history > 0 && max_res <= solver.anderson_threshold
        if want_anderson
            if !anderson_active && isfinite(solver.anderson_threshold)
                _log_mixing_mode(iteration, "anderson", max_res,
                                 solver.anderson_threshold)
            end
            anderson_active = true
            # Allocate a fresh residual each Anderson step: AndersonAcceleration stores
            # `vec(residual)` without copying, so reusing a buffer makes M singular.
            residual = _coupled_residual(ρ_next, n_next_buf, state, scale_ρ)
            state = acceleration(state, damping_T, residual)
        else
            if anderson_active
                # Empty Anderson history before mutating `state` in place because
                # AndersonAcceleration keeps references to `vec(state)` without copying.
                _reset_anderson!(acceleration)
                anderson_active = false
                _log_mixing_mode(iteration, "damped", max_res,
                                 solver.anderson_threshold; reset=true)
            elseif iteration == 1 && isfinite(solver.anderson_threshold)
                _log_mixing_mode(iteration, "damped", max_res,
                                 solver.anderson_threshold)
            end
            state = _damped_update!(state, ρ_next, n_next_buf, scale_ρ, damping_T)
        end

        ρ_in = _unpack_density(state, ρ0, inv_scale_ρ)
        n_in = unpack_hubbard(@view(state[n_ρ + 1:end]), info0.hubbard_n)
        if !isnothing(solver.post_step_callback)
            solver.post_step_callback(info, ρ_in, n_in)
        end
    end

    (; fixpoint=ρ_in, info)
end

"""
    AFMSymmetryCoupledSolver(tolerance, history)

Host-cell AFM-projected wrapper around [`CoupledHubbardSolver`](@ref) enforcing spin-flip
plus half-cell translation `(1/2, -1/2, 0)` on the 14-atom two-Cu cell. For general
supercells see `SupercellAFMSolver` in `b2r/afm_solver.jl`.
"""
struct AFMSymmetryCoupledSolver{T <: Real} <: DFTK.ScfSolver
    tolerance::T
    history::Int
end
function Base.show(io::IO, solver::AFMSymmetryCoupledSolver)
    print(io, "AFMSymmetryCoupledSolver(; tolerance=", solver.tolerance,
          ", history=", solver.history, ")")
end

function project_afm_density(ρ, shift)
    @assert size(ρ, 4) == 2
    out = similar(ρ)
    ρ_up = @view ρ[:, :, :, 1]
    ρ_down = @view ρ[:, :, :, 2]
    out_up = @view out[:, :, :, 1]
    out_down = @view out[:, :, :, 2]
    circshift!(out_up, ρ_down, shift)
    circshift!(out_down, ρ_up, shift)
    out_up .= (ρ_up .+ out_up) ./ 2
    out_down .= (ρ_down .+ out_down) ./ 2
    out
end

function project_afm_hubbard(occupations)
    projected = deepcopy(occupations)
    for manifold in projected
        @assert size(manifold) == (2, 2, 2)
        up1_down2 = (manifold[1, 1, 1] + manifold[2, 2, 2]) / 2
        down1_up2 = (manifold[2, 1, 1] + manifold[1, 2, 2]) / 2
        manifold[1, 1, 1] = copy(up1_down2)
        manifold[2, 2, 2] = copy(up1_down2)
        manifold[2, 1, 1] = copy(down1_up2)
        manifold[1, 2, 2] = copy(down1_up2)
    end
    projected
end

function _check_host_afm_translation(model, translation)
    for iatom in eachindex(model.positions)
        mapped = any(eachindex(model.positions)) do other
            δ = model.positions[other] - model.positions[iatom] - translation
            model.atoms[other] == model.atoms[iatom] && norm(δ - round.(δ)) < 1e-10
        end
        @assert mapped
    end
end

function (solver::AFMSymmetryCoupledSolver)(f, ρ0, info0; maxiter, damping)
    basis = info0.basis
    @assert all(iseven, basis.fft_size[1:2])
    # Cartesian (a, 0, 0) in host fractional coordinates, exchanging Cu1 and Cu2.
    _check_host_afm_translation(basis.model, Vec3(0.5, -0.5, 0.0))

    shift = (basis.fft_size[1] ÷ 2, -basis.fft_size[2] ÷ 2, 0)
    ρ_init = project_afm_density(ρ0, shift)
    n_init = project_afm_hubbard(info0.hubbard_n)
    info_init = merge(info0, (; ρ=ρ_init, hubbard_n=n_init))

    function projected_map(ρ, input)
        n_in = project_afm_hubbard(input.hubbard_n)
        ρ_in = project_afm_density(ρ, shift)
        ρ_next, raw = f(ρ_in, merge(input, (; hubbard_n=n_in)))

        n_proj = project_afm_hubbard(raw.hubbard_n)
        ρ_proj = project_afm_density(raw.ρ, shift)
        # Keep the convergence criterion on the unprojected fixed-point residual.
        residual_n = _euclidean_diff_norm(pack_hubbard(raw.hubbard_n), pack_hubbard(n_in))
        noise_n = _euclidean_diff_norm(pack_hubbard(n_proj), pack_hubbard(raw.hubbard_n))
        noise_ρ = _euclidean_diff_norm(vec(ρ_proj), vec(raw.ρ)) * sqrt(basis.dvol)
        @printf("AFM_SYMMETRY raw_M=%.9e density_noise=%.3e Hubbard_noise=%.3e\n",
                sum(spin_density(raw.ρ)) * basis.dvol, noise_ρ, noise_n)
        flush(stdout)

        info = merge(raw, (; ρ=ρ_proj, hubbard_n=n_proj, raw_Hubbard_residual=residual_n))
        project_afm_density(ρ_next, shift), info
    end

    coupled = CoupledHubbardSolver(; solver.tolerance, solver.history)
    coupled(projected_map, ρ_init, info_init; maxiter, damping)
end
