# 14-atom collinear AFM cell of T'-RE₂CuO₄ (I4/mmm, a = 3.90778 Å, c = 11.8622 Å,
# z_RE = 0.3515). Lattice vectors in Cartesian columns:
#   A₁ = (a, a, 0),   A₂ = (-a, a, 0),   A₃ = (a/2, a/2, c/2),   Ω = a² c.

using LinearAlgebra
using StaticArrays
using Unitful
using UnitfulAtomic

const A_LAT = austrip(3.90778u"Å")
const C_LAT = austrip(11.8622u"Å")
const Z_RE = 0.3515

_wrap_fractional(f) = map(x -> (y = x - floor(x + 1e-8); abs(y - 1) < 1e-8 ? 0.0 : y), f)

"""
    build_structure(; a=A_LAT, c=C_LAT, z_re=Z_RE)

Build the 14-atom T'-RE₂CuO₄ AFM primitive cell in atomic units (Bohr).
Atom order: Cu(origin), Cu(a, 0, 0), RE × 4, O1 × 4 (fluorite 4d), O2 × 4 (in-plane 4c).
"""
function build_structure(; a=A_LAT, c=C_LAT, zre=Z_RE)
    lattice = SMatrix{3,3,Float64}(a, a, 0.0, -a, a, 0.0, a / 2, a / 2, c / 2)

    # Conventional I4/mmm cell sites (fractional with respect to a, a, c).
    body_center = SVector(0.5, 0.5, 0.5)
    base_sites = [
        (:Cu, SVector(0.0, 0.0, 0.0)),
        (:RE, SVector(0.0, 0.0, zre)),
        (:RE, SVector(0.0, 0.0, -zre)),
        (:O1, SVector(0.0, 0.5, 0.25)),  # 4d fluorite-layer O (T' has no apical O)
        (:O1, SVector(0.5, 0.0, 0.25)),
        (:O2, SVector(0.0, 0.5, 0.0)),   # 4c in-plane CuO₂ oxygen (Cu–O2 = a/2)
        (:O2, SVector(0.5, 0.0, 0.0)),
    ]
    conventional = Tuple{Symbol,SVector{3,Float64}}[]
    for (sp, pos) in base_sites
        push!(conventional, (sp, pos))
        push!(conventional, (sp, pos + body_center))
    end

    # Map periodic images into the √2 × √2 AFM cell and deduplicate modulo lattice vectors.
    sites = Tuple{Symbol,SVector{3,Float64}}[]
    for (sp, pos) in conventional, i = -3:3, j = -3:3, k = -3:3
        r_cart = SVector((pos[1] + i) * a, (pos[2] + j) * a, (pos[3] + k) * c)
        r_frac = _wrap_fractional(lattice \ r_cart)
        is_duplicate = any(sites) do (other_sp, other_pos)
            other_sp == sp && all(x -> abs(x - round(x)) < 1e-6, other_pos - r_frac)
        end
        is_duplicate || push!(sites, (sp, r_frac))
    end

    count_species(sp) = count(entry -> entry[1] == sp, sites)
    @assert count_species(:Cu) == 2 "Cu count $(count_species(:Cu))"
    @assert count_species(:RE) == 4 "RE count $(count_species(:RE))"
    @assert count_species(:O1) == 4 && count_species(:O2) == 4

    order = reduce(vcat, findall(entry -> entry[1] == sp, sites)
                   for sp in (:Cu, :RE, :O1, :O2))
    sites = sites[order]

    # Place Cu at the origin first and the second AFM sublattice Cu at (a, 0, 0) second.
    cu_a = lattice \ SVector(0.0, 0.0, 0.0)
    cu_b = _wrap_fractional(lattice \ SVector(a, 0.0, 0.0))
    cu_indices = findall(entry -> entry[1] == :Cu, sites)
    i_origin = argmin([norm(sites[i][2] - cu_a) for i in cu_indices])
    i_other = 3 - i_origin
    sites[cu_indices[1]], sites[cu_indices[2]] =
        sites[cu_indices[i_origin]], sites[cu_indices[i_other]]
    @assert norm(sites[1][2]) < 1e-8
    @assert norm(sites[2][2] - cu_b) < 1e-8

    species = [entry[1] for entry in sites]
    positions = [collect(entry[2]) for entry in sites]
    (; lattice=Matrix(lattice), species, positions, a, c)
end

"""Minimum-image Cartesian distance (Bohr) between fractional positions `pi` and `pj`."""
function dist_min(lattice, pi, pj)
    δ0 = SVector{3}(pi) - SVector{3}(pj)
    L = SMatrix{3,3}(lattice)
    best = Inf
    for i = -2:2, j = -2:2, k = -2:2
        best = min(best, norm(L * (δ0 + SVector(i, j, k))))
    end
    best
end

function _print_structure_diagnostics()
    s = build_structure()
    to_ang(x) = ustrip(u"Å", auconvert(u"Å", x))
    println("Volume (Bohr^3) = ", abs(det(s.lattice)), "  a^2 c = ", s.a^2 * s.c)
    for (i, (sp, pos)) in enumerate(zip(s.species, s.positions))
        cart_ang = to_ang.(s.lattice * pos)
        println(i, " ", sp, " ", round.(pos; digits=5),
                "  cart(A) = ", round.(cart_ang; digits=4))
    end
    cu_idx = findall(==(:Cu), s.species)
    re_idx = findall(==(:RE), s.species)
    o1_idx = findall(==(:O1), s.species)
    o2_idx = findall(==(:O2), s.species)
    nearest(i, targets) = to_ang(minimum(dist_min(s.lattice, s.positions[i],
                                                  s.positions[j]) for j in targets))
    println("Cu-O2 (A) = ", nearest(cu_idx[1], o2_idx), "  (expect 1.954)")
    println("Cu-O1 (A) = ", nearest(cu_idx[1], o1_idx))
    println("RE-O1 (A) = ", nearest(re_idx[1], o1_idx), "  (expect ~2.295)")
    println("RE-O2 (A) = ", nearest(re_idx[1], o2_idx))
    println("Cu-Cu (A) = ", to_ang(dist_min(s.lattice, s.positions[1], s.positions[2])),
            "  (expect 3.90778)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    _print_structure_diagnostics()
end
