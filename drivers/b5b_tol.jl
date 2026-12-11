# B5b (c112, 6.25% Zn) runner with the owner's relaxed 1e-6 joint tolerances
# (logs/b5/DEVIATIONS_i9.md, 2026-11-20).
#
#   julia +1.13.3 --startup-file=no --project=<ecco_b5>/.../env_i9 b5b_tol.jl [--dry]

const DRY = "--dry" in ARGS

include(joinpath(@__DIR__, "..", "src", "ecco_zn_dilute", "b5", "driver.jl"))

const OVERRIDES = [
    "tol=1e-6", "hubbard_tol=1e-6",
    "verify_tol=5e-6", "verify_hubbard_change=1e-4",
]
const STEP_CAPS = Dict(
    CELLS.b5_id("c112", "twin", "kA") => "maxiter=20",
    CELLS.b5_id("c112", "twin", "kB") => "maxiter=40",
)

extra_args(id) = haskey(STEP_CAPS, id) ? vcat(OVERRIDES, STEP_CAPS[id]) : OVERRIDES

function run_tol()
    m = machine()
    pairs = [(CELLS.b5_id("c112", "twin", k), CELLS.b5_id("c112", "zn1", k))
             for k in ("kA", "kB")]
    if DRY
        for (twin, zn) in pairs, id in (twin, zn)
            println(id, accepted(id) ? "  (accepted: would be skipped)" : "")
            println("  ", cmdline(julia_cmd(m, "b5/run_b5.jl", id, extra_args(id)...)))
        end
        return true
    end

    stay_awake!()
    say("RUN b5b with owner's 1e-6 tolerances (logs/b5/DEVIATIONS_i9.md)  overrides: ",
        join(OVERRIDES, " "), "  setting: ", m)
    failed = String[]
    for (k, (twin, zn)) in enumerate(pairs)
        if !run_job(twin, m; extra=extra_args(twin))
            push!(failed, twin)
            say("SKIP $zn (its twin failed)")
            if k == 1
                say("SKIP $(pairs[2][1]) and $(pairs[2][2]) " *
                    "(the set B twin starts from the set A twin)")
                break
            end
            continue
        end
        if run_job(zn, m; extra=extra_args(zn))
            analyse([zn], m)
        else
            push!(failed, zn)
        end
    end
    say("RUN_END failed: ", isempty(failed) ? "none" : join(failed, ", "))
    isempty(failed)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_tol() || exit(1)
end
