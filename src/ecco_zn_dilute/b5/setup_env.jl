# First-time setup for the B5 transfer package: instantiate/precompile `env_i9` and
# verify that Julia loads the vendored `DFTK.jl-ecco` fork at its recorded commit.
#   julia --startup-file=no --project=env_i9 b5/setup_env.jl

using Pkg

function main()
    Pkg.instantiate()
    Pkg.precompile()
    @eval using DFTK
    expected = normpath(joinpath(@__DIR__, "..", "..", "..", "DFTK.jl-ecco"))
    loaded = normpath(pkgdir(DFTK))
    stamp = joinpath(loaded, "ECCO_COMMIT")
    println("JULIA_VERSION=", VERSION)
    println("DFTK_SOURCE=", loaded)
    println("DFTK_COMMIT=", isfile(stamp) ? strip(read(stamp, String)) : "unknown")
    if rstrip(lowercase(loaded), ['\\', '/']) != rstrip(lowercase(expected), ['\\', '/'])
        println("SETUP_FAIL DFTK is loaded from $loaded, expected $expected")
        exit(1)
    end
    if VERSION != v"1.13.3"
        println("SETUP_WARNING Julia $VERSION, the package was resolved with 1.13.3")
    end
    println("SETUP_PASS")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
