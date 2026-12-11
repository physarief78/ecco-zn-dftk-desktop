# Write Julia version, DFTK source path/commit, and active `Pkg.status()` to `ARGS[1]`.

using DFTK
using Pkg

function main(args)
    open(args[1], "w") do io
        println(io, "julia ", VERSION)
        println(io, "DFTK ", pkgdir(DFTK))
        stamp = joinpath(pkgdir(DFTK), "ECCO_COMMIT")
        commit = if isfile(stamp)
            strip(read(stamp, String))
        else
            try
                readchomp(`git -C $(pkgdir(DFTK)) rev-parse HEAD`)
            catch
                "unknown"
            end
        end
        println(io, "commit ", commit)
        Pkg.status(; io)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
