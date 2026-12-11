# Verify every file in the B5 transfer package against `SHA256SUMS.txt` (stdlib only).
#   julia --startup-file=no b5/verify_package.jl [package_root]

using SHA

function main(args)
    root = isempty(args) ? normpath(joinpath(@__DIR__, "..", "..", "..")) : args[1]
    manifest = joinpath(root, "SHA256SUMS.txt")
    if !isfile(manifest)
        println("VERIFY no SHA256SUMS.txt in $root")
        exit(1)
    end

    bad = String[]
    n_files = 0
    total_bytes = 0
    for line in eachline(manifest)
        isempty(strip(line)) && continue
        expected_hash, rel = split(line, "  "; limit=2)
        path = joinpath(root, split(rel, '/')...)
        n_files += 1
        if !isfile(path)
            push!(bad, "missing  $rel")
        else
            total_bytes += filesize(path)
            actual_hash = open(io -> bytes2hex(sha256(io)), path)
            actual_hash == expected_hash || push!(bad, "changed  $rel")
        end
    end

    foreach(println, bad)
    if isempty(bad)
        println("VERIFY_PASS $n_files files, $(round(total_bytes / 2^30; digits=2)) GiB")
    else
        println("VERIFY_FAIL $(length(bad)) of $n_files files")
        exit(1)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
