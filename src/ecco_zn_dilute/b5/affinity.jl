# CPU affinity, hybrid P/E-core topology discovery, and sleep prevention on Windows/Linux.

"""Pin the running Julia process (all threads) to the hex processor mask `mask`."""
function pin_process!(mask::AbstractString)
    isempty(mask) && return nothing
    bits = parse(UInt64, replace(lowercase(mask), "0x" => ""); base=16)
    bits == 0 && error("empty processor mask $mask")
    processors = [i for i = 0:63 if (bits >> i) & 1 == 1]

    if Sys.iswindows()
        process = ccall((:GetCurrentProcess, "kernel32"), Ptr{Cvoid}, ())
        ok = ccall((:SetProcessAffinityMask, "kernel32"), Cint,
                   (Ptr{Cvoid}, Csize_t), process, bits)
        ok == 0 && error("SetProcessAffinityMask($mask) failed " *
                         "(Windows error $(Libc.GetLastError()))")
    elseif Sys.islinux()
        cpus = join(processors, ',')
        run(pipeline(`taskset -a -c -p $cpus $(getpid())`; stdout=devnull))
    else
        @warn "processor affinity is not supported on this system; mask $mask ignored"
        return nothing
    end
    println("AFFINITY mask=$mask processors=", processors)
    flush(stdout)
    nothing
end

"""
    cpu_layout()

Query Windows `GetSystemCpuSetInformation` for logical processors, returning sorted named
tuples `(; processor, core, class, group)`, or `nothing` on non-Windows / unsupported hosts.
"""
function cpu_layout()
    Sys.iswindows() || return nothing
    try
        process = ccall((:GetCurrentProcess, "kernel32"), Ptr{Cvoid}, ())
        len = Ref{UInt32}(0)
        ccall((:GetSystemCpuSetInformation, "kernel32"), Cint,
              (Ptr{UInt8}, UInt32, Ref{UInt32}, Ptr{Cvoid}, UInt32),
              C_NULL, 0, len, process, 0)
        len[] == 0 && return nothing
        buf = zeros(UInt8, len[])
        ok = ccall((:GetSystemCpuSetInformation, "kernel32"), Cint,
                   (Ptr{UInt8}, UInt32, Ref{UInt32}, Ptr{Cvoid}, UInt32),
                   buf, len[], len, process, 0)
        ok == 0 && return nothing

        u32(offset) = reinterpret(UInt32, buf[offset + 1:offset + 4])[1]
        rows = NamedTuple{(:processor, :core, :class, :group),NTuple{4,Int}}[]
        offset = 0
        # SYSTEM_CPU_SET_INFORMATION byte offsets: Size(0:3), Type(4:7), Group(12:13),
        # LogicalProcessorIndex(14), CoreIndex(15), EfficiencyClass(18).
        while offset + 20 <= len[]
            entry_size = u32(offset)
            entry_size == 0 && break
            if u32(offset + 4) == 0
                group = Int(reinterpret(UInt16, buf[offset + 13:offset + 14])[1])
                push!(rows, (; processor=Int(buf[offset + 15]),
                             core=Int(buf[offset + 16]),
                             class=Int(buf[offset + 19]),
                             group))
            end
            offset += entry_size
        end
        isempty(rows) ? nothing : sort!(rows; by=r -> (r.group, r.processor))
    catch
        nothing
    end
end

"""Compute P-core and E-core affinity masks from `cpu_layout()`, or `nothing`."""
function hybrid_masks(layout=cpu_layout())
    invalid = isnothing(layout) || isempty(layout) ||
              any(r -> r.group != 0 || r.processor > 63, layout)
    invalid && return nothing
    top_class = maximum(r -> r.class, layout)
    p_rows = filter(r -> r.class == top_class, layout)
    e_rows = filter(r -> r.class < top_class, layout)
    isempty(e_rows) && return nothing

    build_mask(rs) = reduce(|, (UInt64(1) << r.processor for r in rs); init=UInt64(0))
    one_per_p = [first(filter(r -> r.core == c, p_rows))
                 for c in unique(r.core for r in p_rows)]
    (; P_threads=build_mask(p_rows), P_one=build_mask(one_per_p), E=build_mask(e_rows),
     nP_cores=length(one_per_p), nP_threads=length(p_rows), nE=length(e_rows))
end

hexmask(mask::Integer) = "0x" * uppercase(string(mask; base=16))

function describe_cpus()
    layout = cpu_layout()
    isnothing(layout) && return "$(Sys.CPU_THREADS) logical processors (layout unavailable)"
    hy = hybrid_masks(layout)
    n_cores = length(unique((r.group, r.core) for r in layout))
    if isnothing(hy)
        return "$(length(layout)) logical processors on $n_cores cores, " *
               "one efficiency class"
    end
    "hybrid: $(hy.nP_cores) P-cores with $(hy.nP_threads) threads " *
    "(mask $(hexmask(hy.P_threads)), one per core $(hexmask(hy.P_one))) and " *
    "$(hy.nE) E-core threads (mask $(hexmask(hy.E)))"
end

"""Return `(single_settings, p_mask, e_mask, n_e)` for the Phase 0.5 benchmark matrix."""
function bench_settings(n_cpu, hy)
    if !isnothing(hy)
        single = [
            ("P$(hy.nP_cores)_one_per_core", hy.nP_cores, hexmask(hy.P_one)),
            ("P$(hy.nP_threads)_hyperthreads", hy.nP_threads, hexmask(hy.P_threads)),
            ("all$(hy.nP_cores + hy.nE)", hy.nP_cores + hy.nE, ""),
            ("all$n_cpu", n_cpu, ""),
        ]
        return unique(s -> s[2:3], single), hy.P_threads, hy.E, hy.nE
    elseif n_cpu >= 32
        # Fallback i9-13900K layout (P-core threads 0–15, E-cores 16–31).
        single = [
            ("P8_one_per_core", 8, "0x5555"),
            ("P16_hyperthreads", 16, "0xFFFF"),
            ("all24", 24, ""),
            ("all32", 32, ""),
        ]
        return single, UInt64(0xFFFF), UInt64(0xFFFF0000), 16
    else
        return [("half", max(1, n_cpu ÷ 2), ""), ("all", n_cpu, "")], nothing, nothing, 0
    end
end

"""Prevent Windows idle sleep while this process runs (no-op on other OSes)."""
function stay_awake!()
    Sys.iswindows() || return nothing
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    ccall((:SetThreadExecutionState, "kernel32"), UInt32, (UInt32,), 0x80000001)
    nothing
end
