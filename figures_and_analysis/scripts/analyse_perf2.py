# Part 2: categorised campaign timeline (TikZ snippet), machine-time accounting for the B5 campaign
# (13-27 Nov 2026) and the c126 extension (29 Nov - 7 Dec 2026), and extrapolation tables for the
# feasibility report. Read-only on the research data.
import csv, math, os, re, sys
from datetime import datetime
import numpy as np

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
sec = list(csv.DictReader(open(os.path.join(SCR, "perf", "sections.csv"))))
t0 = datetime(2026, 11, 13, 0, 0, 0)
def day(x):
    if isinstance(x, str):
        x = datetime.fromisoformat(x)
    return (x - t0).total_seconds() / 86400

# Runs whose checkpoint the accepted run of the same job continued (section index within the job)
RESUMED = {("c112_twin_kA_t003", 0), ("c112_twin_kA_t003", 1), ("c56_twin_k4x4x1s_t003", 0),
           ("c126_twin_kA_t003", 0), ("c126_twin_kA_t003", 1), ("c126_zn1_kA_t003", 2)}
# Ends that the logs do not record (DEVIATIONS_i9.md): OutOfMemoryError of the 11-20 trial (Windows
# event log), Gate 1 run 1B stopped by the owner, FSM run 2 ended by a Windows Update restart.
END_FIX = {("trial_c56_ldos_xc", "trial_c56_ldos_xc.log"): datetime(2026, 12, 2, 16, 33, 0),
           ("c126_zn1_kA_t003", "converge_c126_fsm2.log"): datetime(2026, 12, 4, 20, 14, 8)}
LANES = ["phase 0, bench, memory tests", "c28", "c56 kA, kB, sigma", "c56 4x4x1s", "c112 twins", "c112 Zn",
         "c126 twin", "c126 Zn and FSM", "trials", "analyses"]
seen = {}
items = []
for s in sec:
    if not s["start"]:
        continue
    j = s["job"]
    if s["source"] == "production":
        k = seen.get(j, 0); seen[j] = k + 1
    else:
        k = 0
    if s["source"] in ("trial", "trial2") or (s["source"] == "fsm" and s["cell"] != "c126"):
        kind = "trial"
    elif s["source"] == "memtest":
        kind = "setup"
    elif s["source"] == "fsm":
        kind = "fsm"
    elif s["status"] == "passed":
        kind = "accepted"
    elif (j, k) in RESUMED:
        kind = "resumed"
    else:
        kind = "failed"
    if kind == "trial": lane = 8
    elif kind == "setup": lane = 0
    elif s["cell"] == "c28": lane = 1
    elif s["cell"] == "c56": lane = 3 if "4x4x1s" in (s["mesh"] or "") else 2
    elif s["cell"] == "c112": lane = 5 if "zn1" in j else 4
    elif s["cell"] == "c126": lane = 7 if "zn1" in j else 6
    a = day(s["launch"] or s["start"]); b = day(END_FIX.get((j, s["log"]), s["end"]))
    if s["status"] == "oom":   # log ends without a timestamp: OutOfMemoryError at 20:16 (Windows event log)
        a = day(datetime(2026, 11, 20, 19, 12, 6)); b = day(datetime(2026, 11, 20, 20, 16, 30))
    items.append((lane, a, b, kind, j, k, s["log"]))
open_t = {}
for ln in open(os.path.join(os.path.abspath(os.path.join(SCR, "..", "..")), "logs", "b5", "driver.log"), encoding="utf-8"):
    m = re.match(r"(\S+ \S+)\s+(ANALYSIS|ANALYSIS_DONE) (\S+)", ln)
    if m:
        tt = day(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
        if m.group(2) == "ANALYSIS": open_t[m.group(3)] = tt
        else: items.append((9, open_t[m.group(3)], tt, "analysis", m.group(3), 0, "driver.log"))
items.append((0, day(datetime(2026, 11, 13, 10, 21, 46)), day(datetime(2026, 11, 13, 11, 17, 11)), "setup", "phase0", 0, ""))
items.append((0, day(datetime(2026, 11, 13, 11, 17, 11)), day(datetime(2026, 11, 13, 13, 35, 4)), "setup", "bench", 0, ""))

PERIODS = {"B5": (datetime(2026, 11, 13, 10, 21, 46), datetime(2026, 11, 27, 15, 43, 28)),
           "c126": (datetime(2026, 11, 29, 22, 35, 46), datetime(2026, 12, 7, 13, 24, 40))}
def union(iv):
    iv = sorted(iv); busy = 0; ca, cb = iv[0]
    for a, b in iv[1:]:
        if a > cb: busy += cb - ca; ca, cb = a, b
        else: cb = max(cb, b)
    return busy + cb - ca
acct = {}
for name, (ta, tb) in PERIODS.items():
    A, B = day(ta), day(tb)
    its = [it for it in items if it[1] >= A - 1e-6 and it[2] <= B + 1e-6]
    hours, count = {}, {}
    for lane, a, b, kind, j, k, log in its:
        hours[kind] = hours.get(kind, 0) + (b - a) * 24; count[kind] = count.get(kind, 0) + 1
    busy = union([(a, b) for _, a, b, *_ in its])
    acct[name] = dict(span=B - A, busy=busy, hours=hours, count=count)
    print(f"{name}: {ta} -> {tb}: span {B-A:.2f} d, busy {busy:.2f} d ({100*busy/(B-A):.1f} %), "
          f"idle {(B-A-busy)*24:.1f} h")
    print("   ", {k: (round(v, 1), count[k]) for k, v in hours.items()}, "h; sum", round(sum(hours.values()), 1))
    for lane, a, b, kind, j, k, log in sorted(its, key=lambda x: x[1]):
        if name == "c126" or kind in ("failed", "resumed", "trial"):
            print(f"      {kind:8} {j:40} #{k} {log[:28]:28} {(b-a)*24:6.2f} h  day {a:.3f}-{b:.3f}")
outside = [it for it in items if not any(day(ta) - 1e-6 <= it[1] and it[2] <= day(tb) + 1e-6 for ta, tb in PERIODS.values())]
print("items outside both periods:", [(it[3], it[4], round(it[1], 3), round(it[2], 3)) for it in outside])
total = {}
for name, ac in acct.items():
    print(f"{name} (2 decimals):", {k: round(v, 2) for k, v in ac["hours"].items()})
    for k, v in ac["hours"].items(): total[k] = total.get(k, 0) + v
print("both periods:", {k: round(v, 2) for k, v in total.items()}, "h; sum", round(sum(total.values()), 2))

with open(os.path.join(OUT, "timeline.tex"), "w") as fh:
    fh.write("% generated by analyse_perf2.py from the B5 job logs (read-only); x in days since 2026-11-13 00:00\n")
    for lane, a, b, kind, j, k, log in items:
        if b - a < 0.006: b = a + 0.006
        fh.write(f"\\fill[tl{kind}] (axis cs:{a:.4f},{lane-0.36:.2f}) rectangle (axis cs:{b:.4f},{lane+0.36:.2f});\n")

# ---------------------------------------------------------------- certification: first check step
# Last joint density residual and the density residual of the first step of the ordinary check (or of
# the release step of the AFM-projected twins), for every run that reached the check. kind: 0 twin or
# Zn cell at the original limits, 1 c112 Zn cell, 2 c126 Zn cell; ok: 1 if the job passed.
with open(os.path.join(OUT, "cert_ratio.dat"), "w") as fh:
    fh.write("joint check ratio kind ok\n")
    for s in sec:
        if not (s["first_verify_rho"] and s["last_rho"]) or s["source"] not in ("production", "trial"):
            continue
        if s["status"] not in ("passed", "failed"):
            continue
        kind = 2 if s["job"].startswith("c126_zn1") else 1 if s["job"].startswith("c112_zn1") else 0
        jr, vr = float(s["last_rho"]), float(s["first_verify_rho"])
        fh.write(f"{jr:.4e} {vr:.4e} {vr/jr:.3f} {kind} {int(s['status'] == 'passed')}\n")
        print(f"cert {s['job'][:34]:34} {s['status']:6} joint {jr:.3e} check {vr:.3e} ratio {vr/jr:6.2f}")

# ---------------------------------------------------------------- extrapolation (models of the report)
u28 = 158 * (2 * 3.90778**2 * 11.8622 / 0.529177210903**3) * 80**1.5 / (6 * math.pi**2) * 16 / 2**30
def u(N): return u28 * (N / 28) ** 2
def peak_before(N, n): return u(N) * (9 * n + 30)
def peak_after(N, n): return u(N) * (9 * n + 10)
def steady(N, n): return 7 * n * u(N)
tau112 = 561.8; q = math.log(561.8 / 12.44) / math.log(4)
def tau(N): return tau112 * (N / 112) ** q
print(f"u28 = {u28:.4f} GiB, tau exponent q = {q:.3f}; tau(126) = {tau(126):.0f} s")
with open(os.path.join(OUT, "perf_extrap.dat"), "w") as fh:
    fh.write("N peak2 peak4 after2 after4 steady2 tstep2\n")
    for N in range(24, 261, 4):
        fh.write(f"{N} {peak_before(N,2):.2f} {peak_before(N,4):.2f} {peak_after(N,2):.2f} {peak_after(N,4):.2f} "
                 f"{steady(N,2):.2f} {2*tau(N)/3600:.4f}\n")
SIZES = [(64, 59.6), (96, 89.4), (128, 119.2), (192, 178.8), (256, 238.4)]
def ram(P):
    return next((gb for gb, gib in SIZES if gib - 15 >= P), None)
print("N  c  u  P_before P_after W(n=2) t_step(h) t_job(80 steps, d) RAM_before RAM_after")
for N in [112, 126, 140, 168, 224]:
    print(f"{N} {700/N:.2f} {u(N):.2f} {peak_before(N,2):.1f} {peak_after(N,2):.1f} {steady(N,2):.1f} "
          f"{2*tau(N)/3600:.2f} {80*2*tau(N)/86400:.2f} {ram(peak_before(N,2))} {ram(peak_after(N,2))}")
for gb, gib in SIZES:
    usable = gib - 15
    print(f"RAM {gb} GB: usable {usable:.1f} GiB -> N_max(n=2) {28*math.sqrt(usable/(u28*48)):.0f} before the fix, "
          f"{28*math.sqrt(usable/(u28*28)):.0f} after the fix")
