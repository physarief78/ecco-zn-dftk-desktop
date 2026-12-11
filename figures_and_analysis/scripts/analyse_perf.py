# Performance analysis of the B5 campaign from the parsed logs (perf/sections.csv, perf/steps.csv):
# cost of an SCF step and its size scaling, steady working set and peak memory before and after the
# step-1 memory fix of 2026-11-30, and the memory models. Read-only on the research data; writes
# summaries to stdout and pgfplots data files to OUTDATA.
import csv, math, os, sys
from datetime import datetime
import numpy as np

SCR = os.path.dirname(os.path.abspath(__file__))
OUTDATA = sys.argv[1]
os.makedirs(OUTDATA, exist_ok=True)
sec = list(csv.DictReader(open(os.path.join(SCR, "perf", "sections.csv"))))
steps = list(csv.DictReader(open(os.path.join(SCR, "perf", "steps.csv"))))

BOHR3_PER_A3 = 1 / 0.529177210903 ** 3
a, c = 3.90778, 11.8622
V_host = a * a * c                                  # 14-atom host cell, A^3
NB = {"c28": 158, "c56": 315, "c112": 627, "c126": 705}
DETM = {"c28": 2, "c56": 4, "c112": 8, "c126": 9}   # det M: cell volume in host cells
NATOM = {cl: 14 * s for cl, s in DETM.items()}
CELLS = list(NB)
def npw(cell, ecut=40.0):
    omega = DETM[cell] * V_host * BOHR3_PER_A3
    return omega * (2 * ecut) ** 1.5 / (6 * math.pi ** 2)
def unit_GiB(cell, ecut=40.0):                       # one block of N_b complex128 plane-wave vectors
    return NB[cell] * npw(cell, ecut) * 16 / 2 ** 30
for cl in CELLS:
    print(f"{cl}: N_PW={npw(cl):9.0f}  N_b={NB[cl]}  u={unit_GiB(cl):.4f} GiB  u(50Ha)={unit_GiB(cl,50):.4f}")

def ecut_of(job):
    return 50.0 if job and job.endswith("_E50") else 40.0
FIX = datetime(2026, 11, 30, 0, 59, 0)              # memory fix in DFTK interpolation.jl (memory test 2)
def era(s):
    t = s["launch"] or s["start"]
    return "after" if t and datetime.fromisoformat(t) >= FIX else "before"

# ------------------------------------------------------------------ time per SCF step: t = n (a + b D) + c
# Steps after the first of every run at Ecut = 40 Ha without the AFM projection. c28-c112: the
# production and solver-trial runs of the campaign. c126: the Zn cell (production, seed trial and
# FSM runs); the indicator g marks the steps with LdosMixing at GMRES reltol 1e-6.
def fit_steps(cl):
    out = []
    for r in steps:
        if r["cell"] != cl or r["phase"] != "scf" or int(r["n"]) < 2 or r["wall"] in ("", "None"):
            continue
        if r["afm"] == "True" or ecut_of(r["job"]) != 40.0 or float(r["wall"]) < 5:
            continue
        if cl == "c126":
            if r["source"] not in ("production", "trial2", "fsm"):
                continue
        elif r["source"] not in ("production", "trial"):
            continue
        g = 1.0 if "reltol=1.0e-6" in r["mixing"] else 0.0
        out.append((int(r["nk"]), float(r["diag"]), float(r["wall"]), g))
    return out

print("\n== step-time fits (SCF steps >= 2, AFM excluded) ==")
fits = {}
for cl in CELLS:
    data = fit_steps(cl)
    n = np.array([d[0] for d in data], float); D = np.array([d[1] for d in data]); y = np.array([d[2] for d in data])
    g = np.array([d[3] for d in data])
    if len(set(n)) == 1:                              # n fixed at 2: t = n b D + C (+ delta g for c126)
        cols = [n * D, np.ones(len(y))] + ([g] if g.any() else [])
        A = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        b, C = coef[0], coef[1]; delta = coef[2] if g.any() else None; aa = cc = None
    else:
        A = np.column_stack([n, n * D, np.ones(len(y))])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        aa, b, cc = coef; C = None; delta = None
    pred = A @ coef; res = y - pred
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    fits[cl] = dict(a=aa, b=b, c=cc, C=C, delta=delta, r2=r2, n=len(y), rms=float(np.sqrt((res ** 2).mean())),
                    tau=float((y / n).mean()), Dmean=float(D.mean()), ngmres=int(g.sum()))
    print(cl, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fits[cl].items()})
    if cl == "c126":                                  # the same fit on the default-mixer steps only
        m = g == 0
        A0 = np.column_stack([n[m] * D[m], np.ones(m.sum())]); c0, *_ = np.linalg.lstsq(A0, y[m], rcond=None)
        r0 = y[m] - A0 @ c0
        print("   c126 default mixer only: b=%.2f C=%.1f R2=%.3f steps=%d tau=%.1f" % (
            c0[0], c0[1], 1 - (r0 ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum(), m.sum(), (y[m] / n[m]).mean()))
N = np.array([NATOM[cl] for cl in CELLS], float)
for key in ("b", "tau"):
    v = np.array([fits[cl][key] for cl in CELLS])
    pair = ", ".join(f"{CELLS[i]}->{CELLS[i+1]} {math.log(v[i+1]/v[i]) / math.log(N[i+1]/N[i]):.2f}" for i in range(3))
    q4, lnA = np.polyfit(np.log(N), np.log(v), 1)
    q3, _ = np.polyfit(np.log(N[:3]), np.log(v[:3]), 1)
    print(f"{key}: values {np.round(v, 2)}; local exponents {pair}; log-log fit 4 sizes q={q4:.3f}, 3 sizes q={q3:.3f}")
    fits[key + "_q4"] = (q4, math.exp(lnA))

# ------------------------------------------------------------------ per-step data for the cost figure
with open(os.path.join(OUTDATA, "perf_steps.dat"), "w") as fh:
    fh.write("cell D tpk\n")
    for i, cl in enumerate(CELLS, start=1):
        for r in steps:
            if r["cell"] != cl or r["phase"] != "scf" or int(r["n"]) < 2 or r["wall"] in ("", "None"):
                continue
            if r["afm"] == "True" or ecut_of(r["job"]) != 40.0 or float(r["wall"]) < 5:
                continue
            if (cl == "c126" and r["source"] not in ("production", "trial2", "fsm")) or \
               (cl != "c126" and r["source"] not in ("production", "trial")):
                continue
            fh.write(f"{i} {float(r['diag']):.2f} {float(r['wall'])/int(r['nk']):.2f}\n")

# ------------------------------------------------------------------ memory
print("\n== memory: peak (max RSS), steady working set (begin_free - median_free) ==")
groups = {}
for s in sec:
    if not s["cell"] or s["status"] == "oom" or s["cell"] not in NB:
        continue
    if s["source"] == "fsm" and s["cell"] != "c126":
        continue                                      # c28 FSM tests at 1 k-point (U = 5 eV job)
    key = (s["cell"], int(s["nk"]), ecut_of(s["job"]), s["afm"] == "True", era(s), s["source"] == "memtest")
    peak = max(float(x) for x in [s["maxrss_last"] or 0, s["maxrss_finish"] or 0])
    g = groups.setdefault(key, dict(peaks=[], W=[], jobs=[]))
    g["peaks"].append(peak); g["jobs"].append((s["job"], s["source"], peak))
    if s["begin_free"] and s["median_free"] and int(s["nsteps"]) >= 3:
        g["W"].append(float(s["begin_free"]) - float(s["median_free"]))
rows = []
for key in sorted(groups, key=lambda k: (int(k[0][1:]), k[1], k[2], k[3], k[4], k[5])):
    cl, n, ec, afm, er, mt = key; g = groups[key]; u = unit_GiB(cl, ec)
    Pmax = max(g["peaks"]); Pmin = min(g["peaks"]); W = float(np.median(g["W"])) if g["W"] else float("nan")
    old = 1.2 * (2.0 + 0.19 * n * DETM[cl] ** 2) * 1e9 / 2 ** 30
    if ec == 50.0: old *= 1.3
    rows.append(dict(cl=cl, n=n, ec=ec, afm=afm, era=er, memtest=mt, u=u, Pmin=Pmin, Pmax=Pmax, W=W, old=old,
                     cnt=len(g["peaks"])))
    print(f"{cl:5} n={n:2} Ecut={ec:.0f} afm={afm!s:5} {er:6} memtest={mt!s:5} u={u:.4f} peak {Pmin:6.2f}-{Pmax:6.2f} GiB"
          f" ({len(g['peaks'])} runs) P/u={Pmin/u:5.1f}-{Pmax/u:5.1f} W={W:6.2f} W/(n u)={W/(n*u):5.2f} old {old:5.1f}")
    if cl in ("c112", "c126"):
        for j in g["jobs"]: print("      ", j)
# fit P = u (alpha n + beta) + gamma on the non-AFM maxima before the fix (as in the campaign report)
A, y = [], []
for r in rows:
    if r["afm"] or r["era"] != "before" or r["memtest"]: continue
    A.append((r["u"] * r["n"], r["u"], 1.0)); y.append(r["Pmax"])
coef, *_ = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)
alpha, beta, gamma = coef
print("peak fit before the fix: alpha=%.2f beta=%.2f gamma=%.2f GiB; rounded model u(9n+30)" % (alpha, beta, gamma))
for r in rows:
    if r["era"] == "before" and not r["memtest"]:
        P9 = r["u"] * (9 * r["n"] + 30)
        print(f"   {r['cl']} n={r['n']} Ec={r['ec']:.0f} afm={r['afm']}: measured {r['Pmin']:.1f}-{r['Pmax']:.1f}, "
              f"u(9n+30) {P9:.1f} ({100*(r['Pmin']/P9-1):+.0f} to {100*(r['Pmax']/P9-1):+.0f} %)")
# after the fix only nks = 2 was run: keep alpha = 9 (k-dependent part unchanged) and bound beta
print("after the fix (alpha = 9 kept): beta = P/u - 9 n per run:")
beta_after = []
for r in rows:
    if r["era"] == "after":
        b1, b2 = r["Pmin"] / r["u"] - 9 * r["n"], r["Pmax"] / r["u"] - 9 * r["n"]
        beta_after.append(b2)
        print(f"   {r['cl']} n={r['n']} afm={r['afm']} memtest={r['memtest']}: P {r['Pmin']:.2f}-{r['Pmax']:.2f} GiB, beta {b1:.1f}-{b2:.1f}")
BETA_AFTER = 10
print(f"   max beta {max(beta_after):.2f}; model after the fix u(9n+{BETA_AFTER})")
# steady working set fit W = w n u (before the fix, non-AFM; the fix does not touch the steady state)
Wn = [(r["n"] * r["u"], r["W"]) for r in rows if not r["afm"] and not math.isnan(r["W"])]
wfit = sum(x * w for x, w in Wn) / sum(x * x for x, w in Wn)
print("steady fit W = %.2f n u over %d configurations" % (wfit, len(Wn)))
# figure data: the configurations of the campaign report before the fix (idx 0-6, ending with the
# step-1 memory test of the c112 twin) and after it (idx 7-9: c56 trials, the same memory test, c126).
# `before` is the model u(9n+30) and `after` the model u(9n+10), the latter only after the fix.
FIG_ROWS = [("c28", 8, False, "before", False), ("c28", 52, False, "before", False),
            ("c56", 2, False, "before", False), ("c56", 8, False, "before", False),
            ("c56", 12, False, "before", False), ("c112", 2, False, "before", False),
            ("c112", 2, True, "before", True),
            ("c56", 12, False, "after", False), ("c112", 2, True, "after", True),
            ("c126", 2, False, "after", False)]
with open(os.path.join(OUTDATA, "perf_memory.dat"), "w") as fh:
    fh.write("idx label cell n u W Pmin Pmax Pmid Perr old before after\n")
    for i, (cl, n, afm, er, mt) in enumerate(FIG_ROWS):
        r = next(r for r in rows if (r["cl"], r["n"], r["ec"], r["afm"], r["era"], r["memtest"]) ==
                 (cl, n, 40.0, afm, er, mt))
        W = "nan" if math.isnan(r["W"]) else f"{r['W']:.2f}"
        after = f"{r['u']*(9*n+BETA_AFTER):.2f}" if er == "after" else "nan"
        fh.write(f"{i} {cl}n{n}{'t' if mt else ''}{er[0]} {cl} {n} {r['u']:.4f} {W} {r['Pmin']:.2f} {r['Pmax']:.2f} "
                 f"{(r['Pmin']+r['Pmax'])/2:.2f} {(r['Pmax']-r['Pmin'])/2:.2f} {r['old']:.2f} "
                 f"{r['u']*(9*n+30):.2f} {after}\n")

# ------------------------------------------------------------------ extrapolation (n = 2)
print("\n== extrapolation (n=2) ==")
for Nat in [112, 126, 140, 168, 224]:
    u = unit_GiB("c28") * (Nat / 28) ** 2
    print(f"N={Nat}: u={u:.2f} GiB, peak before u(9n+30) {u*48:.1f}, after u(9n+{BETA_AFTER}) {u*(18+BETA_AFTER):.1f}, "
          f"steady {wfit*2*u:.1f} GiB")
