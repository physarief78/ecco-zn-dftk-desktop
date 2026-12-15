"""Audit Tables 3, S11, S12(a-c) from the accompanying saved records.

Run with Python 3.11+ from any directory. Uses only the standard library.
Prints results to stdout. No SCF solve, network access, or writes.
"""
import csv
import hashlib
import math
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "c126_followup"
RES = RUN / "workspace/ecco_zn_dilute/results/b5"
REFERENCE = RUN / "reference"
LABELS = ("c126_zn1_kA_t003", "c126_zn1_kA_t005", "c126_zn1_kC_t003")
HA_EV = 27.211386245988
N = 1173.7


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_inputs():
    pairs = (RUN / "inputs.sha256").read_text(encoding="utf-8-sig").splitlines()
    check(len(pairs) == 141, "wrong manifest size")
    for line in pairs:
        expected, rel = line.split("  ", 1)
        p = (RUN / rel).resolve()
        check(p.is_relative_to(HERE), "path outside package")
        check(hashlib.sha256(p.read_bytes()).hexdigest() == expected, rel)
    print("All 141 recorded input hashes matched.")
    for case in ("sampling", "smearing"):
        folder = RUN / "reports" / case
        p = folder / "comparison.csv"
        rec = tomllib.loads((folder / "complete.toml").read_text(encoding="utf-8-sig"))
        check(hashlib.sha256(p.read_bytes()).hexdigest() == rec["comparison_sha256"], case)
        scores = rows(p)
        check(len(scores) == 18, "unexpected comparison count")
        failed = []
        count = 0
        for r in scores:
            delta = float(r[rec["zn"]]) - float(r["reference_kA_t003"])
            check(abs(delta - float(r["signed_difference"])) < 1e-12, r["quantity"])
            check(abs(abs(delta) - float(r["absolute_difference"])) < 1e-12, r["quantity"])
            if r["tolerance"]:
                count += 1
                passed = abs(delta) <= float(r["tolerance"])
                check(r["status"].lower() == ("pass" if passed else "fail"), r["quantity"])
                if not passed:
                    failed.append(r["quantity"])
            else:
                check(r["status"] == "report", "unscored row")
        check(count == 9 and failed == rec["failed_quantities"], case)
        check(rec["sensitivity_pass"] == (not failed), case)
        print(f"{case}   {count-len(failed)}/{count} within limits   exceeded {failed}")


def spectrum(label):
    entries = rows(HERE / "portable" / (label+".csv"))
    check(len(entries)==1410, label)
    ef, sigma = map(float, (entries[0]["EF_Ha"],entries[0]["sigma_Ha"]))
    channels = {s: [] for s in ("up", "down")}
    for r in entries:
        check(float(r["weight"]) == 1.0 and float(r["N_electrons"]) == N, label)
        check((float(r["sigma_Ha"]),float(r["EF_Ha"])) == (sigma,ef), label)
        band = channels[r["spin"]]
        check(int(r["band"]) == len(band)+1, label)
        band.append((float(r["energy_Ha"]), float(r["occupation"])))
    check(all(len(b)==705 for b in channels.values()), label)
    es = [[a for a, _ in b] for b in channels.values()]
    ns = [math.fsum(x for _,x in b) for b in channels.values()]
    rec=rows((REFERENCE if label==LABELS[0] else RES) / (label+".csv"))[0]
    check(abs(sum(ns)-N)<1e-8 and abs(ns[0]-ns[1]-float(rec["M_muB_cell"]))<1e-8, label)
    check(abs(ef-float(rec["EF_Ha"]))<1e-12, "Fermi energy")
    mu, m, error = refill(es, sigma)
    check(abs(mu-ef)<1e-9 and abs(m-(ns[0]-ns[1]))<1e-8, "self-consistent diagonal")
    print(f"{label}   spin totals {ns[0]:.9f} {ns[1]:.9f}   M = {m:+.9f} muB")
    for spin, bands in channels.items():
        for k in ((587,588) if spin=="up" else (587,588,589)):
            e, n = bands[k-1]
            print(f"    {k} {spin:4}  {(e-ef)*HA_EV:+.7f} eV  {n:.9g} e")
    tail=1+0.5*(math.erfc((es[1][587]-ef)/sigma)-math.erfc((ef-es[1][586])/sigma))
    print(f"    two-edge delta N_down {tail:.10f}   absolute error {abs(tail-(ns[1]-586)):.4g} e")
    return es, ns[0]-ns[1]


def refill(es, sigma):
    """Single star of unit weight. Solve sum(f_up + f_down) = N by bisection."""
    def totals(mu):
        return [math.fsum(0.5*math.erfc((e-mu)/sigma) for e in b) for b in es]
    lo = min(map(min,es))-20*sigma
    hi = max(map(max,es))+20*sigma
    for _ in range(90):
        mu=(lo+hi)/2
        if mu in (lo,hi):
            break
        if sum(totals(mu)) < N:
            lo=mu
        else:
            hi=mu
    mu=(lo+hi)/2
    up, down=totals(mu)
    err=abs(up+down-N)
    check(err<1e-9, "electron number")
    return mu, up-down, err


def partition(delta):
    baseline=rows(HERE/"reference_local.csv")
    wide=rows(RES/("local_"+LABELS[1]+".csv"))
    check(len(baseline)==len(wide)==126,"atom counts")
    groups={"Cu":[], "in-plane O2":[], "Zn":[], "O1 and RE":[]}
    for a,b in zip(baseline,wide):
        check(all(a[k]==b[k] for k in ("atom","class","x_A","y_A","z_A")), "atom order")
        c=a["class"].split("_")[0]
        g={"Cu":"Cu", "Zn":"Zn", "O2":"in-plane O2", "O1":"O1 and RE", "RE":"O1 and RE"}[c]
        groups[g].append(float(b["m_zn"])-float(a["m_zn"]))
    check([len(v) for v in groups.values()]==[17,36,1,72],"sphere counts")
    numbers={k:math.fsum(v) for k,v in groups.items()}
    numbers["outside"]=delta-math.fsum(numbers.values())
    for g,x in numbers.items():
        print(f"    {g:14s} {x:+.9f} muB  {100*x/delta:+.3f} %")


if __name__=="__main__":
    check_inputs()
    reference, wide, star = [spectrum(k) for k in LABELS]
    dM=wide[1]-reference[1]
    print(f"Full kA width change {dM:+.9f} muB. Star change {star[1]-reference[1]:+.9f} muB.")
    for name, spec in zip(LABELS,(reference,wide)):
        a,b=[refill(spec[0],width) for width in (0.003,0.005)]
        print(f"Fixed {name}   {a[1]:+.9f} -> {b[1]:+.9f} muB   "
              f"change {b[1]-a[1]:+.9f}   {100*(b[1]-a[1])/dM:.1f}%   max |dN| {max(a[2],b[2]):.3g}")
    partition(dM)
