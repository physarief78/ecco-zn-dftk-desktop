"""Recompute Supplementary Table S4 from samples.csv and compare it with summary.csv.

Python 3.9 or later, standard library only. Run from any directory:
    python followup/orbital_transfer/summarise.py
"""
import csv
import statistics as st
from pathlib import Path

RUN = Path(__file__).resolve().parent / "transfer_run_9ngZUg"
GRID = {"10": "24^3", "14": "32^3"}
PATH = {"opposite_spin": "Copy", "partial_forward": "Forward", "partial_reverse": "Reverse"}


def rows(name):
    with open(RUN / name, newline="") as handle:
        return list(csv.DictReader(handle))


def median(samples, key):
    return st.median(float(row[key]) for row in samples)


samples = rows("samples.csv")
print(f"{len(samples)} samples")
print("Grid  Bands  Path     Dense (ms)  Revised (ms)  Speedup  Dense (MiB)  Revised (MiB)  Saved (%)")
agree = True
for ref in rows("summary.csv"):
    case = [r for r in samples
            if (r["side_bohr"], r["bands"], r["case"]) == (ref["side_bohr"], ref["bands"], ref["case"])]
    dense = [r for r in case if r["method"] == "dense"]
    fork = [r for r in case if r["method"] == "fork"]
    td, tf = median(dense, "seconds"), median(fork, "seconds")
    bd, bf = median(dense, "julia_bytes"), median(fork, "julia_bytes")
    for value, key in ((td, "dense_s"), (tf, "fork_s"), (bd, "dense_bytes"), (bf, "fork_bytes")):
        agree &= abs(value - float(ref[key])) <= 1e-9 * float(ref[key])
    print(f"{GRID[ref['side_bohr']]:5} {ref['bands']:>5}  {PATH[ref['case']]:8} {1e3 * td:10.3f} {1e3 * tf:13.3f}"
          f" {td / tf:8.2f} {bd / 2**20:12.3f} {bf / 2**20:14.3f} {100 * (1 - bf / bd):10.2f}")
print("Agrees with summary.csv" if agree else "DIFFERS from summary.csv")
raise SystemExit(0 if agree else 1)
