"""Extract selected numerical arrays without reading orbitals or invoking DFTK.

Python 3.12, h5py 3.16, NumPy 2.3. Supply the directory containing the original
ecco_b5 and c126_followup trees, and a fresh output directory. The companion
contains the outputs so this optional step is unnecessary for the table audit.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def spectrum(src, dest, summary):
    with h5py.File(src, "r") as f:
        energy, occ = f["eigenvalues"][()], f["occupation"][()]
        assert energy.shape == occ.shape == (2, 1, 705)
        assert b"Gaussian" in f["smearing"][()]
        weight = float(f["kweights"][0])
        ef, n, width = (float(f[key][()]) for key in ("εF", "n_electrons", "temperature"))
        assert weight == 1.0 and abs(n - weight*occ.sum()) < 1e-8
        assert abs(weight*(occ[0].sum() - occ[1].sum()) - float(summary["M_muB_cell"])) < 1e-8
        assert abs(ef - float(summary["EF_Ha"])) < 1e-12
        k = list(f["kcoords"][0]["data"])
        with dest.open("x", encoding="utf-8", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow("spin band energy_Ha occupation k1 k2 k3 weight EF_Ha sigma_Ha N_electrons".split())
            for s, spin in enumerate(("up", "down")):
                for b in range(705):
                    w.writerow([spin, b+1, energy[s,0,b], occ[s,0,b], *k, weight, ef, width, n])


def portable(src, out):
    # JLD2 stores Julia's fastest dimension last as seen by h5py.
    out.mkdir()
    with h5py.File(src, "r") as f:
        rho = f["ρ"][()]
        refs = f[f["hubbard_n"][0]][()]
        assert f["hubbard_n"].shape == (1,) and refs.shape[2] == 2
        assert rho.shape == (2, *tuple(f["fft_size"][()])[::-1])
        ne = float(f["n_electrons"][()])
        dv = float(f["dvol"][()])
        assert abs(rho.sum()*dv - ne) < 1e-7
        # Preserve all intersite blocks, including zero and complex entries.
        h = np.empty((*refs.shape, 5, 5), dtype="<c16")
        for idx in np.ndindex(refs.shape):
            m = f[refs[idx]][()]
            assert m.shape == (5,5) and m.dtype.names == ("re", "im")
            h[idx].real, h[idx].imag = m["re"], m["im"]
        species = list(f["element_symbols"].asstr()[()])
        assert refs.shape[:2] == (species.count("Cu"),)*2
        meta = dict(source=src.name, N_electrons=ne, dvol_bohr3=dv,
                    Ecut_Ha=float(f["Ecut"][()]), sigma_Ha=float(f["temperature"][()]),
                    fft_xyz=list(map(int, f["fft_size"][()])),
                    lattice_columns_bohr=np.asarray(list(f["lattice"][()]["data"])).reshape(3,3).tolist(),
                    species=species, fractional_positions=[list(map(float, a["data"])) for a in f["atomic_positions"][()]],
                    k_reduced=list(map(float, f["kcoords"][0]["data"])), weight=float(f["kweights"][0]),
                    spin_order=["up","down"], integrated_spins=(dv*rho.sum(axis=(1,2,3))).tolist())
        for name, a, axes in [("rho",rho.astype("<f8", copy=False),"spin,z,y,x"),
                              ("hubbard",h,"Cu_j,Cu_i,spin,orbital_column,orbital_row")]:
            file = out / (name+".bin")
            a.tofile(file)
            b = np.fromfile(file, dtype=a.dtype).reshape(a.shape)
            assert np.array_equal(a,b)
            meta[name] = dict(dtype=a.dtype.str, axes_C_order=axes, shape_C_order=list(a.shape),
                              sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    original=args.source/"ecco_b5/02_dftk/ecco_zn_dilute"
    extra=args.source/"c126_followup/workspace/ecco_zn_dilute"
    args.output.mkdir(exist_ok=False)
    for label in ("twin_kA_t003","zn1_kA_t003","zn1_kA_t005","zn1_kC_t003"):
        base=original if label.endswith("kA_t003") else extra
        name="c126_"+label
        src=base/"data/b5"/("scfres_"+name+".jld2")
        if base == original:
            portable(src,args.output/name)
        if label.startswith("zn1"):
            with (base/"results/b5"/(name+".csv")).open(encoding="utf-8-sig") as f:
                summary=next(csv.DictReader(f))
            spectrum(src,args.output/(name+".csv"),summary)
        print(name, "exported")
