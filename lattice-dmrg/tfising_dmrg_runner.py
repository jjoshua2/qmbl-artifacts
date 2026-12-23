#!/usr/bin/env python3
"""Z2-parity-conserving rotated TeNPy DMRG + exact local Hadamard rotation into verifier Sz basis
for open 2D TFIsing instances. Writes gzip-compressed MPS directly to --out-h5 (on /mnt/e)."""
import argparse, json, os, pathlib, sys, time
import h5py
import numpy as np

V = os.environ.get("QMBL_VERIFIER", "verifier")   # checkout of quantum-many-body-leaderboard/verifier
sys.path.insert(0, V)
sys.path.insert(0, os.path.join(V, "adapters"))
from qrec_verify import hamiltonians as HAM, mps as QMPS
from mps_numpy import write_mps
from mps_tenpy import tenpy_tensors
from tenpy.algorithms import dmrg
from tenpy.models.lattice import Chain
from tenpy.models.model import CouplingModel, MPOModel
from tenpy.networks.mps import MPS as TMPS
from tenpy.networks.site import SpinHalfSite

H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / np.sqrt(2.0)

def compress_h5_inplace(path: pathlib.Path):
    tmp = path.with_suffix(".gz.tmp.h5")
    with h5py.File(path, "r") as src, h5py.File(tmp, "w") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        def copy_grp(sg, dg):
            for k, item in sg.items():
                if isinstance(item, h5py.Group):
                    ng = dg.create_group(k)
                    for ak, av in item.attrs.items(): ng.attrs[ak] = av
                    copy_grp(item, ng)
                else:
                    kw = {"compression": "gzip", "compression_opts": 4} if item.ndim > 0 and item.size > 64 else {}
                    ds = dg.create_dataset(k, data=item[()], **kw)
                    for ak, av in item.attrs.items(): ds.attrs[ak] = av
        copy_grp(src, dst)
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance-file", required=True)
    ap.add_argument("--chi", type=int, required=True)
    ap.add_argument("--export-chi", type=int, default=None)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--out-h5", required=True)
    ap.add_argument("--summary-json", required=True)
    args = ap.parse_args()

    inst = json.load(open(args.instance_file))
    iid = inst["instance_id"]
    n, nn, h, _, _ = HAM.tfising_bonds(inst)
    L = int(round(np.sqrt(n)))
    assert L * L == n, f"Expected square grid, got n={n}"
    order = []
    for x in range(L):
        ys = range(L) if (x % 2 == 0) else range(L - 1, -1, -1)
        for y in ys:
            order.append(x * L + y)
    order = np.asarray(order, dtype=np.int64)
    pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)

    site = SpinHalfSite(conserve="parity")
    lat = Chain(n, site, bc="open", bc_MPS="finite")

    class TFModel(CouplingModel, MPOModel):
        def __init__(self):
            CouplingModel.__init__(self, lat, explicit_plus_hc=False)
            for i0, j0, _ in nn:
                pi, pj = int(pos[i0]), int(pos[j0])
                lo, hi = (pi, pj) if pi < pj else (pj, pi)
                self.add_coupling_term(-1.0, lo, hi, "Sigmax", "Sigmax")
            for i0 in range(n):
                self.add_onsite_term(-h, int(pos[i0]), "Sigmaz")
            MPOModel.__init__(self, lat, self.calc_H_MPO())

    t0 = time.perf_counter()
    model = TFModel()
    psi = TMPS.from_product_state(lat.mps_sites(), ["up"] * n, bc="finite")
    # Two-stage chi schedule for clean convergence without mixer trapping
    chi_sched = {0: min(64, args.chi), 2: min(192, args.chi), 4: args.chi}
    params = {
        "mixer": True,
        "mixer_params": {"amplitude": 1e-4, "decay": 1.8, "disable_after": max(4, args.sweeps - 3)},
        "max_E_err": 1e-11,
        "trunc_params": {"chi_max": args.chi, "svd_min": 1e-12},
        "chi_list": chi_sched,
        "max_sweeps": args.sweeps,
        "min_sweeps": max(6, args.sweeps - 2),
        "max_trunc_err": 1.0,
    }
    info = dmrg.run(psi, model, params)
    E = float(np.real(info["E"]))
    dt = time.perf_counter() - t0
    Smax = float(np.max(psi.entanglement_entropy()))

    E_true = float(np.real(model.H_MPO.expectation_value(psi)))
    if abs(E_true - E) > 1e-9 * max(1.0, abs(E)):
        print(f"[converge-lag] dmrg-reported E {E:.10f} vs measured {E_true:.10f} (diff {(E_true-E)*1e6/n:.3f} uHa/site)", flush=True)
    E = E_true
    export_chi = args.export_chi or args.chi
    E_export = E
    if export_chi < args.chi:
        psi_exp = psi.copy()
        psi_exp.compress_svd({"chi_max": export_chi, "svd_min": 1e-13})
        E_export = float(np.real(model.H_MPO.expectation_value(psi_exp)))
        print(f"[export-trunc] chi{args.chi}->chi{export_chi}: E {E:.10f} -> {E_export:.10f} (loss {(E_export-E)*1e6/n:.3f} uHa/site)", flush=True)
        psi_use = psi_exp
    else:
        psi_use = psi
    tens_rot, basis = tenpy_tensors(psi_use)
    tens_sz = [np.einsum("pq,lqr->lpr", H_GATE, A) for A in tens_rot]
    out_h5 = pathlib.Path(args.out_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    write_mps(str(out_h5), tens_sz, order, local_basis=basis, energy=E_export, instance_id=iid,
              producer=f"TeNPy Z2-parity DMRG + exact Hadamard chi{args.chi} sweeps{args.sweeps}")
    compress_h5_inplace(out_h5)
    print(f"[export] chi_export={export_chi} E_export={E_export:.12f}", flush=True)

    mf = QMPS.load(str(out_h5))
    mpo_v = QMPS.build_mpo(inst, mf.order)
    res = QMPS.contract(mf, mpo_v, layers=1)
    Ev = float(np.real(res["value"]))
    bars = sorted(r["energy"] for r in inst.get("rows", []) if r.get("bound_type") == "variational")
    bar = bars[0] if bars else None
    summary = {
        "instance_id": iid, "chi": args.chi, "sweeps": args.sweeps,
        "energy_tenpy": E, "energy_verifier": Ev, "energy_per_site": Ev / n,
        "diff_ver": Ev - E, "bar_total": bar, "beats_bar": (bar is None or Ev < bar),
        "margin_total": (bar - Ev) if bar is not None else None,
        "max_entropy": Smax, "export_chi": export_chi, "E_export_tenpy": E_export, "wall_s": dt, "h5_path": str(out_h5),
        "h5_size_mb": out_h5.stat().st_size / (1024 * 1024),
    }
    pathlib.Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
