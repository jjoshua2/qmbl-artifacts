#!/usr/bin/env python3
"""Build a pyscf RHF determinant in the verifier's Loewdin orbitals for a Gaussian-basis Hchain instance."""
import argparse, json, os, pathlib, sys, time
import numpy as np

sys.path.insert(0, os.environ.get('QMBL_VERIFIER', '/tmp/qmbl-verifier'))
from qrec_verify import instance as I
from qrec_verify import chem_large as CL


def build(instance_id, outdir):
    from pyscf import scf
    t0=time.perf_counter()
    inst=I.load(instance_id)
    F=CL.factorised(inst)
    n=int(F['n_orb'])
    nu=int(inst['params'].get('N_up',(int(inst['n_sites'])+1)//2))
    nd=int(inst['params'].get('N_dn',int(inst['n_sites'])//2))
    if nu!=nd:
        raise ValueError('this prototype expects balanced RHF')
    mf=scf.RHF(F['mol'])
    mf.max_cycle=200
    mf.run(conv_tol=1e-11)
    # canonical AO orbitals -> Loewdin orbitals: C_lo = X^-1 C_ao (test_physics.py)
    C=np.linalg.solve(F['X'],mf.mo_coeff)[:,:nu]
    edet=CL.det_energy(F,C,C)
    rel=abs(edet-mf.e_tot)/max(1.0,abs(mf.e_tot))
    path=pathlib.Path(outdir)/f"{instance_id.split('/')[-1]}_rhf.npz"
    np.savez(path,phi_dn=C,phi_up=C)
    rec={'instance_id':instance_id,'n_orbitals':n,'n_up':nu,'n_dn':nd,'n_chol':int(F['n_chol']),
         'pyscf_rhf_total':float(mf.e_tot),'det_energy_total':float(edet),'relative_difference':float(rel),
         'converged':bool(mf.converged),'path':str(path),'wall_s':time.perf_counter()-t0,
         'energy_per_atom':float(mf.e_tot/int(inst['n_sites']))}
    print(json.dumps(rec),flush=True)
    return rec

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('instance_id');ap.add_argument('--outdir',default='.')
    a=ap.parse_args();build(a.instance_id,a.outdir)
