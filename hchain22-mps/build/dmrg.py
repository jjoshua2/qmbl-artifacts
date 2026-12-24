"""SU(2) DMRG for an open hydrogen chain in the verifier's Loewdin orbitals, then the same MPS in SZ form.
usage: dmrg.py INSTANCE.json OUTDIR D1,D2,...   (saves after every bond dimension, resumes)"""
import sys, json, os, time, numpy as np
sys.path.insert(0, os.environ.get('QMBL_VERIFIER', '../verifier'))
from qrec_verify import chem
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
f, out, Ds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]
inst = json.load(open(f)); I = chem.integrals(inst); n = I['n_orb']; N = inst['n_sites']
os.makedirs(out, exist_ok=True)
d = DMRGDriver(scratch=out+'/tmp', symm_type=SymmetryTypes.SU2, n_threads=int(os.environ.get('NT', '4')), stack_mem=4<<30)
d.initialize_system(n_sites=n, n_elec=N, spin=0)
mpo = d.get_qc_mpo(h1e=I['h'], g2e=I['eri'], ecore=I['e_nuc'], iprint=0)
ket = d.get_random_mps(tag='KET', bond_dim=Ds[0], nroots=1)
for D in Ds:
    t = time.time()
    first = D == Ds[0]
    e = d.dmrg(mpo, ket, n_sweeps=16 if first else 6, bond_dims=[D]*20,
               noises=([1e-4]*4+[1e-5]*4+[1e-6]*2+[0]) if first else [1e-6, 1e-7, 0],
               thrds=[1e-7]*4+[1e-10]*20 if first else [1e-10]*20, iprint=0, tol=1e-9)
    ds, dws, es = d.get_dmrg_results()
    print(f"{inst['instance_id']} D={D} E={e:.9f} E/N={e/N:.9f} dw={dws[-1]:.2e} {time.time()-t:.0f}s", flush=True)
    d.copy_mps(ket, tag=f'K{D}')
