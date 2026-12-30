"""SU(2) blocks of a saved t-J state, single precision. usage: export_tj.py INSTANCE.json CKDIR(with K files) ORDER.npy OUT.npz
Works on a copy of the saved files. meta: chain position, electrons left, 2j left, kind (0 empty, 1 one electron), 2j right, rows, columns."""
import sys, json, os, shutil, tempfile, numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
inst = json.load(open(sys.argv[1])); ck, order, dst = sys.argv[2], np.load(sys.argv[3]), None; N = inst['n_sites']; P = inst['params']; nel = P['N_up']+P['N_dn']
W, L = [int(v) for v in inst['lattice'].replace('rectangular-', '').split('x')] if 'x' in inst['lattice'] else [round(N**.5)]*2; wrap = int(inst['boundary'] == 'PO'); assert wrap or inst['boundary'] == 'O'
tmp = tempfile.mkdtemp(dir='.', prefix='ex_')
for f in os.listdir(ck): shutil.copy(f'{ck}/{f}', tmp)
d = DMRGDriver(scratch=tmp, symm_type=SymmetryTypes.SAnySU2, n_threads=4, stack_mem=5 << 30)
d.set_symmetry_groups('U1Fermi', 'SU2', 'SU2'); Q = d.bw.SX; d.initialize_system(n_sites=N, vacuum=Q(0, 0, 0), target=Q(nel, 0, 0), hamil_init=False)
r2 = 2**.5; d.ghamil = d.get_custom_hamiltonian([[(Q(0, 0, 0), 1), (Q(1, 1, 1), 1)]]*N, [{'': np.eye(2), 'C': np.array([[0, 0], [1., 0]]), 'D': np.array([[0, r2], [0, 0.]])}]*N)
k = d.load_mps('K', nroots=1)
if k.dot != 1: k = d.adjust_mps(k, dot=1)[0]
sys.path.insert(0, '/home/claude/verifier'); from qrec_verify import mps as VM
basis, onsite, pairs = VM.hamiltonian_terms(inst, None); pos = np.argsort(order); s3 = -np.sqrt(3)/2; b = d.expr_builder()
for i, j, kind, c in pairs:
    i, j = int(pos[i]), int(pos[j])
    if kind == 'tjhop':
        for p, q in ((i, j), (j, i)): b.add_term('(C+D)0', [p, q], r2*c)
    else: b.add_term('((C+D)2+(C+D)2)0', [i, i, j, j], s3*c); b.add_term('((C+D)0+(C+D)0)0', [i, i, j, j], -c/2)
mpo = d.get_mpo(b.finalize(adjust_order=True), algo_type=None, iprint=0); im = d.get_identity_mpo()
nn = d.expectation(k, im, k); e = d.expectation(k, mpo, k)/nn; print('norm', nn, 'energy', e, 'per site', e/N, 'bond', k.info.get_max_bond_dimension()); shutil.rmtree(tmp)
