"""SU(2) blocks of a saved t-J state, single precision. usage: export_tj.py INSTANCE.json CKDIR(with K files) ORDER.npy OUT.npz
Works on a copy of the saved files. meta: chain position, electrons left, 2j left, kind (0 empty, 1 one electron), 2j right, rows, columns."""
import sys, json, os, shutil, tempfile, numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
inst = json.load(open(sys.argv[1])); ck, order, dst = sys.argv[2], np.load(sys.argv[3]), sys.argv[4]; N = inst['n_sites']; P = inst['params']; nel = P['N_up']+P['N_dn']
W, L = [int(v) for v in inst['lattice'].replace('rectangular-', '').split('x')] if 'x' in inst['lattice'] else [round(N**.5)]*2; wrap = int(inst['boundary'] == 'PO'); assert wrap or inst['boundary'] == 'O'
tmp = tempfile.mkdtemp(dir='.', prefix='ex_')
for f in os.listdir(ck): shutil.copy(f'{ck}/{f}', tmp)
d = DMRGDriver(scratch=tmp, symm_type=SymmetryTypes.SAnySU2, n_threads=1, stack_mem=2 << 30)
d.set_symmetry_groups('U1Fermi', 'SU2', 'SU2'); Q = d.bw.SX; d.initialize_system(n_sites=N, vacuum=Q(0, 0, 0), target=Q(nel, nel % 2, nel % 2), hamil_init=False)
r2 = 2**.5; d.ghamil = d.get_custom_hamiltonian([[(Q(0, 0, 0), 1), (Q(1, 1, 1), 1)]]*N, [{'': np.eye(2), 'C': np.array([[0, 0], [1., 0]]), 'D': np.array([[0, r2], [0, 0.]])}]*N)
k = d.load_mps('K', nroots=1)
if k.dot != 1: k = d.adjust_mps(k, dot=1)[0]
if nel % 2: d.align_mps_center(k, ref=N-1)                    # with total spin 1/2 only left-coupled blocks have plain Clebsch-Gordan factors
q = lambda l: (int(l.n), int(l.twos)); meta, data = [], []
for i, t in enumerate(MPSTools.from_block2(k).tensors):
    for b in t.blocks:
        a = np.asarray(b.reduced); l = [q(v) for v in b.q_labels]
        if i == 0 and a.ndim == 2: l, a = [(0, 0)]+l, a[None]
        elif i == N-1 and a.ndim == 2: l, a = l+[(l[0][0]+l[1][0], nel % 2)], a[..., None]
        a = a[:, 0]; meta.append([i, l[0][0], l[0][1], l[1][0], l[2][1], *a.shape]); data.append(a.astype(np.float32).ravel())
data = np.concatenate(data); meta = np.array(meta, np.int32); shutil.rmtree(tmp)
print('blocks', len(meta), 'numbers', len(data), 'MB', data.nbytes/1e6, 'largest block', meta[:, 5:].max(), 'largest 2j', meta[:, 2].max())
np.savez(dst, meta=meta, data=data, order=order, wrap=wrap, L=L, W=W, Ne=nel)
