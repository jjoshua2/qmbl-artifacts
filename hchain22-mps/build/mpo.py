"""The Hamiltonian as sparse matrix product operator entries, from block2's symbolic construction.
mpo_entries(inst) -> per site list of (w_left, bra, ket, w_right, value) arrays, bond dims, constant."""
import sys, os, json, numpy as np
sys.path.insert(0, os.environ.get('QMBL_VERIFIER', '../verifier'))
from qrec_verify import chem
S = {(0, 0): 0, (1, 1): 1, (1, -1): 2, (2, 0): 3}
def mpo_entries(inst, algo='FastBipartite', cutoff=1e-20):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes, MPOAlgorithmTypes
    from pyblock2.algebra.io import MPOTools
    I = chem.integrals(inst); n = I['n_orb']
    d = DMRGDriver(scratch='/tmp/mpo%d_%d' % (n, os.getpid()), symm_type=SymmetryTypes.SZ, n_threads=2, stack_mem=2 << 30)
    d.initialize_system(n_sites=n, n_elec=n, spin=0)
    m = d.get_qc_mpo(h1e=I['h'], g2e=I['eri'], ecore=0.0, algo_type=getattr(MPOAlgorithmTypes, algo), cutoff=cutoff, simple_const=False, add_ident=False, iprint=0)
    while getattr(m, 'prim_mpo', None) is not None: m = m.prim_mpo
    p = MPOTools.from_block2(m); q = lambda l: (int(l.n), int(l.twos))
    out = []; left = {None: (0, 1)}; dims = [1]
    for i, T in enumerate(p.tensors):
        size = {}
        if i < n - 1:
            for b in T.blocks: size[b.q_labels[-1]] = b.reduced.shape[-1]
        right = {}; o = 0
        for k in sorted(size, key=q): right[k] = o; o += size[k]
        rows = []
        for b in T.blocks:
            a = np.asarray(b.reduced); l = b.q_labels
            if i == 0: a = a[None]; ql, qu, qd, qr = None, *l
            elif i == n - 1: a = a[..., None]; ql, qu, qd = l; qr = None
            else: ql, qu, qd, qr = l
            if ql is not None and ql not in left: continue   # nothing on the left feeds this row
            assert a.shape[1] == a.shape[2] == 1
            for x, y in zip(*np.nonzero(a[:, 0, 0, :])):
                rows.append(((0 if ql is None else left[ql]) + x, S[q(qu)], S[q(qd)], (0 if qr is None else right[qr]) + y, a[x, 0, 0, y]))
        out.append(rows); left = right; dims.append(o if i < n - 1 else 1)
    return out, dims, I['e_nuc'] + float(m.const_e)
