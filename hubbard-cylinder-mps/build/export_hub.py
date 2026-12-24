"""SU(2) blocks of a DMRG state, single precision. usage: export_hub.py L W NPERSPIN OUTDIR TAG OUT.npz
meta: site, electrons left, 2j left, kind (0 empty, 1 one electron, 2 two), 2j right, rows, columns."""
import sys, numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
L, W, Nf, out, tag, dst = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]; n = L*W
d = DMRGDriver(scratch=out+'/tmp', symm_type=SymmetryTypes.SU2, n_threads=2, stack_mem=2 << 30); d.initialize_system(n_sites=n, n_elec=2*Nf, spin=0)
k = d.copy_mps(d.load_mps(tag=tag), tag='X'+tag)
if k.dot != 1: k = d.adjust_mps(k, dot=1)[0]
q = lambda l: (int(l.n), int(l.twos)); meta, data = [], []
for i, t in enumerate(MPSTools.from_block2(k).tensors):
    for b in t.blocks:
        a = np.asarray(b.reduced); l = [q(v) for v in b.q_labels]
        if i == 0 and a.ndim == 2: l, a = [(0, 0)]+l, a[None]
        elif i == n-1 and a.ndim == 2: l, a = l+[(l[0][0]+l[1][0], 0)], a[..., None]
        a = a[:, 0]; meta.append([i, l[0][0], l[0][1], l[1][0], l[2][1], *a.shape]); data.append(a.astype(np.float32).ravel())
data = np.concatenate(data); meta = np.array(meta, np.int32)
print('blocks', len(meta), 'numbers', len(data), 'MB', data.nbytes/1e6, 'largest block', meta[:, 5:].max(), 'largest 2j', meta[:, 2].max())
np.savez(dst, meta=meta, data=data, L=L, W=W, Nf=Nf)
