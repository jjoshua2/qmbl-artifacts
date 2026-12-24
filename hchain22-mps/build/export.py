"""Convert the SU(2) MPS TAG in OUTDIR/tmp to SZ and write the block file the C state reads.
usage: export.py INSTANCE.json OUTDIR TAG OUT.bin
layout (little endian): int32 magic 0x4d505331, n_sites; per site: int32 n_blocks, then per block
int32 s (0 empty, 1 up, 2 down, 3 both), nL, zL, dL, dR and dL*dR float64 (row major).
nL, zL: electrons and N_up - N_dn to the left of the site; |s=3> = c+_up c+_dn |0>, sites in order."""
import os, sys, json, numpy as np
sys.path.insert(0, os.environ.get('QMBL_VERIFIER', '../verifier'))
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
f, out, tag, dst = sys.argv[1:5]
inst = json.load(open(f)); n = N = inst['n_sites']
d = DMRGDriver(scratch=out+'/tmp', symm_type=SymmetryTypes.SU2, n_threads=1, stack_mem=2<<30)
d.initialize_system(n_sites=n, n_elec=N, spin=0)
ket = d.load_mps(tag=tag, nroots=1)
ket = d.copy_mps(ket, tag='X'+tag)
if ket.dot != 1: ket = d.adjust_mps(ket, dot=1)[0]
z = d.mps_change_to_sz(ket, 'Z'+tag)
d.symm_type = SymmetryTypes.SZ
d.initialize_system(n_sites=n, n_elec=N, spin=0)
p = MPSTools.from_block2(z)
def q(l): return int(l.n), int(l.twos)
DBG = len(sys.argv) > 5
fh = open(dst, 'wb'); fh.write(np.array([0x4d505331, n], '<i4').tobytes()); D = []; npar = 0
for i, t in enumerate(p.tensors):
    bl = []
    for b in t.blocks:
        if DBG: print(i, b.q_labels, np.asarray(b.reduced).shape)
        a = np.asarray(b.reduced); lab = [q(x) for x in b.q_labels]
        if i == 0 and a.ndim == 2: qL, qs, a = (0, 0), lab[0], a[None, ...]
        elif i == n-1 and a.ndim == 2: qL, qs, a = lab[0], lab[1], a[..., None]
        else: qL, qs = lab[0], lab[1]
        assert a.shape[1] == 1, a.shape
        s = {(0, 0): 0, (1, 1): 1, (1, -1): 2, (2, 0): 3}[qs]
        bl.append((s, qL, a[:, 0, :]))
    fh.write(np.array([len(bl)], '<i4').tobytes())
    dl = {}
    for s, qL, a in bl:
        fh.write(np.array([s, *qL, *a.shape], '<i4').tobytes()); fh.write(np.ascontiguousarray(a, '<f8').tobytes())
        dl[qL] = a.shape[0]; npar += a.size
    D.append(sum(dl.values()))
fh.close(); print('left bond dimensions', D, 'numbers', npar)
