"""Exact check on a small chain without a sparse matrix: amplitudes as a CI vector, pyscf applies H. full2.py INST BIN"""
import os, sys, json, numpy as np
sys.path.insert(0, os.environ.get('QMBL_VERIFIER', '../verifier'))
from qrec_verify import chem
from qrec_verify.external import _c_host
from pyscf import fci
from pyscf.fci import cistring
inst = json.load(open(sys.argv[1])); I = chem.integrals(inst); n = I['n_orb']; k = n // 2
fn = _c_host('./libmps_state.so', sys.argv[2])[0]
st = np.array([[(int(s) >> i) & 1 for i in range(n)] for s in cistring.make_strings(range(n), k)], np.int8)
m = len(st); x = np.empty((m * m, 2 * n), np.int8); x[:, n:] = np.repeat(st, m, 0); x[:, :n] = np.tile(st, (m, 1))
lp = fn(x); c = (np.exp(lp.real) * np.cos(lp.imag)).reshape(m, m)
h2 = fci.direct_spin1.absorb_h1e(I['h'], I['eri'], n, (k, k), .5)
Hc = fci.direct_spin1.contract_2e(h2, c, n, (k, k)); nv = (c * c).sum(); e = (c * Hc).sum() / nv
s = fci.direct_spin1.FCI(); s.conv_tol, s.max_cycle = 1e-12, 1000; ef, cf = s.kernel(I['h'], I['eri'], n, (k, k))
print(inst['instance_id'], m * m, 'norm', nv, 'E', e + I['e_nuc'], 'FCI', ef + I['e_nuc'], 'diff', e - ef, 'var', (Hc**2).sum() / nv - e*e, 'overlap', abs((c * cf).sum()) / nv**.5)
