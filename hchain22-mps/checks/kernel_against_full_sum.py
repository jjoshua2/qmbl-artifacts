"""flax log psi against the C state, and the kernel against the complete sum over connected configurations, on samples
of |psi|^2. Run in the parent folder: kernel_against_full_sum.py INSTANCE.json PARAMS.msgpack STATE.bin N"""
import os, sys, json, time; sys.path[:0] = [os.environ.get('QMBL_VERIFIER', '../verifier'), '.']
import jax, numpy as np; jax.config.update('jax_enable_x64', True)
from qrec_verify import chem, score as SC; from qrec_verify.external import _c_host
import hchain_mps as M
inst = json.load(open(sys.argv[1])); n = inst['n_sites']; m = int(sys.argv[4])
v = SC.load_variables(sys.argv[2]); psi = _c_host('c-state/libmps_state.so', sys.argv[3])[0]
hi, H, g, I, p = chem.build(inst); mod = M.build_model(inst); ker = jax.jit(M.build_kernel(mod, inst)); ap = jax.jit(mod.apply)
rng = np.random.default_rng(1); x = np.zeros((m, 2*n), np.int8); x[:, 1:n:2] = 1; x[:, n:2*n:2] = 1; l = psi(x).real
for t in range(2000):
    y = x.copy(); h = n * rng.integers(0, 2, m); a = rng.integers(0, n, m); b = rng.integers(0, n, m); k = np.arange(m)
    y[k, h+a], y[k, h+b] = x[k, h+b], x[k, h+a]; ly = psi(y).real
    ok = np.log(rng.random(m)) < 2*(ly-l); x[ok] = y[ok]; l = np.where(ok, ly, l)
d = np.asarray(ap(v, x)) - psi(x); print('log psi: flax against C', abs(d.real).max(), abs(np.exp(1j*d.imag) - 1).max())
f = jax.jit(H.get_conn_padded); e = []
for k in range(0, m, 2):
    xp, mel = map(np.asarray, f(x[k:k+2])); lp = psi(np.ascontiguousarray(xp.reshape(-1, 2*n))).reshape(len(xp), -1)
    e.append((mel * np.exp(lp - psi(x[k:k+2])[:, None])).sum(1).real)
e = np.concatenate(e); t = time.time(); q = np.asarray(ker(v, x)); t1 = time.time(); q = np.asarray(ker(v, x)); t2 = time.time()
print('kernel against full sum: max', abs(q - e).max(), 'allowed', 1e-7*abs(e).max(), 'spread of E_loc', e.std(), 'compile', round(t1-t, 1), 's, per sample', (t2-t1)/m*1e3, 'ms')
