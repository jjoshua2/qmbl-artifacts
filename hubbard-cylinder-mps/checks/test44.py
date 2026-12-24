"""4x4 cylinder, 7+7 electrons, U = 8: the state's norm and energy from all configurations of a 4x2-size check, and the verifier's operator."""
import sys, json, numpy as np, time
sys.path.insert(0, 'path/to/verifier')
from hub import Hub; from qrec_verify import hamiltonians as Hm
import inspect, jax; jax.config.update('jax_enable_x64', True)
L, W, Nf, U, f = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
S = Hub(f, U); n = S.n; r = np.random.default_rng(0)
sysm = Hm.hubbard(W, L, Nf, Nf, U, axes=('P', 'O')); H = sysm.hamiltonian if hasattr(sysm, 'hamiltonian') else sysm[1]
x = np.zeros((256, 2*n), np.int8)
for c in x: c[r.choice(n, Nf, False)] = 1; c[n+r.choice(n, Nf, False)] = 1
la, sg = S.logpsi(x)
for s in range(60*n):                                          # Metropolis with random moves of one electron
    y = x.copy(); 
    for c in y: q = n*r.integers(2); a = r.choice(np.flatnonzero(c[q:q+n])); b = r.choice(np.flatnonzero(1-c[q:q+n])); c[q+a], c[q+b] = 0, 1
    lb, sb = S.logpsi(y, True); l2, s2 = S.logpsi(y[:4]); assert abs(lb[:4]-l2).max() < 1e-9 and (sb[:4] == s2).all()
    k = np.log(r.random(256)) < 2*(lb-la); x[k], la[k], sg[k] = y[k], lb[k], sb[k]
e = S.eloc(x); print('energy per site', e.mean()/n, '+-', e.std()/16/n, 'sd', e.std())
xp, m = H.get_conn_padded(x.astype(np.int8)); xp, m = np.asarray(xp), np.asarray(m); a, b = S.logpsi(xp.reshape(-1, 2*n)); v = (m*np.exp(a.reshape(m.shape)-la[:, None])*b.reshape(m.shape)*sg[:, None]).sum(1)
print('against the verifier operator, largest difference', abs(v-e).max())
