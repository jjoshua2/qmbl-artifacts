"""test_tj.py INSTANCE STATE.npz PARAMS k [exact]: C++ against the flax entry and the verifier's own operator."""
import sys, json, time, numpy as np, jax; jax.config.update('jax_enable_x64', True)
sys.path.insert(0, '/home/claude/verifier')
import flax, tj_mps as H; from tj import Hub
I = json.load(open(sys.argv[1])); S = Hub(sys.argv[2], I['params']['J']); n = S.n; k = int(sys.argv[4]); r = np.random.default_rng(0); nu, nd = I['params']['N_up'], I['params']['N_dn']
if len(sys.argv) > 5:
    import itertools as it; sp = np.array(list(it.combinations(range(nu+nd), nu))); X = []
    for h in it.combinations(range(n), n-nu-nd):
        o = np.setdiff1d(np.arange(n), h); x = np.zeros((len(sp), 2*n), np.int8); x[:, o] = 1; a = np.arange(len(sp))[:, None]; x[a, o[sp]] = 0; x[a, n+o[sp]] = 1; X.append(x)
    X = np.concatenate(X); la, sg = S.logpsi(X); w = np.exp(2*la); e = S.eloc(X); print('configurations', len(X), 'norm', w.sum(), 'exact energy', (w*e).sum()/w.sum(), 'per site', (w*e).sum()/w.sum()/n)
x = np.zeros((k, 2*n), np.int8)
for c in x: q = r.permutation(n); c[q[:nd]] = 1; c[n+q[nd:nd+nu]] = 1
la, sg = S.logpsi(x)
for s in range(int(__import__("os").environ.get("STEPS", 30*n))):
    y = x.copy()
    for c in y: a, b = r.choice(n, 2, replace=False); c[[a, b]] = c[[b, a]]; c[[n+a, n+b]] = c[[n+b, n+a]]
    lb, sb = S.logpsi(y, True); g = np.log(r.random(k)) < 2*(lb-la); x[g], la[g], sg[g] = y[g], lb[g], sb[g]
v = flax.serialization.msgpack_restore(open(sys.argv[3], 'rb').read()); m = H.build_model(I); f = jax.jit(m.apply); t = time.time(); y = np.asarray(f(v, x)); t1 = time.time(); f(v, x).block_until_ready(); t2 = time.time()
print('log psi', abs(y.real-la).max(), abs(np.cos(y.imag)-sg).max(), f'{(t2-t1)/k*1e3:.1f} ms each'); e = S.eloc(x)
f = jax.jit(H.make_kernel(m, I)); g = np.asarray(f(v, x)); t = time.time(); f(v, x).block_until_ready(); print('energy', e[:3], g[:3], 'C++ against flax', abs(e-g).max(), f'{(time.time()-t)/k*1e3:.1f} ms each')
from qrec_verify import tj as VT
hi, op = VT.build(I)[:2]; xp, mel = (np.asarray(a) for a in op.get_conn_padded(x.astype(np.int8))); q = xp.shape[1]; lb, sb = S.logpsi(xp.reshape(-1, 2*n)); z = (mel*np.exp(lb.reshape(k, q)-la[:, None])*sb.reshape(k, q)*sg[:, None]).sum(1); print('C++ against the verifier operator', abs(z-e).max())
