import sys, json, time, numpy as np, jax; jax.config.update('jax_enable_x64', True)
import flax, hub_mps2 as H; from hub import Hub
L, W, Nf, U, st, par, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6], int(sys.argv[7])
I = dict(lattice=f'rectangular-{W}x{L}', boundary='PO', params=dict(U=U, Nf=Nf)); S = Hub(st, U); n = S.n; r = np.random.default_rng(0)
x = np.zeros((k, 2*n), np.int8)
for c in x: q = r.permutation(n); c[q[:Nf]] = 1; c[n+q[-Nf:]] = 1
la, sg = S.logpsi(x)
for s in range(30*n):
    y = x.copy()
    for c in y: q = n*r.integers(2); a = r.choice(np.flatnonzero(c[q:q+n])); b = r.choice(np.flatnonzero(1-c[q:q+n])); c[q+a], c[q+b] = 0, 1
    lb, sb = S.logpsi(y, True); g = np.log(r.random(k)) < 2*(lb-la); x[g], la[g], sg[g] = y[g], lb[g], sb[g]
v = flax.serialization.msgpack_restore(open(par, 'rb').read()); m = H.build_model(I); f = jax.jit(m.apply); t = time.time(); y = np.asarray(f(v, x)); t1 = time.time(); f(v, x); t2 = time.time()
print('log psi', abs(y.real-la).max(), abs(np.cos(y.imag)-sg).max(), f'{(t2-t1)/k*1e3:.1f} ms each'); e = S.eloc(x)
f = jax.jit(H.make_kernel(m, I)); g = np.asarray(f(v, x)); t = time.time(); f(v, x); print('energy', e[:3], g[:3], 'largest difference', abs(e-g).max(), f'{(time.time()-t)/k*1e3:.1f} ms each')
