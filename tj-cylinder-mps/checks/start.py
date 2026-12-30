"""start.py INSTANCE STATE.npz sweeps: do random starts reach the state? The verifier's moves (bond swap 3/4, any pair 1/4), 64 chains; time per amplitude."""
import sys, json, time, numpy as np; from tj import Hub
I = json.load(open(sys.argv[1])); S = Hub(sys.argv[2], I['params']['J']); n = S.n; k = 64; r = np.random.default_rng(1); nu, nd = I['params']['N_up'], I['params']['N_dn']; L, W = S.L, S.W
B = np.array([(x*L+y, ((x+1) % W)*L+y) for x in range(W) for y in range(L)]+[(x*L+y, x*L+y+1) for x in range(W) for y in range(L-1)]); x = np.zeros((k, 2*n), np.int8)
for c in x: q = r.permutation(n); c[q[:nd]] = 1; c[n+q[nd:nd+nu]] = 1
la, sg = S.logpsi(x, True); print('starts without weight', (la < -690).sum(), flush=True); T = 0; acc = 0
for w in range(int(sys.argv[3])):
    t = time.time(); acc = 0
    for s in range(n):
        y = x.copy(); b = B[r.integers(len(B), size=k)]; i = r.integers(n, size=k); far = r.random(k) < .25; b[far] = np.stack([i, (i+r.integers(1, n, size=k)) % n], 1)[far]; q = np.arange(k)
        for o in (0, n): y[q, o+b[:, 0]], y[q, o+b[:, 1]] = x[q, o+b[:, 1]], x[q, o+b[:, 0]]
        lb, sb = S.logpsi(y, True); g = np.log(r.random(k)) < 2*(lb-la); x[g] = y[g]; la[g] = lb[g]; acc += (g & (y != x).any(1)).mean()
    if w < 4 or w % 8 == 7: e = S.eloc(x); print(w+1, 'without weight', (la < -690).sum(), 'median log psi', round(float(np.median(la)), 1), 'energy/site', round(e.mean()/n, 5), f'{(time.time()-t)/n/k*1e3:.3f} ms per amplitude', flush=True)
