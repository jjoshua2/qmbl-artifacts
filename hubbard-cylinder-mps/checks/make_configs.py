"""Reference log psi for op_verify.py logpsi-check, contracted in numpy with Clebsch-Gordan coefficients from Racah's formula. Shares no code
with hub_mps2.py or hub.cpp. usage: make_configs.py STATE.npz OUT.npz [n_configs]   (STATE.npz from build/export_hub.py)"""
import sys, functools, numpy as np
from math import factorial as F, sqrt
z = dict(np.load(sys.argv[1])); m = int(sys.argv[3]) if len(sys.argv) > 3 else 48
L, W, Nf = int(z['L']), int(z['W']), int(z['Nf']); n = L * W; T = {}; o = 0
for i, N, j, k, j2, r, c in z['meta'].tolist(): T[i, N, j, k, j2] = z['data'][o:o + r * c].reshape(r, c).astype(float); o += r * c


@functools.lru_cache(None)
def cg(a, ma, mb, c):                                            # <a/2 ma/2, 1/2 mb/2 | c/2 (ma+mb)/2>, arguments doubled
    b, mc = 1, ma + mb; h = lambda v: v // 2; f = lambda v: F(h(v))
    if abs(ma) > a or abs(mc) > c: return 0.0
    g = (c + 1) * f(a + b - c) * f(c + a - b) * f(c - a + b) / F(h(a + b + c) + 1)
    g *= f(c + mc) * f(c - mc) * f(a - ma) * f(a + ma) * f(b - mb) * f(b + mb); t = 0.0
    for k in range(h(a + b + c) + 1):
        q = [k, h(a + b - c) - k, h(a - ma) - k, h(b + mb) - k, h(c - b + ma) + k, h(c - a - mb) + k]
        if min(q) >= 0: t += (-1) ** k / np.prod([float(F(v)) for v in q])
    return sqrt(g) * t


def psi(up, dn):                                                  # occupations by lattice site x L + y, x around, y along
    v, N, M, order = {0: np.ones(1)}, 0, 0, []
    for y in range(L):
        for x in range(W):
            a = x * L + y; u, d = int(up[a]), int(dn[a]); w = {}
            if u: order.append(n + a)                             # the chain creates up before down on each site
            if d: order.append(a)
            for j, vec in v.items():
                for j2 in ((j - 1, j + 1) if u + d == 1 else (j,)):
                    t = T.get((y * W + x, N, j, u + d, j2))
                    if t is None or j2 < abs(M + u - d): continue
                    w[j2] = w.get(j2, 0) + (cg(j, M, u - d, j2) if u + d == 1 else 1.0) * vec @ t
            v, N, M = w, N + u + d, M + u - d
    p = np.array(order); swaps = int((p[:, None] > p[None, :])[np.triu_indices(len(p), 1)].sum())
    return (-1) ** swaps * float(v[0][0]) if 0 in v else 0.0


rng = np.random.default_rng(7); X, A = [], []
while len(X) < m:
    up, dn = np.zeros(n, np.int8), np.zeros(n, np.int8); up[rng.choice(n, Nf, False)] = 1
    free = np.flatnonzero(up == 0) if len(X) % 2 else np.arange(n)      # every second one without doubly occupied sites
    dn[rng.choice(free, Nf, False)] = 1; a = psi(up, dn)
    if a: X.append(np.concatenate([dn, up])); A.append(np.log(abs(a)) + 1j * np.pi * (a < 0))
np.savez(sys.argv[2], x=np.array(X), logpsi=np.array(A)); print(len(X), 'configurations, log|psi| from', min(np.real(A)), 'to', max(np.real(A)))
