"""Reference log psi for op_verify.py logpsi-check, contracted in numpy with Clebsch-Gordan coefficients from Racah's formula. Shares no code
with tj_mps.py or tj.cpp. usage: make_configs.py STATE.npz OUT.npz [n_configs]   (STATE.npz from build/export_tj.py)"""
import sys, functools, numpy as np
from math import factorial as F, sqrt
z = dict(np.load(sys.argv[1])); m = int(sys.argv[3]) if len(sys.argv) > 3 else 48
L, W, Ne = int(z['L']), int(z['W']), int(z['Ne']); n = L * W; site = z['order'].tolist(); T = {}; o = 0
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


def psi(up, dn):                                                  # occupations by lattice site; site[p] is the one at chain position p
    v, N, M, order = {0: np.ones(1)}, 0, 0, []
    for p, a in enumerate(site):
            u, d = int(up[a]), int(dn[a]); w = {}
            if u: order.append(n + a)                             
            if d: order.append(a)
            for j, vec in v.items():
                for j2 in ((j - 1, j + 1) if u + d == 1 else (j,)):
                    t = T.get((p, N, j, u + d, j2))
                    if t is None or j2 < abs(M + u - d): continue
                    w[j2] = w.get(j2, 0) + (cg(j, M, u - d, j2) if u + d == 1 else 1.0) * vec @ t
            v, N, M = w, N + u + d, M + u - d
    p = np.array(order); swaps = int((p[:, None] > p[None, :])[np.triu_indices(len(p), 1)].sum())
    return (-1) ** swaps * float(v[Ne % 2][0]) if Ne % 2 in v else 0.0                 # total spin 0, or 1/2 for an odd electron number


rng = np.random.default_rng(7); X, A = [], []; tries = 0
while len(X) < m:                                                 # an antiferromagnet with holes near columns L/5 and 3L/4 and up to 12 swapped pairs
    tries += 1; spin = np.array([(a // L + a % L) % 2 for a in range(n)]); col = np.arange(n) % L; h = (n - Ne) // 2
    w = np.exp(-((col - L / 5) / 1.5) ** 2) + np.exp(-((col - .72 * L) / 1.5) ** 2)
    hole = rng.choice(np.flatnonzero(spin == 1), 1) if n - Ne == 1 else np.concatenate([rng.choice(np.flatnonzero(spin == q), h, False, w[spin == q] / w[spin == q].sum()) for q in (0, 1)]); up, dn = (spin == 0).astype(int), (spin == 1).astype(int); up[hole] = dn[hole] = 0
    for _ in range(rng.integers(0, 13)):
        a = rng.integers(n); b = a + 1 if a % L < L - 1 else a - 1
        for q in (up, dn): q[a], q[b] = q[b], q[a]
    a = psi(up, dn)
    if a: X.append(np.concatenate([dn, up]).astype(np.int8)); A.append(np.log(abs(a)) + 1j * np.pi * (a < 0))
np.savez(sys.argv[2], x=np.array(X), logpsi=np.array(A)); print(len(X), 'of', tries, 'configurations have weight, log|psi| from', min(np.real(A)), 'to', max(np.real(A)))
