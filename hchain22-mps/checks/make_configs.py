"""Reference log psi for op_verify.py logpsi-check, contracted in numpy, independent of the C++ code.
usage: make_configs.py STATE.bin OUT.npz [n_configs]"""
import sys, struct, numpy as np
b = open(sys.argv[1], 'rb').read(); o = 0
def rd(k):
    global o; v = struct.unpack_from(f'<{k}i', b, o); o += 4 * k; return v
magic, n = rd(2); assert magic == 0x4d505331; T = []
for i in range(n):
    d = {}
    for _ in range(rd(1)[0]):
        s, nl, zl, r, c = rd(5); d[s, nl, zl] = np.frombuffer(b, '<f8', r * c, o).reshape(r, c); o += 8 * r * c
    T.append(d)
assert o == len(b)
rng = np.random.default_rng(7); m = int(sys.argv[3]) if len(sys.argv) > 3 else 64; X = []; L = []
while len(X) < m:
    x = np.zeros(2 * n, np.int8)
    if len(X) % 2: # Neel order with a few random hops: the typical region
        x[1:n:2] = 1; x[n:2*n:2] = 1
        for _ in range(rng.integers(0, 4)):
            h = n * rng.integers(0, 2); j = rng.integers(0, n - 1); x[[h + j, h + j + 1]] = x[[h + j + 1, h + j]]
    else:
        for h in (0, n): x[h + rng.choice(n, n // 2, replace=False)] = 1
    v = np.ones((1, 1)); N = Z = 0
    for i in range(n):
        s = int(x[n + i] + 2 * x[i])
        if (s, N, Z) not in T[i]: v = None; break
        v = v @ T[i][s, N, Z]; N += (0, 1, 1, 2)[s]; Z += (0, 1, -1, 0)[s]
    if v is None or abs(v[0, 0]) < 1e-200: continue
    inv = sum(x[n + a] * x[c] for c in range(n) for a in range(c + 1))
    a = v[0, 0] * (-1) ** int(inv); X.append(x); L.append(np.log(abs(a)) + (1j * np.pi if a < 0 else 0))
np.savez(sys.argv[2], x=np.array(X), logpsi=np.array(L)); print(len(X), 'configurations, log|psi| from', min(np.real(L)), 'to', max(np.real(L)))
