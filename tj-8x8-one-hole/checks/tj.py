import numpy as np, ctypes, os
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libtj.so')); P = lambda a: ctypes.c_void_p(a.ctypes.data); I6 = ctypes.c_int64
def mean(m, n, Ne):                                                # electrons left of each bond, averaged over the kept multiplets
    a = np.zeros(n+1); a[n] = Ne
    for p in range(n):
        q = {(N, j): r for i, N, j, k, j2, r, c in m[m[:, 0] == p].tolist()}; a[p] = sum(N*r for (N, j), r in q.items())/sum(q.values())
    return a
class Hub:
    def __init__(s, f, J):
        z = np.load(f); m, d = np.ascontiguousarray(z['meta'], np.int32), np.ascontiguousarray(z['data'], np.float32); s.L, s.W, s.Ne = int(z['L']), int(z['W']), int(z['Ne']); o = np.ascontiguousarray(z['order'], np.int32); s.n = s.L*s.W; z0 = mean(m, s.n, s.Ne)
        lib.hub_init(int(z['wrap']), s.L, s.W, s.Ne, ctypes.c_double(J), P(o), P(z0), len(m), P(m), P(d), I6(len(d)))
    def logpsi(s, x, cached=False):
        x = np.ascontiguousarray(x, np.int8); a, g = np.empty(len(x)), np.empty(len(x)); lib.hub_logpsi(P(x), I6(len(x)), int(cached), P(a), P(g)); return a, g
    def eloc(s, x): x = np.ascontiguousarray(x, np.int8); e = np.empty(len(x)); lib.hub_eloc(P(x), I6(len(x)), P(e)); return e
    def groups(s, x, at):
        x = np.ascontiguousarray(x, np.int8); at = np.ascontiguousarray(at, np.int64); a, g = np.empty(len(x)), np.empty(len(x)); lib.hub_groups(P(x), P(at), I6(len(at)-1), P(a), P(g)); return a, g
