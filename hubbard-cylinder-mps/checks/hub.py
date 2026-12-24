import numpy as np, ctypes, os
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libhub.so')); P = lambda a: ctypes.c_void_p(a.ctypes.data); I6 = ctypes.c_int64
class Hub:
    def __init__(s, f, U):
        z = np.load(f); m, d = np.ascontiguousarray(z['meta'], np.int32), np.ascontiguousarray(z['data'], np.float32); s.L, s.W, s.Nf = int(z['L']), int(z['W']), int(z['Nf']); s.n = s.L*s.W
        lib.hub_init(s.L, s.W, s.Nf, ctypes.c_double(U), len(m), P(m), P(d), I6(len(d)))
    def logpsi(s, x, cached=False):
        x = np.ascontiguousarray(x, np.int8); a, g = np.empty(len(x)), np.empty(len(x)); lib.hub_logpsi(P(x), I6(len(x)), int(cached), P(a), P(g)); return a, g
    def eloc(s, x): x = np.ascontiguousarray(x, np.int8); e = np.empty(len(x)); lib.hub_eloc(P(x), I6(len(x)), P(e)); return e
