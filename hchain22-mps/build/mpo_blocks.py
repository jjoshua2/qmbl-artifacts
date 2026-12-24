"""Dense operator blocks by quantum numbers, from the sparse entries of mpo.py."""
import numpy as np

dn, dz = (0, 1, 1, 2), (0, 1, -1, 0)
def blocks(W, dims):
    """dense blocks by quantum numbers: per site {(s, class, d): (class', matrix)}; class = ket minus bra electrons to the left"""
    cls = {0: (0, 0)}; idx = {(0, 0): {0: 0}}; out = []
    for i, rows in enumerate(W):
        nc = {}
        for wl, s, d, wr, v in rows:
            if wl not in cls: continue
            c = cls[wl]; k = (c[0] + dn[d] - dn[s], c[1] + dz[d] - dz[s]); assert nc.setdefault(wr, k) == k
        ni = {}
        for w in sorted(nc): ni.setdefault(nc[w], {})[w] = len(ni.get(nc[w], {}))
        B = {}
        for wl, s, d, wr, v in rows:
            if wl not in cls: continue
            c = cls[wl]; k = nc[wr]
            m = B.setdefault((s, c, d), (k, np.zeros((len(idx[c]), len(ni[k])))))[1]; m[idx[c][wl], ni[k][wr]] = v
        out.append(B); cls, idx = nc, ni
    return out
