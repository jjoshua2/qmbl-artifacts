"""pack_tj.py STATE.npz OUT.msgpack: parameter file of tj_mps.py from export_tj.py's state."""
import sys, numpy as np, flax


def mean(m, n, Ne):                                                # electrons left of each bond, averaged over the kept multiplets
    a = np.zeros(n+1); a[n] = Ne
    for p in range(n):
        q = {(N, j): r for i, N, j, k, j2, r, c in m[m[:, 0] == p].tolist()}; a[p] = sum(N*r for (N, j), r in q.items())/sum(q.values())
    return a


z = np.load(sys.argv[1]); m, d = z['meta'], z['data']; n = len(z['order']); J = int(max(m[:, 2].max(), m[:, 4].max()))+1; J += J % 2
W = int(z['W']); S = np.ones((n+1, J), int)
for i, N, j, k, j2, r, c in m: S[i, j] = max(S[i, j], r); S[i+1, j2] = max(S[i+1, j2], c)
at = np.zeros((n, int(z['Ne'])+1, J, 3, 3), np.int32); o = 0
for i, N, j, k, j2, r, c in m: at[i, N, j, 0 if k == 0 else 1+(j2 > j)] = o, r, c; o += int(r)*int(c)
assert o == len(d); t = dict(R=d, at=at, mean=mean(m, n, int(z['Ne'])), D={f'{y}_{j}': np.zeros(int(S[y*W:y*W+W+1, j].max()), np.int8) for y in range(n//W) for j in range(J)})
open(sys.argv[2], 'wb').write(flax.serialization.msgpack_serialize({'params': t})); print('MB', (d.nbytes+at.nbytes)/1e6, 'largest block', int(m[:, 5:].max()), '2j <', J)
