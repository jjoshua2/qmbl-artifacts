"""pack_tj.py STATE.npz OUT.msgpack: parameter file of tj_any.py from export_tj.py's state."""
import sys, numpy as np, flax
from tj import mean


def tables(z):                                                     # order, and the slots in which the kernel keeps the sites that wait for a later neighbour
    L, W, order = int(z['L']), int(z['W']), z['order']; n = L*W; pos = np.argsort(order); late = [[] for _ in range(n)]
    for a, b in [(x*L+y, (x+1) % W*L+y) for x in range(W if z['wrap'] else W-1) for y in range(L)]+[(x*L+y, x*L+y+1) for x in range(W) for y in range(L-1)]: a, b = sorted((pos[a], pos[b])); late[a].append(b)
    now, held, keep = [], [], []
    for p in range(n):
        held.append(list(now)); now = [a if a >= 0 and max(late[a]) > p else -1 for a in now]
        if late[p]:
            if -1 not in now: now.append(-1)
            k = now.index(-1); now[k] = p; keep.append(k)
        else: keep.append(-1)
    K = max(map(len, held)); held = np.array([h+[-1]*(K-len(h)) for h in held], np.int32)
    return dict(order=np.asarray(order, np.int32), held=held, close=np.array([[a >= 0 and p in late[a] for a in h] for p, h in enumerate(held)]), keep=np.array([K if k < 0 else k for k in keep], np.int32))


z = np.load(sys.argv[1]); m, d = z['meta'], z['data']; n = len(z['order']); J = int(max(m[:, 2].max(), m[:, 4].max()))+1; J += J % 2
W = int(z['W']); S = np.ones((n+1, J), int)
for i, N, j, k, j2, r, c in m: S[i, j] = max(S[i, j], r); S[i+1, j2] = max(S[i+1, j2], c)
at = np.zeros((n, int(z['Ne'])+1, J, 3, 3), np.int32); o = 0
for i, N, j, k, j2, r, c in m: at[i, N, j, 0 if k == 0 else 1+(j2 > j)] = o, r, c; o += int(r)*int(c)
assert o == len(d); t = dict(R=d, **tables(z), at=at, mean=mean(m, n, int(z['Ne'])), D={f'{y}_{j}': np.zeros(int(S[y*W:y*W+W+1, j].max()), np.int8) for y in range(n//W) for j in range(J)})
open(sys.argv[2], 'wb').write(flax.serialization.msgpack_serialize({'params': t})); print('MB', (d.nbytes+at.nbytes)/1e6, 'largest block', int(m[:, 5:].max()), '2j <', J)
