"""pack_hub.py STATE.npz OUT.msgpack: parameter file of hub_mps2.py from export_hub.py's state."""
import sys, numpy as np, flax
z = np.load(sys.argv[1]); m, d = z['meta'], z['data']; n = int(z['L'])*int(z['W']); J = int(max(m[:, 2].max(), m[:, 4].max()))+1; J += J % 2
at = np.zeros((n, 2*int(z['Nf'])+1, J, 4, 3), np.int32); o = 0
for i, N, j, k, j2, r, c in m: at[i, N, j, {0: 0, 2: 3}.get(k, 1+(j2 > j))] = o, r, c; o += int(r)*int(c)
assert o == len(d); t = dict(R=d, at=at, **{f'D{j}': np.zeros(int(max(m[m[:, 2] == j, 5].max(initial=1), m[m[:, 4] == j, 6].max(initial=1))), np.int8) for j in range(J)})
open(sys.argv[2], 'wb').write(flax.serialization.msgpack_serialize({'params': t})); print('MB', sum(v.nbytes for v in t.values())/1e6, 'largest block', int(m[:, 5:].max()), '2j <', J)
