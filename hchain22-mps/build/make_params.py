"""Parameter file of hchain_mps.py from a block file of export.py. make_params.py INSTANCE.json STATE.bin OUT.msgpack [cutoff]
Also adds the shapes of the operator blocks to layout.json."""
import sys, json, pathlib, numpy as np, flax
from readbin import read
from mpo import mpo_entries
from mpo_blocks import blocks
inst = json.load(open(sys.argv[1])); T = read(sys.argv[2]); n = len(T); p = {}; QQ = []
for i, D in enumerate(T):
    q = sorted({k[1:] for k in D}); dl, dr = max(v.shape[0] for v in D.values()), max(v.shape[1] for v in D.values())
    A = np.zeros((4, len(q) + 1, dl, dr)); Q = np.full((n + 1, 2 * n + 1), len(q), np.int32)
    for (s, N, Z), v in D.items(): A[s, q.index((N, Z)), :v.shape[0], :v.shape[1]] = v
    for j, (N, Z) in enumerate(q): Q[N, Z + n] = j
    p[f'A{i}'] = A; QQ.append(Q)
W, dims, e0 = mpo_entries(inst, 'FastBlockedSVD', float(sys.argv[4]) if len(sys.argv) > 4 else 1e-17)
p['Q'] = np.array(QQ); L = []; F = []
for i, B in enumerate(blocks(W, dims)):
    for (s, c, t), (k, m) in sorted(B.items()): L.append([i, s, *c, t, *m.shape]); F.append(m.ravel())
p['W'] = np.concatenate(F); f = pathlib.Path('layout.json'); a = json.loads(f.read_text()) if f.exists() else {}
a[inst['instance_id']] = L; f.write_text('{\n' + ',\n'.join(json.dumps(k) + ': ' + json.dumps(a[k], separators=(',', ':')) for k in sorted(a)) + '\n}\n')
p['E0'] = np.array(e0)
open(sys.argv[3], 'wb').write(flax.serialization.msgpack_serialize({'params': p}))
print(sys.argv[3], 'operator bonds', max(dims), 'numbers', sum(v.size for v in p.values()))
