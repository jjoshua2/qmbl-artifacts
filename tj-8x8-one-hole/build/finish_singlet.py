"""A t-J state with total spin 1/2 plus one far away spin 1/2 that couples to nothing, together a singlet: one-site sweeps then lose nothing
at a bond, because left and right blocks have the same multiplets. usage: ghost.py INSTANCE FROM_CK ORDER.npy OUTDIR SWEEPS EXPORT.npz"""
import sys, os, json, time, shutil, tempfile, numpy as np
from collections import Counter
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
from pyblock2.algebra.core import MPS, Tensor, SubTensor
sys.path.insert(0, '/home/claude/verifier'); from qrec_verify import mps as VM
inst = json.load(open(sys.argv[1])); ck, order, out, ns, dst = sys.argv[2], np.load(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
N = inst['n_sites']; P = inst['params']; nel = P['N_up']+P['N_dn']; assert nel % 2 == 1; dur = os.environ.get('DUR')
W, L = [int(v) for v in inst['lattice'].replace('rectangular-', '').split('x')] if 'x' in inst['lattice'] else [round(N**.5)]*2; wrap = int(inst['boundary'] == 'PO')
r2 = 2**.5; s3 = -np.sqrt(3)/2; OPS = {'': np.eye(2), 'C': np.array([[0, 0], [1., 0]]), 'D': np.array([[0, r2], [0, 0.]])}


def driver(scr, n, target):
    os.makedirs(scr, exist_ok=True)
    d = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SAnySU2, n_threads=int(os.environ.get('NT', '4')), stack_mem=int(float(os.environ.get('MEM', '4'))*1e9))
    d.set_symmetry_groups('U1Fermi', 'SU2', 'SU2'); Q = d.bw.SX; d.initialize_system(n_sites=n, vacuum=Q(0, 0, 0), target=Q(*target), hamil_init=False); return d, Q


def tensors(d, k, n):
    if k.dot != 1: k = d.adjust_mps(k, dot=1)[0]
    d.align_mps_center(k, ref=n-1)
    if k.canonical_form[-1] == 'K': k.load_mutable(); k.info.load_mutable(); k.flip_fused_form(n-1, None, d.prule); k.save_data()
    return MPSTools.from_block2(k)


if not os.path.exists(f'{out}/mps.npz'):
    tmp = tempfile.mkdtemp(dir='.', prefix='gh_'); [shutil.copy(f'{ck}/{f}', tmp) for f in os.listdir(ck)]
    d, Q = driver(tmp, N, (nel, 1, 1)); py = tensors(d, d.load_mps('K', nroots=1), N); rows = []
    for i, t in enumerate(py.tensors):
        for b in t.blocks:
            q = [(int(v.n), int(v.twos)) for v in b.q_labels]; a = np.asarray(b.reduced)
            if i == N-1 and len(q) == 2: q, a = q+[(nel, 1)], a[..., None]
            rows.append((i, q, a))
    os.makedirs(out, exist_ok=True); shutil.rmtree(tmp); np.savez(f'{out}/mps.npz', q=np.array([[i, len(q)]+[v for x in q for v in x]+[0]*(6-2*len(q)) for i, q, a in rows]), **{f'a{k}': a for k, (i, q, a) in enumerate(rows)}); print('written, run the same command again', flush=True); os.execv(sys.executable, [sys.executable, '-u']+sys.argv)
z = np.load(f'{out}/mps.npz'); scr = f'{out}/scr'; shutil.rmtree(scr, ignore_errors=True); d, Q = driver(scr, N+1, (nel+1, 0, 0)); par = lambda n, j: Q(int(n), int(j), int(j))
site, ghost = [(Q(0, 0, 0), 1), (Q(1, 1, 1), 1)], [(Q(1, 1, 1), 1)]
d.ghamil = d.get_custom_hamiltonian([site]*N+[ghost], [OPS]*N+[{'': np.eye(1)}])
T = [[] for _ in range(N+1)]
for k, r in enumerate(z['q'].tolist()): T[r[0]].append(SubTensor(q_labels=tuple(par(r[2+2*v], r[3+2*v]) for v in range(r[1])), reduced=np.array(z[f'a{k}'])))
T[N].append(SubTensor(q_labels=(par(nel, 1), par(1, 1)), reduced=np.ones((1, 1))))
print('shapes', T[0][0].reduced.shape, T[1][0].reduced.shape, T[N-1][0].reduced.shape, flush=True)
new = lambda: MPSTools.to_block2(MPS([Tensor(blocks=t) for t in T]), [Counter({Q(0, 0, 0): 1, Q(1, 1, 1): 1}) for _ in range(N)]+[Counter({Q(1, 1, 1): 1})], center=N, tag='G')
st = dict(done=0, part=None); src = next((p for p in (out, dur) if p and os.path.exists(f'{p}/seg.json')), None)
if src:
    [shutil.copy(f'{src}/ck/{f}', scr) for f in os.listdir(f'{src}/ck')]; st = json.load(open(f'{src}/seg.json')); ket = d.load_mps('G', nroots=1)
    if st['part']: d.fix_restarting_mps = lambda m: None
    print('continue from', src, 'center', ket.center, st, flush=True)
else: ket = new()
_, _, pairs = VM.hamiltonian_terms(inst, None); pos = np.argsort(order); b = d.expr_builder()
for i, j, kind, c in pairs:
    i, j = int(pos[i]), int(pos[j])
    if kind == 'tjhop':
        for p, q in ((i, j), (j, i)): b.add_term('(C+D)0', [p, q], r2*c)
    else: b.add_term('((C+D)2+(C+D)2)0', [i, i, j, j], s3*c); b.add_term('((C+D)0+(C+D)0)0', [i, i, j, j], -c/2)
mpo = d.get_mpo(b.finalize(adjust_order=True), algo_type=None, iprint=0); im = d.get_identity_mpo(); en = lambda: d.expectation(ket, mpo, ket)/d.expectation(ket, im, ket)
D = ket.info.get_max_bond_dimension(); print('start', en() if not st['part'] else '', 'largest bond', D, 'center', ket.center, 'dot', ket.dot, flush=True)


def export():
    print('before', en(), ket.center, ket.canonical_form); k = d.copy_mps(ket, tag='X'); py = tensors(d, k, N+1); print('after', d.expectation(k, mpo, k), d.expectation(k, im, k), k.canonical_form, k.info.get_max_bond_dimension()); meta, data = [], []
    g = {(int(b.q_labels[0].n), int(b.q_labels[0].twos)): np.asarray(b.reduced).ravel() for b in py.tensors[N].blocks}; assert list(g) == [(nel, 1)], g
    for i, t in enumerate(py.tensors[:N]):
        for b in t.blocks:
            q = [(int(v.n), int(v.twos)) for v in b.q_labels]; a = np.asarray(b.reduced)
            if i == N-1: a = (a @ g[q[-1]])[..., None]
            if i == 0 and len(q) == 2: q, a = [(0, 0)]+q, a[None]
            a = a[:, 0]; meta.append([i, *q[0], q[1][0], q[2][1], *a.shape]); data.append(a.astype(np.float32).ravel())
    data = np.concatenate(data)*1.; m = np.array(meta, np.int32); f = f'{dst}.tmp.npz'; np.savez(f, meta=m, data=data.astype(np.float32), order=order, wrap=wrap, L=L, W=W, Ne=nel); os.replace(f, dst)
    if dur: os.makedirs(dur, exist_ok=True); shutil.copy(dst, dur)
    print('blocks', len(m), 'MB', data.nbytes/1e6, flush=True)


def put(to, frm):
    os.makedirs(to, exist_ok=True); t = f'{to}/ck.new'; shutil.rmtree(t, ignore_errors=True); os.makedirs(t)
    for f in os.listdir(frm):
        if '.G.' in f or 'G-mps_info' in f: shutil.copy(f'{frm}/{f}', t)
    shutil.rmtree(f'{to}/ck.old', ignore_errors=True)
    if os.path.exists(f'{to}/ck'): os.rename(f'{to}/ck', f'{to}/ck.old')
    os.rename(t, f'{to}/ck'); json.dump(st, open(f'{to}/seg.n', 'w')); os.replace(f'{to}/seg.n', f'{to}/seg.json')


def save():
    global last
    ket.save_data(); ket.info.save_data(f'{scr}/G-mps_info.bin'); put(out, scr); last = time.time(); dur and put(dur, f'{out}/ck'); print(f'   saved at center {ket.center}', flush=True)


M = N+1; piece = int(os.environ.get('PIECE', '6')); last = time.time(); every = float(os.environ.get('EVERY', '300'))
for s in range(st['done'], ns):
    t = time.time(); fw = st['part']['fw'] if st['part'] else ket.center == 0; e = st['part']['e'] if st['part'] else []
    d.dmrg(mpo, ket, n_sweeps=-1, bond_dims=[D], noises=[0], thrds=[1e-7], tol=0, iprint=0); G = d._dmrg; G.me.init_environments(False); print(f'one-site sweep {s+1} environments {time.time()-t:.0f}s', flush=True)
    while True:
        c = ket.center
        if fw: G.sweep_end_site = M if c+piece+1 > M-2 else c+piece
        else: G.sweep_start_site = 0 if c-piece < 2 else c-piece+1
        G.solve(1, fw, 0); e.append(min(float(np.ravel(x)[0]) for x in G.sweep_energies)); print(f'   {c}->{ket.center} E={e[-1]:.6f} dw={float(max(G.sweep_discarded_weights)):.1e} {time.time()-t:.0f}s', flush=True)
        if ket.center == (M-1 if fw else 0): break
        if time.time()-last > every: st['part'] = dict(fw=fw, e=e); save()
    st['part'] = None; st['done'] = s+1; save(); print(f'one-site sweep {s+1} lowest {min(e):.6f} bond {ket.info.get_max_bond_dimension()} {time.time()-t:.0f}s', flush=True)
    if ket.center == N: export()        # only from the right end, where the tensors are left-coupled
