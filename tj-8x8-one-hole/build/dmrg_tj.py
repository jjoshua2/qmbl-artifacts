"""Spin-symmetric DMRG for the verifier's J1-J2 and t-J lattices in any chain order, and expansion to its MPS format.
run:    cyl.py run INSTANCE_ID OUTDIR ORDER D:sweeps[n],...      n: with noise; ORDER = col, snake, fold or ring. Saved after every sweep, resumes.
export: cyl.py export INSTANCE_ID OUTDIR PACKED_DIR      final sweeps at the bond sizes in $BONDS (alloc.py), then the blocks for build.py
cost:   cyl.py cost INSTANCE_ID ORDER CHI"""
import sys, os, json, time, shutil, numpy as np
sys.path.insert(0, os.environ.get('QMBL_VERIFIER', '/home/claude/verifier'))
from qrec_verify import mps as VM
mode, iid = sys.argv[1:3]; inst = json.load(open(f"{os.environ.get('QMBL_DATA', '/home/claude/pub/qmbl/data')}/{iid}.json")); N = inst['n_sites']
basis, onsite, pairs = VM.hamiltonian_terms(inst, None); assert not onsite
name = iid.split('/')[1].split('_')[0].replace('rectangular-', '')
A = [int(v) for v in name.split('x')] if 'x' in name else [round(N**.5)]*2


def make_order(kind):                                      # order[chain position] = site x * A[1] + y; the short side runs fastest
    if kind.endswith('.npy'): return np.load(kind)
    if kind == 'ring': return np.array([k//2 if k % 2 == 0 else N-1-k//2 for k in range(N)])                             # a periodic chain, folded
    s, l = min(A), max(A); short_x = A[0] <= A[1]; sn = kind.startswith('snake')
    f = [0] + [v for k in range(1, s//2+1) for v in ((k, s-k) if k != s-k else (k,))] if 'fold' in kind else list(range(s))
    return np.array([(p*A[1]+q if short_x else q*A[1]+p) for q in range(l) for p in (f[::-1] if sn and q % 2 else f)])


if mode == 'cost':
    d = VM.BASES[basis]; chi = int(sys.argv[4]); dims = VM.build_mpo(inst, make_order(sys.argv[3])).bond_dims
    c = VM.cost_estimate([min(chi, d**min(k, N-k, 12)) for k in range(N+1)], dims, d); print(iid, 'largest operator bond', max(dims), {k: c[k] for k in ('tflop_energy', 'gb_energy')}); sys.exit()
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
out = sys.argv[3]; os.makedirs(out, exist_ok=True); dur = os.environ.get('DUR')
if mode == 'run' and not os.path.exists(f'{out}/order.npy'): np.save(f'{out}/order.npy', make_order(sys.argv[4]))
order = np.load(f'{out}/order.npy'); pos = np.argsort(order)
P = inst['params']; nel = P['N_up']+P['N_dn'] if basis == 'electron' else N; unit = 1 if basis == 'electron' else 4
scr = f'{out}/scr' if mode == 'run' else f'{out}/ex'
if mode == 'export': shutil.rmtree(scr, ignore_errors=True)
d = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SAnySU2, n_threads=int(os.environ.get('NT', '4')), stack_mem=int(float(os.environ.get('MEM', '4'))*1e9))
d.set_symmetry_groups('U1Fermi', 'SU2', 'SU2'); Q = d.bw.SX; d.initialize_system(n_sites=N, vacuum=Q(0, 0, 0), target=Q(nel, nel % 2, nel % 2), hamil_init=False)
r2 = 2**.5; s3 = -np.sqrt(3)/2
site = [(Q(0, 0, 0), 1), (Q(1, 1, 1), 1)]
ops = {'': np.eye(2), 'C': np.array([[0, 0], [1., 0]]), 'D': np.array([[0, r2], [0, 0.]])}
d.ghamil = d.get_custom_hamiltonian([site]*N, [ops]*N)
def operator(pin):                                         # pin: columns (long axis) that draw the holes in the starting sweeps
    b = d.expr_builder()
    add_terms(b)
    for i in range(N):
        y = (i % A[1]) if A[0] <= A[1] else i//A[1]; v = -.5*min(min(abs(y-c) for c in pin), 3) if pin else 0.     # electrons gain away from the pinned columns
        if v: p = int(pos[i]); b.add_term('(C+D)0', [p, p], r2*v)
    return d.get_mpo(b.finalize(adjust_order=True), algo_type=None, iprint=0)
def add_terms(b):
    for i, j, kind, c in pairs:
        i, j = int(pos[i]), int(pos[j])
        if kind == 'heis': b.add_term('((C+D)2+(C+D)2)0', [i, i, j, j], s3*c)
        elif kind == 'tjhop':
            for p, q in ((i, j), (j, i)): b.add_term('(C+D)0', [p, q], r2*c)
        elif kind == 'tjJ': b.add_term('((C+D)2+(C+D)2)0', [i, i, j, j], s3*c); b.add_term('((C+D)0+(C+D)0)0', [i, i, j, j], -c/2)
        else: raise SystemExit(kind)
mpo = operator({}); pin = {int(a.split(':')[0]): 1. for a in os.environ.get('PIN', '').split(',') if a}; npin = int(os.environ.get('NPIN', '4')); mpin = operator(pin) if pin and mode == 'run' else mpo
stf = f'{out}/state.json'
def restore():
    src = out if os.path.exists(stf) else dur
    for f in os.listdir(f'{src}/ck'): shutil.copy(f'{src}/ck/{f}', scr)
    return json.load(open(f'{src}/state.json')), d.load_mps('K', nroots=1)
if mode == 'run':
    if os.path.exists(stf) or dur and os.path.exists(f'{dur}/state.json'): st, ket = restore(); print('resumed after', len(st['log']), flush=True)
    else: st = {'log': []}; ket = d.get_random_mps(tag='K', bond_dim=int(sys.argv[5].split(':')[0]), nroots=1)
    steps = [(int(a.split(':')[0]), 'n' in a) for a in sys.argv[5].split(',') for _ in range(int(a.split(':')[1].strip('n')))]
    for k, (D, noisy) in enumerate(steps):
        if k < len(st['log']): continue
        t = time.time()
        E = d.dmrg(mpin if k < npin else mpo, ket, n_sweeps=1, bond_dims=[D], noises=[1e-4 if noisy else 0], thrds=[1e-6 if noisy else 1e-7], tol=0, iprint=0)
        E = float(np.ravel(E)[0])*unit; dw = float(np.max(d._dmrg.discarded_weights[-1])); st['log'].append([D, noisy, E, E/N, dw, round(time.time()-t)])
        t2 = f'{out}/ck.new'; shutil.rmtree(t2, ignore_errors=True); os.makedirs(t2)
        ket.save_data(); ket.info.save_data(f'{scr}/K-mps_info.bin')
        for f in os.listdir(scr):
            if '.MPS.' in f or 'K-mps_info' in f: shutil.copy(f'{scr}/{f}', t2)
        shutil.rmtree(f'{out}/ck', ignore_errors=True); os.rename(t2, f'{out}/ck'); json.dump(st, open(stf+'.n', 'w')); os.replace(stf+'.n', stf)
        if dur and (k % 4 == 3 or k == len(steps)-1): shutil.rmtree(dur+'/ck', ignore_errors=True); os.makedirs(dur, exist_ok=True); shutil.copytree(f'{out}/ck', dur+'/ck'); shutil.copy(stf, dur); shutil.copy(f'{out}/order.npy', dur)
        print(iid, k+1, D, 'n' if noisy else ' ', f'E={E:.6f} E/N={E/N/unit:.9f} dw={dw:.2e} {time.time()-t:.0f}s', flush=True)
    sys.exit()
from pyblock2.algebra.io import MPSTools
st, ket = restore(); D = int(os.environ.get('CUT', st['log'][-1][0])); t0 = time.time(); fout = sys.argv[4]
mult = json.load(open(os.environ['BONDS']))['mult'] if os.environ.get('BONDS') else [D]*(N+1)       # BONDS: json file with the multiplets kept at every bond (alloc.py)
def sweeps(ns, label, shift=0):
    d.dmrg(mpo, ket, n_sweeps=-1, bond_dims=[max(mult)]*ns, noises=[0]*ns, thrds=[1e-7]*ns, iprint=0, tol=0); G = d._dmrg
    row = [int(v) for v in mult[1:N]]+[1]; G.site_dependent_bond_dims = d.bw.b.VectorVectorUBond([d.bw.b.VectorUBond(row)]*ns); G.me.init_environments(False)
    G.solve(ns, ket.center == 0, 0); ket.save_data(); print(label, [unit*float(e[0]) for e in G.energies], f'{time.time()-t0:.0f}s', flush=True)
if ket.dot == 2: sweeps(int(os.environ.get('SW2', '2')), 'two-site sweeps at the chosen bonds')
if ket.dot != 1: ket = d.adjust_mps(ket, dot=1)[0]
sweeps(int(os.environ.get('SW', '4')), 'one-site sweeps'); print('center', ket.center, flush=True)
if ket.center != N-1: sweeps(1, 'one more')          # the alignment below needs the center at the right end
for r in (0, N-1): d.align_mps_center(ket, ref=r)
E = unit*float(d.expectation(ket, mpo, ket)/d.expectation(ket, d.get_identity_mpo(), ket)); print('energy', repr(E), 'per site', E/N/unit, flush=True)
py = MPSTools.from_block2(ket); two = lambda q: (int(q.n), int(q.twos)); os.makedirs(fout, exist_ok=True)
part = {}; size = parts = 0
def flush():
    global part, size, parts
    np.savez(f'{fout}/part{parts}.npz', **part); part = {}; size = 0; parts += 1
for k, T in enumerate(py.tensors):                         # the reduced blocks, a few files under 95 MB; build.py expands them
    for n, x in enumerate(T.blocks):
        q = [two(v) for v in x.q_labels]; r = np.array(x.reduced)
        if k == 0: r = r.reshape(1, *r.shape); q = [(0, 0)]+q
        elif k == N-1: r = r.reshape(*r.shape, 1); q = q+[(nel, 0)]
        if size+r.nbytes > 94e6: flush()
        part['_'.join(str(v) for v in (k, n, *q[0], *q[1], *q[2]))] = r[:, 0, :]; size += r.nbytes+400
flush()
json.dump(dict(instance_id=iid, basis=basis, N=N, electrons=nel, energy=E.hex(), order=order.tolist(), parts=parts, multiplets=max(mult)), open(f'{fout}/meta.json', 'w'), indent=1)
shutil.rmtree(scr, ignore_errors=True); print('packed', parts, f'{time.time()-t0:.0f}s', flush=True)
