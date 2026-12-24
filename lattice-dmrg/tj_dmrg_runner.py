"""SU(2) block2 DMRG for open tJ rectangles — yiannosste convergence protocol + hilbert/chilbert ordering.
python tjrun2.py Lx Ly J holes D1,D2,... threads outroot ordering [first_sweeps] [sweeps]
Key difference from tjrun.py: MULTIPLE thorough sweeps per chi stage (noise ramp ending in 3 clean sweeps),
so each bond dimension is properly converged before raising it. Checkpointed after every sweep, resumable.
Hamiltonian verified against Q-19's tJ branch terms; validated vs exact ED at 4x4."""
import sys, os, time, json, shutil
sys.path.insert(0,'/tmp/b2tj')
from gilbert import make_gilbert
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
Lx, Ly = int(sys.argv[1]), int(sys.argv[2])
J = float(sys.argv[3]); nh = int(sys.argv[4])
Dstages = [int(c) for c in sys.argv[5].split(',')]
nt = int(sys.argv[6]); root = sys.argv[7] if len(sys.argv) > 7 else '/tmp/b2tj/st'
ordering = sys.argv[8] if len(sys.argv) > 8 else 'snake'
first_sweeps = int(sys.argv[9]) if len(sys.argv) > 9 else 12
sweeps = int(sys.argv[10]) if len(sys.argv) > 10 else 6
name = f'{Lx}x{Ly}_J{J}_h{nh}' + ('' if ordering=='snake' else '_'+ordering)
out = f'{root}/{name}'; os.makedirs(out, exist_ok=True)
stf = f'{out}/state.json'
N = Lx * Ly
def _snake(x, y): return x * Ly + (y if x % 2 == 0 else Ly - 1 - y)
def _hilbert(x, y):
    nbits = max(Lx, Ly).bit_length() - 1
    d0 = 0; xx, yy = x, y
    s = 1 << (nbits - 1)
    while s:
        rx = 1 if xx & s else 0; ry = 1 if yy & s else 0
        d0 += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx: xx = (Lx - 1) - xx; yy = (Ly - 1) - yy
            xx, yy = yy, xx
        s >>= 1
    return d0
def _d2xy(n, dd):
    x=y=0; t=dd; s=1
    while s < n:
        rx = 1 & (t // 2); ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1: x = s-1-x; y = s-1-y
            x, y = y, x
        x += s*rx; y += s*ry
        t //= 4; s *= 2
    return x, y
def _make_chilbert(Lx, Ly):
    n = 1
    while n < max(Lx, Ly): n *= 2
    ov = []
    for idx in range(n*n):
        cx, cy = _d2xy(n, idx)
        if cx < Lx and cy < Ly: ov.append((cx, cy))
    tbl = {c: p for p, c in enumerate(ov)}
    return lambda x, y: tbl[(x, y)]
_chilbert = _make_chilbert(Lx, Ly) if ordering == 'chilbert' else None
def _make_ysnake(Lx, Ly):
    if Lx <= Ly:
        order = [x*Ly + y for y in range(Ly) for x in (range(Lx) if y%2==0 else range(Lx-1,-1,-1))]
    else:
        order = [x*Ly + y for x in range(Lx) for y in (range(Ly) if x%2==0 else range(Ly-1,-1,-1))]
    pos = {s: k for k, s in enumerate(order)}
    return lambda x, y: pos[x*Ly + y]
_ysnake = _make_ysnake(Lx, Ly) if ordering == 'ysnake' else None
_gilbert = make_gilbert(Lx, Ly) if ordering == 'gilbert' else None

ix = {'snake': _snake, 'hilbert': _hilbert, 'chilbert': _chilbert, 'ysnake': _ysnake, 'gilbert': _gilbert}[ordering]
nn = [(ix(x,y), ix(x+a,y+b)) for x in range(Lx) for y in range(Ly) for a,b in ((1,0),(0,1)) if x+a<Lx and y+b<Ly]
# build flat sweep schedule: (chi, noise, thrd) per sweep, yiannosste protocol
def build(Ds, nf, ns):
    flat = []
    for n, D in enumerate(Ds):
        first = (n == 0)
        cnt = nf if first else ns
        if first:
            noises = [1e-3]*(cnt-8) + [1e-4]*3 + [1e-5]*2 + [0.0]*3
        else:
            noises = [1e-5]*(cnt-3) + [0.0]*3
        thrds = [1e-6]*(cnt-3) + [1e-8]*3
        for i in range(cnt):
            flat.append((D, noises[i], thrds[i]))
    return flat
flat = build(Dstages, first_sweeps, sweeps)
scr = f'/tmp/b2tj/scr_{name}'
d = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SAnySU2, n_threads=nt, stack_mem=int(4e9))
d.set_symmetry_groups('U1Fermi','SU2','SU2'); Q = d.bw.SX
ne = N - nh
d.initialize_system(n_sites=N, vacuum=Q(0,0,0), target=Q(ne, ne % 2, ne % 2), hamil_init=False)
r2 = 2**.5
basis = [[(Q(0,0,0),1),(Q(1,1,1),1)]]*N
ops = [{"":np.eye(2),"C":np.array([[0,0],[1.,0]]),"D":np.array([[0,r2],[0,0.]])}]*N
d.ghamil = d.get_custom_hamiltonian(basis, ops)
b = d.expr_builder()
s3 = -np.sqrt(3)/2
for i,j in nn:
    b.add_term("(C+D)0",[i,j,j,i],-r2)
    b.add_term("((C+D)2+(C+D)2)0",[i,i,j,j],s3*J)
    b.add_term("((C+D)0+(C+D)0)0",[i,i,j,j],-J/4*2)
mpo = d.get_mpo(b.finalize(adjust_order=True), algo_type=None, iprint=0)
if os.path.exists(stf):
    st = json.load(open(stf))
    for f in os.listdir(f'{out}/ck'): shutil.copy(f'{out}/ck/{f}', scr)
    ket = d.load_mps('K', nroots=1)
    print('resumed at sweep', st['done'], flush=True)
else:
    st = {'done': 0, 'log': []}
    ket = d.get_random_mps(tag="K", bond_dim=flat[0][0], nroots=1)
def save():
    t = f'{out}/ck.new'; shutil.rmtree(t, ignore_errors=True); os.makedirs(t)
    ket.save_data(); ket.info.save_data(f'{scr}/K-mps_info.bin')
    for f in os.listdir(scr):
        if '.MPS.' in f or 'K-mps_info' in f or '.MPS.INFO.' in f: shutil.copy(f'{scr}/{f}', t)
    shutil.rmtree(f'{out}/ck.old', ignore_errors=True)
    if os.path.exists(f'{out}/ck'): os.rename(f'{out}/ck', f'{out}/ck.old')
    os.rename(t, f'{out}/ck'); json.dump(st, open(stf+'.n','w')); os.replace(stf+'.n', stf)
while st['done'] < len(flat):
    k = st['done']; D, nz, th = flat[k]; t = time.time()
    E = d.dmrg(mpo, ket, n_sweeps=1, bond_dims=[D], noises=[nz], thrds=[th], tol=1e-9, iprint=0)
    E = float(np.ravel(E)[0])
    st['done'] += 1; st['log'].append([D, E/N]); save()
    print(name, k+1, D, 'noise' if nz>0 else 'clean', '%.9f'% (E/N), 'wall=%.0f'%(time.time()-t), flush=True)
# final proper expectation measurement
kc = d.copy_mps(ket, tag='EVC'); kc = d.adjust_mps(kc, dot=1)[0]
ee = d.expectation(kc, mpo, kc) / d.expectation(kc, d.get_identity_mpo(), kc)
st['expectation_per_site'] = ee/N; st['expectation_total'] = ee
json.dump(st, open(stf+'.n','w')); os.replace(stf+'.n', stf)
print('DONE E/site %.9f total %.9f (expectation)' % (ee/N, ee), flush=True)
