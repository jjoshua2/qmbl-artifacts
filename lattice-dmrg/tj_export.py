"""Expand a saved SU(2) tJ state to Sz-resolved electron-basis tensors in qmbl-mps format.
python tjexport.py Lx Ly J holes OUT.h5
Generalizes Q-19's J1J2 export.py: physical space = empty (j=0) + doublet (j=1/2).
Self-check: contraction with the verifier's own MPO must reproduce the block2 energy."""
import sys, os, json, shutil, time
import numpy as np, h5py
from math import sqrt
from functools import lru_cache
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
sys.path.insert(0, "/tmp/qmbl-verifier-impurity-mps")

Lx, Ly = int(sys.argv[1]), int(sys.argv[2])
J = float(sys.argv[3]); nh = int(sys.argv[4]); fout = sys.argv[5]
ordering = sys.argv[6] if len(sys.argv) > 6 else 'snake'
stroot = sys.argv[7] if len(sys.argv) > 7 else '/tmp/b2tj/st'
N = Lx*Ly
name = f'{Lx}x{Ly}_J{J}_h{nh}' + ('' if ordering=='snake' else '_'+ordering)
src = f'{stroot}/{name}'; scr = f'/tmp/b2tj/ex_{name}'
shutil.rmtree(scr, ignore_errors=True)
st = json.load(open(f'{src}/state.json'))
E_site = st.get('expectation_per_site', st['log'][-1][1])  # prefer true expectation over DMRG eigenvalue
d = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SAnySU2, n_threads=1, stack_mem=int(2e9))
d.set_symmetry_groups('U1Fermi','SU2','SU2'); Q = d.bw.SX
d.initialize_system(n_sites=N, vacuum=Q(0,0,0), target=Q(N-nh,0,0), hamil_init=False)
for f in os.listdir(f'{src}/ck'): shutil.copy(f'{src}/ck/{f}', scr)
ket = d.load_mps('K', nroots=1)
ket = d.adjust_mps(ket, dot=1)[0]
d.align_mps_center(ket, ref=N-1)
py = MPSTools.from_block2(ket)

def two(q):
    return int(q.n), int(q.twos)
@lru_cache(None)
def cg(j1, m1, m2, J):
    # <j1 m1; 1/2 m2 | J m1+m2>, all arguments doubled
    M = m1 + m2
    if abs(M) > J: return 0.
    a = j1/2; m = M/2
    if J == j1+1: return sqrt((a+.5+(m if m2>0 else -m))/(2*a+1))
    return (-1 if m2>0 else 1)*sqrt((a+.5+(-m if m2>0 else m))/(2*a+1))

def _snake(x,y): return x*Ly + (y if x%2==0 else Ly-1-y)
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
ix = {'snake': _snake, 'hilbert': _hilbert, 'chilbert': _chilbert, 'ysnake': _ysnake}[ordering]
fwd = [ix(x,y) for x in range(Lx) for y in range(Ly)]   # fwd[natural lattice idx] = chain position
order = [0]*N
for lattice_i, chain_k in enumerate(fwd):
    order[chain_k] = lattice_i                          # order[chain position] = natural lattice idx (verifier convention)

# electron local basis in qmbl format: 0=empty 1=up 2=down 3=updown(unused in tJ)
# physical multiplets: (n=0,2j=0) -> index 0 ; (n=1,2j=1) -> indices 1(up,m=+1),2(down,m=-1)
t0 = time.time()
left = {(0,0):(0,1)}; chil = 1; tmp = fout+'.tmp'; dims=[]
with h5py.File(tmp,'w') as h:
    h.attrs.update(format='qmbl-mps', format_version=1, local_basis='electron', n_sites=N,
                   instance_id=(f'tJ/square_{N}_O_h{nh}_J{J:g}' if Lx==Ly else f'tJ/rectangular-{Lx}x{Ly}_{N}_O_h{nh}_J{J:g}'), energy=E_site*N,
                   producer='block2 SU(2) DMRG, CG-expanded')
    h['site_order'] = np.array(order, dtype=np.int64)
    g = h.create_group('tensors')
    for k,T in enumerate(py.tensors):
        blk = []
        for b in T.blocks:
            q = [two(x) for x in b.q_labels]; r = np.asarray(b.reduced)
            if k==0: r = r.reshape(1,*r.shape); q=[(0,0)]+q
            elif k==N-1: r = r.reshape(*r.shape,1); q=q+[(N-nh,0)]
            # q = [left(n,2j), phys(n,2j), right(n,2j)]
            blk.append((q[0], q[1], q[2], r))
        sizes = {}
        for a,ph,c,r in blk: assert sizes.setdefault(c, r.shape[-1]) == r.shape[-1]
        right = {}; o = 0
        for c in sorted(sizes): right[c] = (o, sizes[c]); o += sizes[c]*(c[1]+1)
        A = np.zeros((chil, 4, o))
        for a,ph,c,r in blk:
            la,na = left[a]; lc,nc = right[c]
            if ph == (0,0):
                # empty physical: j unchanged, coefficient 1, m_right = m_left
                for u,m1 in enumerate(range(-a[1],a[1]+1,2)):
                    v = 1.0 if c[1]==a[1] else 0.0
                    if v:
                        mi = (m1 + c[1])//2   # index of m within right multiplet
                        A[la+u*na:la+(u+1)*na, 0, lc+mi*nc:lc+(mi+1)*nc] = r[:,0,:]
            else:
                # doublet physical: m2 = +1 (up) / -1 (down), doubled
                for u,m1 in enumerate(range(-a[1],a[1]+1,2)):
                    for s,m2 in ((1,1),(2,-1)):
                        v = cg(a[1], m1, m2, c[1])
                        if v:
                            mi = (m1+m2+c[1])//2
                            A[la+u*na:la+(u+1)*na, s, lc+mi*nc:lc+(mi+1)*nc] = v*r[:,0,:]
        g.create_dataset(str(k), data=A, chunks=(min(256,A.shape[0]),4,min(256,A.shape[2])), compression='gzip', compression_opts=4, shuffle=True)
        dims.append(o); left,chil = right,o
os.replace(tmp, fout)
print('exported bond dims max', max(dims), 'size %.1f MB, %.0f s' % (os.path.getsize(fout)/1e6, time.time()-t0), flush=True)
