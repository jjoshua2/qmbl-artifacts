"""SU(2) DMRG for a Hubbard cylinder, sites in the verifier's order x*ly+y with the short (periodic) side first. Saves after every
bond dimension and every 2 sweeps, resumes. usage: dmrg_hub.py L(long) W(short) NPERSPIN U OUTDIR D1,D2,..."""
import sys, os, time, numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
L, W, Nf, U, out, Ds = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], [int(x) for x in sys.argv[6].split(',')]
n = L*W; os.makedirs(out, exist_ok=True)
d = DMRGDriver(scratch=out+'/tmp', symm_type=SymmetryTypes.SU2, n_threads=int(os.environ.get('NT', '4')), stack_mem=5 << 30)
d.initialize_system(n_sites=n, n_elec=2*Nf, spin=0)
h = np.zeros((n, n)); g = np.zeros((n, n, n, n)) if n <= 40 else None
for x in range(L):
    for y in range(W):
        a = x*W+y
        for b in ([x*W+(y+1) % W] if W > 2 else [x*W+1] if y == 0 else []) + ([(x+1)*W+y] if x+1 < L else []): h[a, b] = h[b, a] = -1
b = d.expr_builder()
b.add_sum_term('(C+D)0', h*np.sqrt(2)); b.add_term('((C+(C+D)0)1+D)0', np.array([[i]*4 for i in range(n)]).ravel(), [U]*n)
mpo = d.get_mpo(b.finalize(adjust_order=True), iprint=0)
pin, soft = float(os.environ.get('PIN', '0')), mpo               # PIN: energy added to the bands kx = 0 and pi in the first rounds, W = 4
if pin:
    q = h.copy()
    for x in range(L):
        for y in range(4): q[x*4+y, x*4+y] += pin/2; q[x*4+y, x*4+(y+2) % 4] += pin/2
    b = d.expr_builder(); b.add_sum_term('(C+D)0', q*np.sqrt(2)); b.add_term('((C+(C+D)0)1+D)0', np.array([[i]*4 for i in range(n)]).ravel(), [U]*n)
    soft = d.get_mpo(b.finalize(adjust_order=True), iprint=0)
SW = int(os.environ.get('SW', '2'))                          # sweeps per round: 1 saves twice as often
done = out+'/done.txt'; prev = [int(v) for v in open(done).read().split()] if os.path.exists(done) else []
cur = out+'/cur.txt'; mid = open(cur).read().split() if os.path.exists(cur) else None       # state after the last finished round
if mid and int(mid[0]) not in prev: ket = d.copy_mps(d.load_mps(tag='R'+mid[2]), tag='KET')
elif prev: ket = d.copy_mps(d.load_mps(tag=f'K{prev[-1]}'), tag='KET')
else: ket = d.get_random_mps(tag='KET', bond_dim=Ds[0], nroots=1, occs=[2*Nf/n]*n, full_fci=False)
for D in [v for v in Ds if v not in prev]:
    first = not prev; t = time.time(); el = None
    k0 = int(mid[1])+1 if mid and int(mid[0]) == D else 0
    for k in range(k0, 12 if first else int(os.environ.get('ROUNDS', '6'))):          # rounds of 2 sweeps
        nz = ([1e-3, 1e-3] if k < 3 else [1e-4]*2 if k < 7 else [1e-5]*2 if k < 10 else [0]*2) if first else ([1e-5]*2 if k == 0 else [1e-6]*2 if k == 1 else [0]*2)
        e = d.dmrg(soft if first and k < 5 else mpo, ket, n_sweeps=SW, bond_dims=[D]*SW, noises=nz[:SW], thrds=[1e-7 if nz[0] else 1e-8]*SW, iprint=0, tol=0)
        dw = d.get_dmrg_results()[1][-1]
        print(f'D={D} round {k} E={e:.6f} E/N={e/n:.7f} dw={dw:.2e} {time.time()-t:.0f}s', flush=True)
        ab = 'ab'[k % 2]; d.copy_mps(ket, tag='R'+ab); open(cur+'.new', 'w').write(f'{D} {k} {ab}'); os.replace(cur+'.new', cur)
        if nz[0] == 0 and el is not None and el-e < 2e-6*n: break
        el = e
    d.copy_mps(ket, tag=f'K{D}'); prev.append(D); open(done, 'a').write(f'{D}\n'); print(f'RESULT D={D} E/N={e/n:.7f}', flush=True)
