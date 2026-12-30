"""Continue a cyl.py solve with sweeps cut into pieces of a few sites: the state is saved after every piece that ends 5 minutes or
more after the last save, so a killed run loses at most about 10 minutes. usage: solve_seg.py INSTANCE OUTDIR FROM_DIR D:sweeps[n],... [sites per piece]
FROM_DIR holds ck/, state.json and order.npy of the parent. DUR gets a copy of every save (written beside the old one, then swapped)."""
import sys, os, json, time, shutil, numpy as np
iid, out, parent, plan = sys.argv[1:5]; piece = int(sys.argv[5]) if len(sys.argv) > 5 else 6; dur = os.environ['DUR']
os.makedirs(out, exist_ok=True); shutil.copy(f'{parent}/order.npy', out)
sys.argv = ['cyl.py', 'run', iid, out, 'given']
exec(open('/home/claude/work/tj1/cyl.py').read().split("mpo = operator({})")[0]); mpo = operator({})
src = next(p for p in (out, dur, parent) if os.path.exists(f'{p}/seg.json') or p == parent)
for f in os.listdir(f'{src}/ck'): shutil.copy(f'{src}/ck/{f}', scr)
st = json.load(open(f'{src}/seg.json')) if src != parent else dict(parent=json.load(open(f'{parent}/state.json'))['log'][-1], log=[], part=None)
if st['part']: d.fix_restarting_mps = lambda m: None        # the save is consistent at its own center; pyblock2's repair would move it and break the restart
ket = d.load_mps('K', nroots=1); print('start from', src, 'center', ket.center, 'finished sweeps', len(st['log']), 'open sweep', st['part'], flush=True)
if os.environ.get('DOT') == '1' and ket.dot == 2: ket = d.adjust_mps(ket, dot=1)[0]        # one-site sweeps at a fixed size: no truncation at the end
dot = ket.dot; print('dot', dot, 'center', ket.center, flush=True)
steps = [(int(a.split(':')[0]), 'n' in a) for a in plan.split(',') for _ in range(int(a.split(':')[1].strip('n')))]; last = time.time()


def put(to, frm):
    t = f'{to}/ck.new'; shutil.rmtree(t, ignore_errors=True); os.makedirs(t)
    for f in os.listdir(frm):
        if '.MPS.' in f or 'K-mps_info' in f: shutil.copy(f'{frm}/{f}', t)
    shutil.rmtree(f'{to}/ck.old', ignore_errors=True)
    if os.path.exists(f'{to}/ck'): os.rename(f'{to}/ck', f'{to}/ck.old')
    os.rename(t, f'{to}/ck'); json.dump(st, open(f'{to}/seg.n', 'w')); os.replace(f'{to}/seg.n', f'{to}/seg.json'); shutil.copy(f'{out}/order.npy', to) if to != out else None


def save():
    global last
    t = time.time(); ket.save_data(); ket.info.save_data(f'{scr}/K-mps_info.bin'); put(out, scr); t1 = time.time(); os.makedirs(dur, exist_ok=True); put(dur, f'{out}/ck'); last = time.time()
    print(f'   saved at center {ket.center}: {t1-t:.0f}s here, {last-t1:.0f}s project files', flush=True)


for k, (D, noisy) in enumerate(steps):
    if k < len(st['log']): continue
    p = st['part'] or dict(forward=ket.center == 0, e=[], dw=[], t=0.); fw = p['forward']; t = time.time()
    d.dmrg(mpo, ket, n_sweeps=-1, bond_dims=[D], noises=[1e-4 if noisy else 0], thrds=[1e-6 if noisy else 1e-7], tol=0, iprint=0); G = d._dmrg; G.me.init_environments(False)
    print(f'sweep {k+1} D={D} environments {time.time()-t:.0f}s', flush=True)
    while True:
        c = ket.center
        if fw: G.sweep_end_site = N if c+piece+dot > N-2 else c+piece+dot-1
        else: G.sweep_start_site = 0 if c-piece < 2 else c-piece+1
        G.solve(1, fw, 0); p['e'].append(min(float(np.ravel(e)[0]) for e in G.sweep_energies)); p['dw'].append(float(max(G.sweep_discarded_weights)))
        done = ket.center == (N-dot if fw else 0); print(f'   {c}->{ket.center} E={p["e"][-1]*unit:.6f} {time.time()-t:.0f}s', flush=True)
        if done: break
        if time.time()-last > 300: st['part'] = dict(p, t=p['t']+time.time()-t); save()
    E = min(p['e'])*unit; st['log'].append([D, noisy, E, E/N/unit, max(p['dw']), round(p['t']+time.time()-t)]); st['part'] = None; save()
    print(iid, k+1, D, 'n' if noisy else ' ', f'E={E:.6f} E/N={E/N/unit:.9f} dw={max(p["dw"]):.2e} {st["log"][-1][-1]}s', flush=True)
