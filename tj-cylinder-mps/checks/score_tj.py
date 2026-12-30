"""op_verify.py for NetKet 3.22.4 with changes that leave every formula alone:
1. the warm-up fix of NetKet 3.23.0 in MCState.sample (netket/netket#2292; proposed to the verifier as its pull request 4);
   NO_WARMUP_FIX=1 leaves it out;
2. speed: with ENG=state.npz the sampler's log psi and the local energies come from tj.cpp, the same state and the same sum
   written for a CPU. In the first block 16 local energies are compared with the submitted kernel, and in every block 64
   values of log psi for each checked sample are compared with the submitted state;
3. speed: the verifier's cross-check (generic_local_energy: every connected configuration of 32 samples in the first block, 4 in
   later ones) takes one sample at a time, skips zero matrix elements and takes its amplitudes from tj.cpp (the first 2
   samples from the submitted state).
With --second the verifier's second sampler runs, and its local energies are the sum over the connected configurations that the
verifier's operator lists, with log psi from tj.cpp.
usage: python score_tj.py <verifier checkout> score --instance-file ... (the arguments of op_verify.py)"""
import inspect, os, sys, textwrap
import numpy as np
import netket.vqs.mc.mc_state.state as S
src = textwrap.dedent(inspect.getsource(S.MCState.sample))
old = "if self.n_discard_per_chain > 0:"
assert old in src
exec(compile(src.replace(old, "if n_discard_per_chain > 0:"), "MCState.sample (patched)", "exec"), S.__dict__)
patched = S.__dict__.pop("sample")
if os.environ.get("NO_WARMUP_FIX"): print("[NetKet as it is: no warm-up]", flush=True)
else: S.MCState.sample = patched; print("[warm-up fix applied to MCState.sample]", flush=True)
v = sys.argv.pop(1)
sys.path.insert(0, v)
import flax.linen as nn, jax, jax.numpy as jnp
from qrec_verify import score as SC
from tj import Hub
eng, submitted, blocks, worst = Hub(os.environ["ENG"], float(os.environ["J"])), None, 0, 0.0


def cpp(x):
    x = np.asarray(x); y = x.reshape(-1, x.shape[-1]) > 0.5
    la, sg = eng.logpsi(y, len(y) in (64, 128))                   # one row per chain: reuse each chain's partial products
    return (la + 1j * np.pi * (sg < 0)).reshape(x.shape[:-1])


def generic_local_energy(system, model, variables, x, chunk=64):
    global blocks, worst
    out, first = [], blocks == 0; blocks += 1
    f = lambda y: np.concatenate([np.asarray(submitted.apply(variables, jnp.asarray(y[k:k + chunk]))) for k in range(0, len(y), chunk)])
    for i, row in enumerate(np.asarray(x)):
        xp, m = system.hamiltonian.get_conn_padded(row[None]); xp, m = np.asarray(xp)[0], np.asarray(m)[0]
        k = np.flatnonzero(m); xp, m = xp[k], m[k]; l0 = f(row[None])[0]
        if first and i < 2: out.append((m * np.exp(f(xp) - l0)).sum()); continue
        a = cpp(xp); p = np.random.default_rng(blocks * 100 + i).choice(len(xp), min(64, len(xp)), replace=False); b = f(xp[p]); a0 = a[p]
        big = b.real > b.real.max() - 60; worst = max(worst, float(abs(a0.real - b.real)[big].max()), float(abs(np.exp(1j * (a0.imag - b.imag)) - 1)[big].max()))
        assert worst < 1e-7, worst
        out.append((m * np.exp(a - l0)).sum())
    if blocks % 16 == 0: print(f"[log psi of the sampler against the submitted state: largest difference {worst:.1e}]", flush=True)
    return np.array(out)


SC.generic_local_energy = generic_local_energy


def connected(system, x, per=128):
    """The verifier's own estimator: the sum over every connected configuration that its operator lists, with log psi from tj.cpp."""
    x = np.asarray(x); shape, x = x.shape[:-1], x.reshape(-1, x.shape[-1]); out = np.empty(len(x))
    for k in range(0, len(x), per):
        y = x[k:k + per]; pad = np.concatenate([y, np.repeat(y[-1:], per - len(y), 0)]) if len(y) < per else y
        xp, m = (np.array(a) for a in system.hamiltonian.get_conn_padded(pad)); xp, m = xp[:len(y)], m[:len(y)]
        use = m != 0; use[:, 0] = True; at = np.concatenate([[0], np.cumsum(use.sum(1))])
        assert (xp[:, 0] == y).all()                                   # the first row is the sample itself
        la, sg = eng.groups(xp[use] > 0.5, at); i = np.repeat(np.arange(len(y)), np.diff(at))
        out[k:k + per] = np.bincount(i, m[use] * np.exp(la - la[at[:-1]][i]) * sg * sg[at[:-1]][i], len(y))
    return out.reshape(shape)

evaluate = SC.evaluate


def with_fast(inst, model, variables, *, kernel, **kw):
    global submitted
    seen = []

    def fast(v, x):
        e = eng.eloc(np.asarray(x).reshape(-1, x.shape[-1]) > 0.5).reshape(x.shape[:-1])
        if not seen:
            seen.append(1); p = np.linspace(0, len(e) - 1, 16).astype(int); k = np.asarray(kernel(v, x[p]))
            print(f"[tj.cpp against the submitted kernel, 16 samples: largest difference {abs(k - e[p]).max():.2e}]", flush=True)
        return e
    if kw.get("second"): SC.own_local_energy_fn = lambda system, *a, **k: (lambda v, x: connected(system, x))

    class CppState(nn.Module):
        def __call__(self, x):
            x = jnp.asarray(x)
            return jax.pure_callback(cpp, jax.ShapeDtypeStruct(x.shape[:-1], jnp.complex128), x, vmap_method="expand_dims")
    submitted = model
    return evaluate(inst, CppState(), variables, kernel=kernel if kw.get("second") else fast, **kw)


SC.evaluate = with_fast
if __name__ != "__main__": raise SystemExit
import op_verify
sys.exit(op_verify.main(sys.argv[1:]))
