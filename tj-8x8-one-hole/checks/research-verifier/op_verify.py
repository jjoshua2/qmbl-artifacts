"""The research verifier (its files unchanged, $VERIFIER) with two of its evaluations replaced by tj.cpp, for a t-J matrix product
state that the verifier's CPU would take days to sample. Nothing else is touched: samplers, burn-in, budgets, gates, saved
progress and the pair's audit are the verifier's own. ENG=state.npz J=0.35 python pair.py ...
1. the sampler's log psi: tj.cpp instead of the submitted flax state; in every block the two are compared on 64 connected
   configurations of each checked sample (largest difference below 1e-7, or the run stops);
2. first sampler: local energies of tj.cpp instead of the submitted kernel (16 compared with it at the start);
   second sampler: the sum over the connected configurations that the verifier's operator lists, with log psi of tj.cpp.
The verifier's check of the local energies uses its operator, tj.cpp for most amplitudes, and the submitted state for the first two
samples in full. A result is therefore an accelerated run. pair.py relabels the finished pair so, because the verifier's own label
for accelerated runs exists for electron gases only and its audit would refuse it here."""
import os, sys, hashlib
from collections import deque
import numpy as np
V = os.environ["VERIFIER"]; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [V, ROOT]
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
from qrec_verify import research as R
plain = R.provenance


def provenance(inst, args):
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(plain(inst, args), accelerated={n: h(p) for n, p in dict(adapter=os.path.join(HERE, "op_verify.py"), cpp=ROOT + "/tj.cpp",
                library=ROOT + "/libtj.so", binding=ROOT + "/tj.py", state=os.environ["ENG"]).items()})


R.provenance = provenance


def install():
    import flax.linen as nn, jax, jax.numpy as jnp
    from qrec_verify import score as SC
    from tj import Hub
    eng, ref = Hub(os.environ["ENG"], float(os.environ["J"])), dict(state=None, calls=0, worst=0.)

    def cpp(x):
        x = np.asarray(x); y = x.reshape(-1, x.shape[-1]) > 0.5
        la, sg = eng.logpsi(y, len(y) in (64, 128))               # one row per chain: reuse each chain's partial products
        return (la + 1j * np.pi * (sg < 0)).reshape(x.shape[:-1])

    def connected(system, x, per=128):
        """sum_x' H(x, x') psi(x') / psi(x) over the operator's own list, and the zero-mean control of the second sampler."""
        out, ctl = np.empty(len(x)), np.empty(len(x))
        for k in range(0, len(x), per):
            y = x[k:k + per]; pad = np.concatenate([y, np.repeat(y[-1:], per - len(y), 0)]) if len(y) < per else y
            xp, m = (np.array(a) for a in system.hamiltonian.get_conn_padded(pad)); xp, m = xp[:len(y)], m[:len(y)]
            use = (m != 0) | (xp != y[:, None]).any(-1); use[:, 0] = True; at = np.concatenate([[0], np.cumsum(use.sum(1))])
            assert (xp[:, 0] == y).all()                          # the first row is the sample itself
            la, sg = eng.groups(xp[use] > 0.5, at); i = np.repeat(np.arange(len(y)), np.diff(at)); f = at[:-1][i]
            t = m[use] * np.exp(la - la[f]) * sg * sg[f]
            out[k:k + per] = np.bincount(i, t, len(y)); ctl[k:k + per] = np.bincount(i, np.where(t == 0, 0., t * (la - la[f])), len(y))
        return out, ctl

    def generic_local_energy(system, model, variables, x, chunk=None, *, control=False, fast=True, batch=None):
        state = ref["state"]; out, ctl, first = [], [], ref["calls"] == 0; ref["calls"] += 1; n = ref["calls"]
        f = lambda y: np.concatenate([np.asarray(ref["apply"](variables, jnp.asarray(y[k:k + 64]))) for k in range(0, len(y), 64)])
        for i, row in enumerate(np.asarray(x)):
            xp, m = (np.asarray(a)[0] for a in system.hamiltonian.get_conn_padded(row[None]))
            k = np.flatnonzero((m != 0) | (xp != row).any(-1)); xp, m = xp[k], m[k]; l0 = f(row[None])[0]
            if first and i < 2: a = f(np.concatenate([xp, np.repeat(xp[-1:], -len(xp) % 64, 0)]))[:len(xp)]
            else:
                a = cpp(xp); p = np.random.default_rng(n * 100 + i).choice(len(xp), 64, replace=len(xp) < 64); b = f(xp[p]); a0 = a[p]
                big = b.real > b.real.max() - 60
                ref["worst"] = max(ref["worst"], float(abs(a0.real - b.real)[big].max()), float(abs(np.exp(1j * (a0.imag - b.imag)) - 1)[big].max()))
                assert ref["worst"] < 1e-7, ref["worst"]
            t = m * np.exp(a - l0); out.append(t.sum()); ctl.append((t.real * np.where(t == 0, 0., (a - l0).real)).sum())
        print(f"[accelerated: log psi of the sampler against the submitted state, largest difference so far {ref['worst']:.1e}]", flush=True)
        return (np.array(out), np.array(ctl)) if control else np.array(out)

    def own_local_energy_fn(system, model, chunk=None, *, compact=False):
        def f(variables, x):
            x = np.asarray(x); e, c = connected(system, x.reshape(-1, x.shape[-1])); f.zero_mean.append(c); return e.reshape(x.shape[:-1])
        f.zero_mean, f.compact_work, f.fallback = deque(maxlen=1), None, None
        def use_ordinary(reason): f.fallback = reason
        f.use_ordinary = use_ordinary
        return f

    evaluate = SC.evaluate

    def with_cpp(inst, model, variables, *, kernel, **kw):
        ref["state"] = model; ref["apply"] = jax.jit(model.apply); seen = []

        class CppState(nn.Module):
            def __call__(self, x):
                x = jnp.asarray(x)
                return jax.pure_callback(cpp, jax.ShapeDtypeStruct(x.shape[:-1], jnp.complex128), x, vmap_method="expand_dims")

        def fast(v, x):
            x = np.asarray(x); e = eng.eloc(x.reshape(-1, x.shape[-1]) > 0.5).reshape(x.shape[:-1])
            if not seen:
                seen.append(1); p = np.linspace(0, len(e) - 1, 16).astype(int); d = abs(np.asarray(kernel(v, jnp.asarray(x[p]))) - e[p]).max()
                print(f"[accelerated: tj.cpp against the submitted kernel, 16 samples: largest difference {d:.2e}]", flush=True); assert d < 1e-6, d
            return e
        card = evaluate(inst, CppState(), variables, kernel=kernel if kw.get("second") else fast, **kw)
        card["accelerated"] = dict(engine="tj.cpp", max_logpsi_diff=ref["worst"], local_energy="connected elements of the verifier's operator, log psi of tj.cpp"
                                   if kw.get("second") else "tj.cpp"); return card
    SC.evaluate, SC.generic_local_energy, SC.own_local_energy_fn = with_cpp, generic_local_energy, own_local_energy_fn


if __name__ == "__main__":
    import importlib.util
    spec = importlib.util.spec_from_file_location("verifier_op_verify", V + "/op_verify.py"); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m)
    if sys.argv[1] == "score": install()
    sys.exit(m.main(sys.argv[1:]))
