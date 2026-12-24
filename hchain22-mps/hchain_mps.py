"""log psi and local energy of a matrix product state of an open hydrogen chain (flax, for the QMBL verifier).

State:  --state hchain_mps.py:build_model --params chain_22_O_R1_sto6g.msgpack --kernel hchain_mps.py:build_kernel

Input x: occupations of the n Loewdin orbitals, spin down first, then spin up (NetKet's SpinOrbitalFermions).
psi(x) = sign(x) A_0[s_0] ... A_{n-1}[s_{n-1}], sites in chain order, s = up + 2 * down, |3> = c+_up c+_dn |0>.
sign(x) reorders the creation operators from (up_0 dn_0 up_1 dn_1 ...) to (dn_0 dn_1 ... up_0 up_1 ...).
Electron number and S^z are conserved: every site needs one block, picked by the electrons to its left.

Local energy: <x|H|psi> / psi(x), with H as a matrix product operator, contracted from left to right. It is the
complete sum over connected configurations, not an estimate. Virtual states of the operator are grouped by class, the
electrons and S^z that the operators to the left still have to give back.

Parameters (make_params.py writes them; i = site)
  A{i}  (4, sectors + 1, left, right)  blocks of the state, zero padded; the last sector is zero
  Q     (n, n + 1, 2 n + 1)            sector of (electrons to the left, N_up - N_dn to the left + n) at each site
  W     flat                           operator blocks, row major, in the order of layout.json, which lists for each
                                       block: site, bra state, class (a, b), ket state, rows, columns
  E0                                   constant of the Hamiltonian
"""
import json
import pathlib

import flax.linen as nn
import jax
import jax.numpy as jnp

DN, DZ = (0, 1, 1, 2), (0, 1, -1, 0)                      # electrons and N_up - N_dn of the four local states


def sectors(x, n):
    """Local states s (B, n) and, left of each site, electron number and N_up - N_dn (B, n)."""
    dn, up = x[:, :n].astype(jnp.int32), x[:, n:].astype(jnp.int32)
    cu, cd = jnp.cumsum(up, 1) - up, jnp.cumsum(dn, 1) - dn
    return up + 2 * dn, cu + cd, cu - cd


def ordering_sign(x, n):
    dn, up = x[:, :n].astype(jnp.int32), x[:, n:].astype(jnp.int32)
    return 1.0 - 2.0 * (jnp.sum(dn * jnp.cumsum(up, 1), 1) % 2)


def amplitude(p, x, n):
    """psi without sign(x), shape (B,)."""
    s, nl, zl = sectors(x, n)
    v = jnp.ones((x.shape[0], 1))
    for i in range(n):
        a = p[f"A{i}"][s[:, i], p["Q"][i, nl[:, i], zl[:, i] + n]]
        v = jnp.einsum("bl,blr->br", v, a)
    return v[:, 0]


class HchainMPS(nn.Module):
    n: int

    @nn.compact
    def __call__(self, x):
        names = ["Q"] + [f"A{i}" for i in range(self.n)]
        p = {k: self.get_variable("params", k) for k in names}
        y = x.reshape(-1, x.shape[-1])
        psi = amplitude(p, y, self.n) * ordering_sign(y, self.n)
        return (jnp.log(jnp.abs(psi) + 1e-300) + 1j * jnp.pi * (psi < 0)).reshape(x.shape[:-1])


def build_model(instance):
    return HchainMPS(n=int(instance["n_sites"]))


def build_kernel(model, instance):
    n = int(instance["n_sites"])
    layout = json.loads(pathlib.Path(__file__).with_name("layout.json").read_text())[instance["instance_id"]]

    def h_psi(p, blocks, x):
        """<x|H - E0|psi> without sign(x), one configuration."""
        s, nl, zl = (q[0] for q in sectors(x[None], n))
        L = {(0, 0): jnp.ones((1, 1))}                     # class -> (operator states, bond states)
        for i in range(n):
            A, Q = p[f"A{i}"], p["Q"][i]
            out = {}                                       # class on the right -> number of operator states
            for (b, c, t), (m, k) in blocks[i].items():
                out[k] = m.shape[1]
            keys = sorted(out)

            def site(b, L, i=i, A=A, Q=Q, out=out, keys=keys):
                R = {k: jnp.zeros((out[k], A.shape[3])) for k in keys}
                for (b2, c, t), (m, k) in blocks[i].items():
                    if b2 != b:
                        continue
                    nk = jnp.clip(nl[i] + c[0], 0, n)
                    zk = jnp.clip(zl[i] + c[1] + n, 0, 2 * n)
                    ok = (nl[i] + c[0] >= 0) & (nl[i] + c[0] <= n) & (zl[i] + c[1] + n >= 0) & (zl[i] + c[1] <= n)
                    q = jnp.where(ok, Q[nk, zk], A.shape[1] - 1)
                    sg = 1.0 - 2.0 * (nk % 2) if (DN[b] - DN[t]) % 2 else 1.0      # an odd operator passes nk electrons
                    R[k] = R[k] + sg * (m.T @ (L[c] @ A[t, q]))
                return tuple(R[k] for k in keys)
            L = dict(zip(keys, jax.lax.switch(s[i], [lambda L, b=b: site(b, L) for b in range(4)], L)))
        return L[(0, 0)][0, 0]

    def e_loc(variables, x):
        p = variables["params"]
        blocks, o = [{} for _ in range(n)], 0
        for i, b, c0, c1, t, r, c in layout:
            blocks[i][b, (c0, c1), t] = (p["W"][o:o + r * c].reshape(r, c), (c0 + DN[t] - DN[b], c1 + DZ[t] - DZ[b]))
            o += r * c
        x = jnp.asarray(x)
        y = x.reshape(-1, x.shape[-1]).astype(jnp.int8)
        h = jax.lax.map(lambda c: h_psi(p, blocks, c), y)
        return (p["E0"] + h / amplitude(p, y, n)).reshape(x.shape[:-1])

    return e_loc
