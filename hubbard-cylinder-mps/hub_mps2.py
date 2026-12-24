"""Hubbard cylinder as a spin-symmetric matrix product state: log psi (flax) and its exact local energy.

build_model(instance): log psi(x) for NetKet's configurations x (n spin-down occupations, then n spin-up, by lattice site).
make_kernel(model, instance): <x|H|psi>/<x|psi>, summed over every hop, for the verifier's --kernel.

The chain runs around the short periodic side and then along the open one: position p = y W + x is lattice site x L + y.
The state keeps whole spin multiplets. Left of position p it holds N electrons with total spin j and M = N_up - N_dn, and
  psi(x) = sum over the paths of j of the products of blocks R[p, N, 2j, kind, 2j'] and <j m, 1/2 s | j' m'>
with kind 0 (empty site), 1 (one electron), 2 (two electrons). Total spin 0.

Parameters (pack_hub.py writes them)
  R    flat, float32                      the blocks, row by row
  at   [p, N, 2j, k, 3]                   start, rows, columns; k = 0 empty, 1 one electron and 2j' = 2j - 1, 2 the same
                                          with 2j + 1, 3 two electrons; rows = 0: no such block
  D0 D1 ...  length = largest side of a block with 2j = 0, 1, ..."""
import re

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

KBATCH = 32                                                       # samples whose local energies are contracted at once
DN, DM = np.array([0, 1, 1, 2], np.int32), np.array([0, 1, -1, 0], np.int32)          # site states: 0 empty, 1 up, 2 down, 3 both


def size(instance):
    W, L = (int(v) for v in re.fullmatch(r"rectangular-(\d+)x(\d+)", instance["lattice"]).groups())
    assert instance["boundary"] == "PO"
    return L, W


def chain(x, L, W):
    """Site states along the chain, and the sign that takes the chain's order of creation operators (up_0 dn_0 up_1 ...)
    to NetKet's (all spin down, then all spin up, by lattice site)."""
    n = L * W
    site = np.array([(p % W) * L + p // W for p in range(n)])
    x = (x > 0.5).astype(jnp.int32)
    dn, up = x[..., :n][..., site], x[..., n:][..., site]
    late = jnp.asarray((site[:, None] > site[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :]), jnp.int32)
    swaps = (jnp.einsum("...a,ab,...b->...", up, late, up) + jnp.einsum("...a,ab,...b->...", dn, late, dn)
             + jnp.sum(dn * jnp.cumsum(up, -1), -1))
    return up + 2 * dn, 1.0 - 2.0 * (swaps % 2)


def charges(s):
    pad = lambda a: jnp.concatenate([jnp.zeros_like(a[:1]), jnp.cumsum(a, 0)])
    return pad(jnp.asarray(DN)[s]), pad(jnp.asarray(DM)[s])


def blocks(P, D, p, N, M, s):
    """The site's matrices for left charges N, M and site state s, with their Clebsch-Gordan factors. The spins allowed for N
    electrons are 2j = 2 h + N % 2. D[2j] is the largest side of a block with spin j, so each h has arrays of its own size.
    Returns (A, E, odd): A[h] takes h to h. One electron can also change h: E[h] is the block between 2j = 2h + 1 and 2h + 2,
    rows for the first; it takes h to h + 1 if N is odd, and its transpose takes h + 1 to h if N is even."""
    R, at = P["R"], P["at"]
    H = at.shape[2] // 2
    odd, one, sg = N % 2 == 1, (s == 1) | (s == 2), jnp.where(s == 1, 1, -1)

    def take(j, k, f, rows, cols, turn=False):                    # turn: hand back the transposed block
        good = (N >= 0) & (N < at.shape[1]) & (j >= jnp.abs(M))
        o, r, c = (at[p, jnp.clip(N, 0, at.shape[1] - 1), j, k, q] for q in range(3))
        a, b = jnp.arange(rows)[:, None], jnp.arange(cols)[None, :]
        i, l = jnp.where(turn, b, a), jnp.where(turn, a, b)
        inside = good & (i < r) & (l < c)
        return jnp.where(inside, R[jnp.where(inside, o + i * c + l, 0)], 0.0).astype(jnp.float64) * f
    m2 = jnp.abs(M + sg)
    up = lambda j: jnp.where(m2 <= j + 1, jnp.sqrt(jnp.maximum(j + sg * M + 2.0, 0.0) / (2 * j + 2.0)), 0.0)
    down = lambda j: jnp.where((m2 <= j - 1) & (j > 0), -sg * jnp.sqrt(jnp.maximum(j - sg * M, 0.0) / (2 * j + 2.0)), 0.0)
    A, E = [], []
    for h in range(H):
        j, d = 2 * h + odd.astype(jnp.int32), side(D, h)
        A.append(take(j, jnp.where(one, jnp.where(odd, 1, 2), s), jnp.where(one, jnp.where(odd, down(j), up(j)), 1.0), d, d))
        if h + 1 < H:
            j = jnp.where(odd, 2 * h + 1, 2 * h + 2)
            E.append(take(j, jnp.where(odd, 2, 1), jnp.where(one, jnp.where(odd, up(j), down(j)), 0.0), D[2 * h + 1], D[2 * h + 2], ~odd))
    return A, E, odd


def side(D, h):
    return max(D[2 * h], D[2 * h + 1])


def move(A, E, forward, v, D):
    """v[h] A[h] summed with the terms that change h: up through E where forward, else down through its transpose."""
    out = [u @ a for u, a in zip(v, A)]
    for h, e in enumerate(E):
        lo, hi = D[2 * h + 1], D[2 * h + 2]
        out[h + 1] = out[h + 1].at[:hi].add(jnp.where(forward, v[h][:lo] @ e, 0.0))
        out[h] = out[h].at[:lo].add(jnp.where(forward, 0.0, e @ v[h + 1][:hi]))
    return out


def left(m, v, D):
    A, E, odd = m
    return move(A, E, odd, v, D)


def right(m, w, D):
    A, E, odd = m
    return move([a.T for a in A], E, ~odd, w, D)


def sides(P):
    return [P[f"D{j}"].shape[0] for j in range(P["at"].shape[2])]


def start(D):
    return [jnp.zeros(side(D, h)).at[0].set(float(h == 0)) for h in range(len(D) // 2)]


class CylinderMPS(nn.Module):
    L: int
    W: int

    @nn.compact
    def __call__(self, x):
        P = {k: jnp.asarray(v) for k, v in self.variables["params"].items()}
        D, x = sides(P), jnp.asarray(x)

        def psi(y):
            s, sign = chain(y, self.L, self.W)
            N, M = charges(s)
            v, _ = jax.lax.scan(lambda v, p: (left(blocks(P, D, p, N[p], M[p], s[p]), v, D), None),
                                start(D), jnp.arange(s.shape[0]))
            return sign * v[0][0]
        a = jax.vmap(psi)(x.reshape(-1, x.shape[-1]))
        return (jnp.log(jnp.abs(a) + 1e-300) + 1j * jnp.pi * (a < 0)).reshape(x.shape[:-1])


def build_model(instance):
    return CylinderMPS(*size(instance))


def make_kernel(model, instance):
    L, W = size(instance)
    U, n = float(instance["params"]["U"]), L * W

    def local_energy(P, x):
        D = sides(P)
        s, _ = chain(x, L, W)
        N, M = charges(s)
        e = start(D)
        site = jnp.arange(n)
        here = lambda p: blocks(P, D, p, N[p], M[p], s[p])
        _, r = jax.lax.scan(lambda w, p: ((v := right(here(p), w, D)), w), e, site, reverse=True)      # r[p]: right of p
        # one electron of spin q has hopped at position a = p - 1 - t; vectors O[h][t, q] left of p, for t < W
        occ = jnp.stack([s % 2, s // 2], 1)                       # [p, spin]: up, down
        add = 1 - 2 * occ                                         # change at a: -1 removes, +1 adds
        dm = jnp.array([1, -1])
        ages = np.arange(W)
        wraps = lambda t, p: jnp.where(t == 0, (p % W > 0), jnp.where(t == W - 2, (p % W == W - 1) & (W > 2), t == W - 1))

        pick = lambda O, t, q: [u[t, q] for u in O]

        def step(c, p):
            l, O, live, between, E = c                            # live[t, q]: this hop has started; between: electrons since
            flip = lambda q: jnp.where(occ[p, q] == 1, s[p] - 2 ** q, s[p] + 2 ** q)
            a = p - 1 - jnp.arange(W)
            ad = jnp.where(a[:, None] >= 0, add[jnp.maximum(a, 0)], 0)                              # [t, q]

            def one(t, q):
                NN, MM = N[p] + ad[t, q], M[p] + ad[t, q] * dm[q]
                close = live[t, q] & wraps(t, p) & (occ[p, q] == (ad[t, q] == 1))                   # the electron lands
                m = blocks(P, D, p, NN, MM, flip(q))
                sg = 1.0 - 2.0 * ((between[t, q] + q * (s[p] % 2)) % 2)
                val = jnp.where(close, -sg * sum(jnp.vdot(u, w[p]) for u, w in zip(left(m, pick(O, t, q), D), r)), 0.0)
                return val, left(blocks(P, D, p, NN, MM, s[p]), pick(O, t, q), D)
            vals, moved = jax.vmap(lambda t: jax.vmap(lambda q: one(t, q))(jnp.arange(2)))(jnp.arange(W))
            new = jax.vmap(lambda q: left(blocks(P, D, p, N[p], M[p], flip(q)), l, D))(jnp.arange(2))
            passed = jnp.array([s[p] // 2, 0])                     # after up at p comes down at p
            O = [jnp.concatenate([u[None], v[:-1]]) for u, v in zip(new, moved)]
            between = jnp.concatenate([passed[None], (between + jnp.asarray(DN)[s[p]])[:-1]])
            live = jnp.concatenate([jnp.ones((1, 2), bool), live[:-1]])
            return (left(here(p), l, D), O, live, between, E + jnp.sum(vals)), None
        c = (e, [jnp.zeros((W, 2) + u.shape) for u in e], jnp.zeros((W, 2), bool), jnp.zeros((W, 2), jnp.int32), 0.0)
        (l, _, _, _, E), _ = jax.lax.scan(step, c, site)
        psi = l[0][0]
        return U * jnp.sum(s == 3) + jnp.where(psi == 0, 0.0, E / jnp.where(psi == 0, 1.0, psi))

    def e_loc(variables, x):
        P = {k: jnp.asarray(v) for k, v in variables["params"].items()}
        x = jnp.asarray(x)
        return jax.lax.map(lambda y: local_energy(P, y), x.reshape(-1, x.shape[-1]), batch_size=KBATCH).reshape(x.shape[:-1])
    return e_loc
