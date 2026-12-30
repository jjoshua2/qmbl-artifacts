"""t-J cylinder or open rectangle as a spin-symmetric matrix product state: log psi (flax) and its exact local energy.

build_model(instance): log psi(x) for NetKet's configurations x (n spin-down occupations, then n spin-up, by lattice site).
make_kernel(model, instance): <x|H|psi>/<x|psi>, summed over every bond, for the verifier's --kernel.

The chain runs along the short side and then along the open one: position p = y W + k is lattice site ring(W, wrap)[k] L + y.
If the short side is periodic (wrap), it is folded: 0, 1, W-1, 2, W-2, ... No site holds two electrons. The state keeps whole spin multiplets. Left of
position p it holds N electrons with total spin j and M = N_up - N_dn, and
  psi(x) = sum over the paths of j of the products of blocks R[p, N, 2j, kind, 2j'] and <j m, 1/2 s | j' m'>
with kind 0 (empty site) or 1 (one electron). Total spin 0.
Where the state has no weight at all, log psi is -700 minus a slope (squares of M and of N - mean, summed over the
bonds), so that a chain started there finds its way to the state. That is about 300 orders of magnitude below the state.
Each hop and each spin exchange swaps the states of two neighbouring sites, so every bond gives one connected configuration.

Parameters (pack_tj.py writes them)
  R    flat, float32                      the blocks, row by row
  at   [p, N, 2j, k, 3]                   start, rows, columns; k = 0 empty, 1 one electron and 2j' = 2j - 1, 2 the same
                                          with 2j + 1; rows = 0: no such block
  mean [n + 1]                            electrons left of each bond, averaged over the kept multiplets
  D    {"y_j": length = largest side of a block with 2j = j in ring y of the chain}; the arrays of each ring have its sizes"""
import re
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

KBATCH = 32                                                       # samples whose local energies are contracted at once
DN, DM = np.array([0, 1, 1], np.int32), np.array([0, 1, -1], np.int32)                # site states: 0 empty, 1 up, 2 down


def size(instance):
    """(L, W, wrap): long side, short side, is the short side periodic."""
    m = re.fullmatch(r"rectangular-(\d+)x(\d+)", instance["lattice"])
    W, L = (int(v) for v in m.groups()) if m else [round(instance["n_sites"] ** 0.5)] * 2
    assert instance["boundary"] in ("PO", "O") and W <= L and (m or instance["lattice"] == "square")
    return L, W, instance["boundary"] == "PO"


def ring(W, wrap):
    if not wrap:
        return list(range(W))
    return [0] + [v for k in range(1, W // 2 + 1) for v in ((k, W - k) if 2 * k != W else (k,))]


def bonds(W, wrap):
    """[t, k]: is chain position p with p % W = k a neighbour of p - 1 - t (t < W)?"""
    f, near = ring(W, wrap), (1, W - 1) if wrap else (1,)
    return np.array([[t == W - 1 or (k > t and abs(f[k] - f[k - 1 - t]) in near) for k in range(W)] for t in range(W)])


def chain(x, L, W, wrap):
    """Site states along the chain, and the sign that takes the chain's order of creation operators (up_0 dn_0 up_1 ...)
    to NetKet's (all spin down, then all spin up, by lattice site)."""
    n = L * W
    site = np.array([ring(W, wrap)[p % W] * L + p // W for p in range(n)])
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
    """sides(P)[y][2j]: the sizes in ring y."""
    rings, J = 1 + max(int(k.split("_")[0]) for k in P["D"]), P["at"].shape[2]
    return [[P["D"][f"{y}_{j}"].shape[0] for j in range(J)] for y in range(rings)]


def fit(v, D):
    """The vectors v cut or filled with zeros to the sizes of the next ring (what is cut is zero)."""
    out = []
    for h, u in enumerate(v):
        d = side(D, h)
        out.append(u[..., :d] if u.shape[-1] >= d else jnp.concatenate([u, jnp.zeros(u.shape[:-1] + (d - u.shape[-1],))], -1))
    return out


def start(D):
    return [jnp.zeros(side(D, h)).at[0].set(float(h == 0)) for h in range(len(D) // 2)]


def params(variables):
    return jax.tree_util.tree_map(jnp.asarray, dict(variables["params"]))


class CylinderTJ(nn.Module):
    L: int
    W: int
    wrap: bool

    @nn.compact
    def __call__(self, x):
        P, x, W = params(self.variables), jnp.asarray(x), self.W
        sizes = sides(P)

        def psi(y):
            s, sign = chain(y, self.L, self.W, self.wrap)
            N, M = charges(s)
            q = N - P["mean"]
            slope = -700.0 - 0.5 * jnp.sum(M * M + q * q)
            v = start(sizes[0])
            for y, D in enumerate(sizes):
                v, _ = jax.lax.scan(lambda v, p: (left(blocks(P, D, p, N[p], M[p], s[p]), v, D), None), fit(v, D), jnp.arange(y * W, y * W + W))
            return sign * v[0][0], slope
        a, slope = jax.vmap(psi)(x.reshape(-1, x.shape[-1]))
        none = jnp.abs(a) <= 1e-290
        log_abs = jnp.where(none, slope, jnp.log(jnp.where(none, 1.0, jnp.abs(a))))
        return (log_abs + 1j * jnp.pi * ((a < 0) & ~none)).reshape(x.shape[:-1])


def build_model(instance):
    return CylinderTJ(*size(instance))


def make_kernel(model, instance):
    L, W, wrap = size(instance)
    J, n = float(instance["params"]["J"]), L * W
    near = jnp.asarray(bonds(W, wrap))

    def local_energy(P, x):
        sizes = sides(P)
        s, _ = chain(x, L, W, wrap)
        N, M = charges(s)
        site, dn, dm = jnp.arange(n), jnp.asarray(DN), jnp.asarray(DM)
        here = lambda p, D: blocks(P, D, p, N[p], M[p], s[p])
        rights, w = [None] * L, start(sizes[-1])                  # rights[y][h][k]: right of position y W + k
        for y in reversed(range(L)):
            D = sizes[y]
            w, rights[y] = jax.lax.scan(lambda w, p: (right(here(p, D), w, D), w), fit(w, D), site[y * W:y * W + W], reverse=True)
        new = lambda a, q: (s[a] + 1 + q) % 3                     # the two other states of site a
        pick = lambda O, t, q: [u[t, q] for u in O]

        def step(D, c, pr):                                         # O[h][t, q]: left of p, with site a = p - 1 - t in state new(a, q)
            (l, O, E), (p, r) = c, pr

            def one(t, q):
                a = jnp.maximum(p - 1 - t, 0)
                b = new(a, q)
                NN, MM = N[p] + dn[b] - dn[s[a]], M[p] + dm[b] - dm[s[a]]
                close = (p - 1 - t >= 0) & near[t, p % W] & (s[p] == b)                              # p takes the old state of a
                h = jnp.where((b > 0) & (s[a] > 0), J / 2, 2.0 * ((N[p] - N[a + 1]) % 2) - 1.0)      # exchange, or hop: -(-1)^(electrons between)
                v = pick(O, t, q)
                val = jnp.where(close, h * sum(jnp.vdot(u, w) for u, w in zip(left(blocks(P, D, p, NN, MM, s[a]), v, D), r)), 0.0)
                return val, left(blocks(P, D, p, NN, MM, s[p]), v, D)
            vals, moved = jax.vmap(lambda t: jax.vmap(lambda q: one(t, q))(jnp.arange(2)))(jnp.arange(W))
            born = jax.vmap(lambda q: left(blocks(P, D, p, N[p], M[p], new(p, q)), l, D))(jnp.arange(2))
            O = [jnp.concatenate([u[None], v[:-1]]) for u, v in zip(born, moved)]
            return (left(here(p, D), l, D), O, E + jnp.sum(vals)), None
        l, E = start(sizes[0]), 0.0
        O = [jnp.zeros((W, 2) + u.shape) for u in l]
        for y, D in enumerate(sizes):
            (l, O, E), _ = jax.lax.scan(partial(step, D), (fit(l, D), fit(O, D), E), (site[y * W:y * W + W], rights[y]))
        a = site[None, :] - 1 - jnp.arange(W)[:, None]
        pairs = near[:, site % W] & (a >= 0) & (s[jnp.maximum(a, 0)] + s[None, :] == 3) & (s[None, :] > 0) & (s[None, :] < 3)
        opposite = jnp.sum(pairs & (s[jnp.maximum(a, 0)] > 0))
        psi = l[0][0]
        return -J / 2 * opposite + jnp.where(psi == 0, 0.0, E / jnp.where(psi == 0, 1.0, psi))

    def e_loc(variables, x):
        P = params(variables)
        x = jnp.asarray(x)
        return jax.lax.map(lambda y: local_energy(P, y), x.reshape(-1, x.shape[-1]), batch_size=KBATCH).reshape(x.shape[:-1])
    return e_loc
