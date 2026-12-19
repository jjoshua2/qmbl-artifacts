"""Constant-magnitude lattice state with a scalar Gutzwiller double-occupancy factor.

log psi(x) = -g * sum_i n_up(i) n_down(i), in the fixed-(N_up,N_down) Fock sector.
This is a simple positive variational state intended for first-state/cost studies.
Parameter file: npz with scalar array `g`.
"""
import numpy as np
import jax.numpy as jnp


def build(instance):
    n = int(instance["n_sites"])

    def apply_fn(params, x):
        x = jnp.asarray(x)
        nd = x[:, :n].astype(jnp.float64)
        nu = x[:, n:].astype(jnp.float64)
        g = jnp.asarray(params["g"], dtype=jnp.float64)
        return -g * jnp.sum(nd * nu, axis=1).astype(jnp.complex128)

    return apply_fn


def load_params(path):
    z = np.load(path)
    return {"g": jnp.asarray(z["g"], dtype=jnp.float64)}
