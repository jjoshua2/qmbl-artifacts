"""Plane-wave Hartree-Fock Slater determinant for QMBL HEG instances, parametric version.

The checkpoint npz stores the occupied reciprocal-space vectors `k_up` and `k_down`
produced by make_param_checkpoint.py.  They are not fitted variational parameters; they
make the otherwise parameter-free HF state visible to the verifier's state hash and make
the checkpoint scientifically meaningful.
"""
import jax.numpy as jnp


def build(instance):
    dim = 2 if instance["model"] == "HEG2D" else 3
    n_up = int(instance["params"]["N_up"])

    def apply_fn(params, x):
        r = x.reshape(x.shape[0], -1, dim)
        ku = jnp.asarray(params["k_up"])
        kd = jnp.asarray(params["k_down"])

        def logdet(rs, ks):
            if ks.shape[0] == 0:
                return jnp.zeros(r.shape[0], jnp.complex128)
            mat = jnp.exp(1j * jnp.einsum("bnd,kd->bnk", rs, ks))
            sign, logabs = jnp.linalg.slogdet(mat)
            return logabs + jnp.log(sign)

        return logdet(r[:, :n_up], ku) + logdet(r[:, n_up:], kd)

    return apply_fn
