# DMRG states for the open square-lattice transverse-field Ising model

`tfising_dmrg_runner.py` runs two-site DMRG (TeNPy) in the basis where the Z2 parity is diagonal, with
the parity conserved, then rotates each site tensor back to the verifier's S^z basis and writes the
HDF5 file of `MPS_FORMAT.md`. The rotation is a single-site Hadamard, exact and with no change of bond
dimension. Sites are ordered along a snake.

    QMBL_VERIFIER=/path/to/verifier python tfising_dmrg_runner.py --instance-file TFIsing_square_64_O_3.json \
        --chi 384 --sweeps 10 --out-h5 state.h5 --summary-json summary.json

Needs `physics-tenpy`, `h5py` and a checkout of the QMBL verifier. The states are release assets of this
repository. Score them with `op_verify.py mps-score`.
