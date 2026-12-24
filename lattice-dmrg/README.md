# DMRG states for the open square-lattice transverse-field Ising model

`tfising_dmrg_runner.py` runs two-site DMRG (TeNPy) in the basis where the Z2 parity is diagonal, with
the parity conserved, then rotates each site tensor back to the verifier's S^z basis and writes the
HDF5 file of `MPS_FORMAT.md`. The rotation is a single-site Hadamard, exact and with no change of bond
dimension. Sites are ordered along a snake.

    QMBL_VERIFIER=/path/to/verifier python tfising_dmrg_runner.py --instance-file TFIsing_square_64_O_3.json \
        --chi 384 --sweeps 10 --out-h5 state.h5 --summary-json summary.json

Needs `physics-tenpy`, `h5py` and a checkout of the QMBL verifier. The states are release assets of this
repository. Score them with `op_verify.py mps-score`.

## tJ rectangles (open boundary) — SU(2) block2 DMRG

`tj_dmrg_runner.py` runs spin-adapted SU(2) two-site DMRG (`pyblock2`) on open tJ rectangles, converging
each bond dimension thoroughly (noise ramp 1e-3 -> 1e-4 -> 1e-5 -> 0 ending in clean sweeps) before raising it:

    python tj_dmrg_runner.py Lx Ly J holes D1,D2,... threads outroot ordering
    # e.g. python tj_dmrg_runner.py 6 8 0.4 6 300,500,700,900,1000 4 /tmp/run ysnake

The chain ordering of the 2D lattice is the dominant accuracy lever for chi-limited MPS on rectangles. We use
the short-axis snake (`ysnake`): the chain traverses the short axis, so the perpendicular nearest-neighbour bonds
span only ~width chain sites. On narrow rectangles this measurably beats both the long-axis snake and
space-filling curves (hilbert/gilbert). Checkpointed after every sweep, resumable.

`tj_export.py` Clebsch-Gordan-expands the converged SU(2) multiplet MPS into a dense Sz-resolved MPS and writes
the HDF5 of `MPS_FORMAT.md` (energy attribute = exact expectation, NOT the last DMRG eigenvalue, which is
optimistic). The exported max bond dimension is ~3.3x the multiplet count. Score with `op_verify.py mps-score`;
the exact `<H>` contraction is memory-bandwidth-bound on CPU.

    python tj_export.py Lx Ly J holes out.h5 ysnake /tmp/run

Validated by reproducing the incumbent 6x8 snake-D600 reference energy exactly, and by the verifier's
stated-energy gate on export. Needs `pyblock2`, `h5py`.
