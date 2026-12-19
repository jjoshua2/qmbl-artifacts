# Impurity exact-MPS states

Production pipeline for the Impurity/TB-DMFT_9 record state:

1. `xcheck_impurity_tenpy.py` — TeNPy DMRG driver building the impurity Hamiltonian (Kanamori +
   complex hybridization) in the verifier's orbital ordering; run with
   `python xcheck_impurity_tenpy.py instances/Impurity/TB-DMFT_9.json --chi 1200 --sweeps 20 --save-mps state.h5`
   inside the verifier checkout (needs the qrec_verify package for instance reading).
   The exported tensors are exactly real for the non-SOC instance; converting complex128 -> float64
   halves storage with zero numerical change.
2. Lossless distribution: tensors rewritten into HDF5 with per-dataset gzip-4+shuffle. The MPS is
   94.6% exact zeros from U(1) charge x U(1) spin symmetry, so 862 MB compresses to 49 MB with
   bit-exact content; h5py reads it transparently.
3. Scoring: `op_verify.py mps-score` with the exact-MPS Impurity route. The verifier patch is
   `upstream-impurity-mps.patch` (adds build_impurity_mpo to qrec_verify/mps.py; upstreaming in
   progress). Exact contraction of the chi1200 state: -112.90428524413696, deterministic sigma 0,
   two independent contraction orders agree to 7e-11.
