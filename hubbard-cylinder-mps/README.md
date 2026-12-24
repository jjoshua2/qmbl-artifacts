# Hubbard cylinder 4x16, U = 8, 52 electrons: a large spin-symmetric matrix product state, scored by sampling

One state, for the QMBL row `Hubbard/rectangular-4x16_64_PO_26_8`. It comes from spin-symmetric DMRG with 2,000
multiplets per bond, up to about 5,700 ordinary states. The verifier can contract a matrix product state exactly only up
to about 750 to 1,200 multiplets on this lattice. So the state is a flax function that gives log psi, with a
local-energy kernel, and the verifier samples it.

```bash
python op_verify.py score --instance-file instances/Hubbard/rectangular-4x16_64_PO_26_8.json --seed 1 --out score.json \
  --state hub_mps2.py:build_model --params h26_D2000_2.msgpack --kernel hub_mps2.py:make_kernel
```

The parameter file (243 MB, sha256 `45f784436727922713c55d9ded7502938491f4ac4691fefac2681be838b6c7a5`) is attached to a
release of this repository.

| File | What it is |
|---|---|
| `hub_mps2.py` | the state and its kernel |
| `scores/` | our two verifier runs |
| `build/` | DMRG (block2), and the scripts that write the parameter file |
| `checks/` | the DMRG log, and a C++ version of the state with the script that ran the verifier through it |

## The state

The chain runs around the periodic side and then along the open one. The state keeps whole spin multiplets: a bond is
labelled by the electron number N and total spin j on its left, and

    psi(x) = sum over the paths of j of the products of R[p, N, 2j, kind, 2j'] <j m, 1/2 s | j' m'>

with one reduced matrix R per block and ordinary Clebsch-Gordan factors. The total spin is 0.

## The local energy

The kernel sums `<x|H|psi>/<x|psi>` over every hop. It contracts from the left, carries along the vectors in which one
electron has been added or removed at one of the last four sites, and closes each hop at the site where the electron
lands. No hop is left out or cut off.

## Scores and checks

Two full-budget verifier runs give -0.853389(28) and -0.853346(29) per site, combined -0.853368(20). DMRG's own energy is
-0.853374. The listed DMRG value is -0.853000.

- The runs used `checks/score_hub.py`: the verifier v1.14.3 with NetKet 3.23's burn-in fix, and with amplitudes and local
  energies from `checks/hub.cpp`, the same state in C++. It compares both with the flax state while it runs. Each run took
  about 1.1 hours on 4 cores. On one core the flax version takes 18 ms per amplitude and 1.0 s per local energy.
- `op_verify.py logpsi-check` passes on 48 configurations against `checks/make_configs.py`, a separate numpy contraction:
  largest difference 4e-14 (`checks/logpsi_check.txt`).
- `checks/test44.py` compares the C++ local energies with the verifier's operator on a 4x4 cylinder: 3e-14.

`checks/hub.cpp` is built with `g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o libhub.so hub.cpp`.
