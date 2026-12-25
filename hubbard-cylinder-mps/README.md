# Hubbard cylinders 4x16: large spin-symmetric matrix product states, scored by sampling

States for the QMBL rows `Hubbard/rectangular-4x16_64_PO_*`, listed under Scores. They come from spin-symmetric DMRG with
2,000 or 2,500 multiplets per bond, up to about 7,300 ordinary states. The verifier can contract a matrix product state exactly only up
to about 750 to 1,200 multiplets on this lattice. So each state is a flax function that gives log psi, with a
local-energy kernel, and the verifier samples it. The example is the row with 52 electrons at U = 8.

```bash
python op_verify.py score --instance-file instances/Hubbard/rectangular-4x16_64_PO_26_8.json --seed 1 --out score.json \
  --state hub_mps2.py:build_model --params h26_D2000_2.msgpack --kernel hub_mps2.py:make_kernel
```

The parameter files (220 to 365 MB) are attached to a release of this repository.

| File | What it is |
|---|---|
| `hub_mps2.py` | the state and its kernel |
| `scores/` | our verifier runs |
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

| Electrons, U | Two full-budget verifier runs, combined | DMRG's own energy | Listed DMRG | Parameter file, sha256 |
|---|---|---|---|---|
| 52, 8 | -0.853368(20) | -0.853374 | -0.853000 | `h26_D2000_2.msgpack`, `45f784436727922713c55d9ded7502938491f4ac4691fefac2681be838b6c7a5` |
| 60, 8 | -0.638002(7) | -0.638004 | -0.637875 | `h30_8_D2500.msgpack`, `a9b084a6d1c12f6d16cbb577c214384c23d225b9196cb965a10a92dcba201305` |
| 56, 2 | -1.261463(14) | -1.261458 | -1.261188 | `h28_2_D2000.msgpack`, `78dab8870fd757319a7fff0f86394aa44bec22d13f0ee487b021822543565415` |
| 60, 2 | -1.220188(13) | -1.220202 | -1.219906 | `h30_2_D2500.msgpack`, `0df486b925d897c62cdb793f4c690c46b1b8b16307db7667179c50463bd7472c` |
| 64, 2 | -1.171280(8) | -1.171283 | -1.171078 | `h32_2_D2500.msgpack`, `c809e3c167f8b85304d1863c8f9267013d0931a89fe0230066b59a56f627a861` |

In `scores/` and `checks/`, files with `28_2`, `30_2` or `32_2` in the name belong to 56, 60 or 64 electrons at U = 2, those with `30_8` to 60 electrons at U = 8, the others to the first row.

- The runs used `checks/score_hub.py`: the verifier v1.14.3 with NetKet 3.23's burn-in fix, and with amplitudes and local
  energies from `checks/hub.cpp`, the same state in C++. It compares both with the flax state while it runs. Each run took
  0.7 to 1.8 hours on 4 cores. On one core the flax version takes 13 to 23 ms per amplitude and 0.7 to 1.0 s per local energy.
- `op_verify.py logpsi-check` passes on 48 configurations against `checks/make_configs.py`, a separate numpy contraction:
  largest difference 1.8e-13 or less (`checks/logpsi_check*.txt`).
- `checks/test44.py` compares the C++ local energies with the verifier's operator on a 4x4 cylinder: 3e-14.

`checks/hub.cpp` is built with `g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o libhub.so hub.cpp`.

## Starting DMRG in the right bands at U = 2

At weak interaction the electrons nearly fill separate bands around the ring, and two-site DMRG rarely moves them from one
band to another. A random start can settle in the wrong filling with a small discarded weight and too high an energy
(`checks/dmrg_30_2_wrong_bands.log`).
`build/bands.py` prints the filling next to that of free electrons. `PIN=0.6` in `build/dmrg_hub.py` adds a field in the
first ten sweeps that moves electrons out of the bands kx = 0 and pi.
