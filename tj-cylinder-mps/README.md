# t-J cylinder 6x16: a large spin-symmetric matrix product state, scored by sampling

A state for the QMBL row `tJ/rectangular-6x16_96_PO_h8_J0.35` (6 sites around, 16 along, 8 holes, J = 0.35). It comes from
spin-symmetric DMRG with 1,800 multiplets per bond, up to about 6,200 ordinary states. A larger state with 2,400 multiplets
(about 8,300 ordinary states) followed, see [below](#a-larger-state-2400-multiplets). The verifier can contract a matrix
product state exactly only up to about 720 multiplets on this lattice. So the state is a flax function that gives log psi,
with a local-energy kernel, and the verifier samples it.

```bash
python op_verify.py score --instance-file instances/tJ/rectangular-6x16_96_PO_h8_J0.35.json --seed 1 --out score.json \
  --state tj_mps.py:build_model --params tj616_D1800.msgpack --kernel tj_mps.py:make_kernel
```

The parameter file (269 MB) is attached to a release of this repository. The code follows `hubbard-cylinder-mps` in this
repository, for a model without doubly occupied sites.

| File | What it is |
|---|---|
| `tj_mps.py` | the state and its kernel |
| `scores/` | our verifier runs |
| `build/` | DMRG (block2), and the scripts that write the parameter file |
| `checks/` | the DMRG log, and a C++ version of the state with the script that ran the verifier through it |

## The state

The chain runs around the periodic side, folded (0, 1, 5, 2, 4, 3), and then along the open one. The state keeps whole spin
multiplets: a bond is labelled by the electron number N and total spin j on its left, and

    psi(x) = sum over the paths of j of the products of R[p, N, 2j, kind, 2j'] <j m, 1/2 s | j' m'>

with one reduced matrix R per block and ordinary Clebsch-Gordan factors. The total spin is 0.

The verifier starts its chains from random configurations, and most of those have no weight at all in this state, because
DMRG keeps only a few electron numbers and spins at each bond. Where the amplitude is zero, log psi is -700 minus a slope
(the squares of N_up - N_dn and of N minus its mean, summed over the bonds). That is about 300 orders of magnitude below the
state, so it does not change the energy. It leads every chain to the state within a few sweeps (`checks/start.py`). In an early
test without it, one of 8 chains never arrived.

## The local energy

In the t-J model every hop and every spin exchange swaps the states of two neighbouring sites, so each bond gives one
connected configuration. The kernel sums `<x|H|psi>/<x|psi>` over every bond. It contracts from the left, carries along the
vectors in which one of the last six sites has taken another state, and closes each swap at its second site. No bond is left
out or cut off.

## Scores and checks

| | Energy per site |
|---|---:|
| First sampler, seed 601 | -0.547486 ± 0.000015 |
| Second sampler, seed 602 | -0.547466 ± 0.000013 |
| **Both, inverse variance** | **-0.547475 ± 0.000010** |
| The same state, contracted exactly with block2 (`checks/exact_6x16.txt`) | -0.547495 |
| DMRG's last sweep, before its final truncation | -0.547501 |
| Listed DMRG, 1,200 multiplets (McCulloch and others 2001) | -0.547083 |

- Our DMRG at 1,200 multiplets gives a total energy of -52.5204, next to the listed -52.520 at the same size.
- Both are our own accelerated runs with a patched verifier, one with each of its samplers. QMBL has not measured the state.
  `checks/score_tj.py` runs v1.14.3 with NetKet 3.23's burn-in fix and takes the amplitudes from `checks/tj.cpp`, the same state
  in C++, which it compares with the flax state in every block. The first run used the kernel's formula for the local energies,
  the second summed over every connected configuration that the verifier's operator lists. They took 1.4 and 2.1 hours on 4 cores.
- The sampled average is 2.0 standard errors above the exact value of the state. Both runs warn about heavy tails.
- On one core the flax version takes 56 ms per amplitude and 2.1 s per local energy. It has not been run on a GPU.
- `op_verify.py logpsi-check` passes on 48 configurations against `checks/make_configs.py`, a separate numpy contraction:
  largest difference 2.5e-14 (`checks/logpsi_check_6x16.txt`).
- `checks/test_tj.py` compares the flax and C++ local energies with the verifier's operator: 2.3e-13 or less (`checks/test_6x16.txt`).
- On a 4x4 cylinder with 2 holes the energy summed over all 411,840 configurations is -0.588677 per site. DMRG gives -0.588678,
  and full runs with the two samplers -0.588675(1) and -0.588679(2) (`scores/score_4x4*.json`). On the open 4x4 square at J = 0.4 it is -0.564364, against the exact -0.56436.

`checks/tj.cpp` is built with `g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o libtj.so tj.cpp`.

## Starting DMRG with the holes in the right place

The 8 holes form two stripes across the cylinder, near columns 3 and 11, and DMRG moves them very slowly. One random start
left nearly all of them in one half, 0.004 per site too high. `PIN=3:1,11:1` in `build/dmrg_tj.py` adds a potential in the first
six sweeps that draws them to those columns.

## A larger state, 2,400 multiplets

The same code, continued from the 1,800 state with four more sweeps (`build/continue_dmrg.py`, log in `checks/dmrg_6x16_2400.log`).
The parameter file `tj616_D2400.msgpack` (460 MB) is attached to the release `v2026.12-tj-cylinder-mps-2400`.

| | Energy per site |
|---|---:|
| First sampler, seed 701 | -0.547716 ± 0.000011 |
| Second sampler, seed 702 | -0.547697 ± 0.000012 |
| **Both, inverse variance** | **-0.547707 ± 0.000008** |
| The same state, contracted exactly with block2 (`checks/exact_6x16_2400.txt`) | -0.547702 |
| DMRG's last sweep, before its final truncation | -0.547706 |

- Both are our own accelerated runs, one with each sampler. QMBL has not measured the state. `checks/research-verifier` runs the
  unchanged [research verifier](https://github.com/jjoshua2/verifier) 2.10.0 (248067cf) with the amplitudes and local energies of `checks/tj.cpp`,
  compared with the flax state in every block. Every gate passes without a warning, and the runs differ by 1.2 combined errors.
  They took 2.7 and 4.2 hours on 4 cores. All files are in `scores/2400/`.
- `logpsi-check` passes on 48 configurations (largest difference 1.2e-12, `checks/logpsi_check_2400.txt`), and the local energies agree with the
  verifier's operator to 2.1e-13 (`checks/test_6x16_2400.txt`).
- On one core the flax version takes 115 ms per amplitude and 1.6 s per local energy. It has not been run on a GPU.
