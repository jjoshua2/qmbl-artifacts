# t-J, one hole on the open 8x8 lattice: a spin-1/2 matrix product state, scored by sampling

A state for the QMBL row `tJ/square_64_O_h1_J0.333333` (63 electrons, J = 1/3, open edges). It comes from spin-symmetric DMRG with
2,002 multiplets per bond, up to about 8,500 ordinary states, and has total spin 1/2. The verifier can't contract a state of this size
exactly, so it is a flax function that gives log psi, with a local-energy kernel, and the verifier samples it.

```bash
python op_verify.py score --instance-file instances/tJ/square_64_O_h1_J0.333333.json --seed 1 --out score.json \
  --state tj_any.py:build_model --params tj88h1_G.msgpack --kernel tj_any.py:make_kernel
```

The parameter file (256 MB) is attached to the release `v2026.12-tj-8x8-one-hole-mps`. The state, its formula and its kernel are those of
`tj-cylinder-mps` in this repository, with two differences: the chain may visit the sites in any order (here row by row, back and forth),
and the total spin is 0 or 1/2.

| | Energy per site |
|---|---:|
| First sampler, seed 801 | -0.3801089 ± 0.0000042 |
| Second sampler, seed 802 | -0.3801117 ± 0.0000041 |
| **Both, inverse variance** | -0.3801103 ± 0.0000029 |
| The same state, contracted exactly with block2 | -0.3801149 |
| Listed DMRG, up to 5,000 states (Cui, Zhao and Weng 2026, -72.979 J in total) | -0.3800990 |

- Both are our own accelerated runs, one with each sampler. QMBL has not measured the state. `checks/research-verifier` runs the unchanged
  [research verifier](https://github.com/jjoshua2/verifier) 2.10.0 (248067cf) with the amplitudes and local energies of `checks/tj.cpp`,
  compared with the flax state in every block. Both qualify, and both warn about heavy tails (Hill tail index 2.70 and 2.82). The runs took 2.8 and 2.7 hours on 4 cores. All files are in `scores/`.
- `logpsi-check` passes on 48 configurations (largest difference 2.1e-13), and the local energies agree with the verifier's operator to 7.8e-14.
- On an open 4x4 cell with one hole (`checks/instances`) the energy summed over all 102,960 configurations is -6.653209247, equal to DMRG's.
- On one core the flax version takes 84 ms per amplitude and 4.5 s per local energy, measured while the machine was busy. It has not been run on a GPU.

## Writing out a state with total spin 1/2 without loss

DMRG keeps the multiplets that matter as seen from the block it grows. With total spin 1/2 these differ between left and right blocks: one
left block with spin j joins right blocks with spin j - 1/2 and j + 1/2. Moving the center to the end of the chain, as an export must, then
drops a little at every bond, 0.0005 in total energy here, a tenth of what going from 1,200 to 2,000 multiplets gained.

`build/finish_singlet.py` adds one far spin 1/2 that couples to nothing. The whole chain is a singlet, left and right blocks have the same
multiplets, and one-site sweeps end with a discarded weight of about 1e-16. The extra spin is then taken off exactly. A sweep takes 5 to 7
minutes on 4 cores.

| File | What it is |
|---|---|
| `tj_any.py` | the state and its kernel |
| `scores/` | our verifier runs |
| `build/` | DMRG (block2), and the scripts that write the parameter file |
| `checks/` | logs, and a C++ version of the state with the script that ran the verifier through it |

The paths in the scripts are those of the machine they ran on.
