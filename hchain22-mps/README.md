# Open 22-atom hydrogen chains in STO-6G: near-exact matrix product states

Four states, one per spacing (1.0, 1.4, 1.8 and 2.8 bohr), for the QMBL rows `Hchain/chain_22_O_R*_sto6g`.
They come from spin-symmetric DMRG on the full Hamiltonian in the verifier's Loewdin orbitals, with 200 spin
multiplets (at most about 480 ordinary states) per bond. The verifier takes no matrix product state files for
hydrogen, so each state is a flax function that contracts its amplitudes, with a local-energy kernel.

```bash
python op_verify.py score --instance-file instances/Hchain/chain_22_O_R1_sto6g.json --seed 1 --out score.json \
  --state hchain_mps.py:build_model --params params/chain_22_O_R1_sto6g.msgpack --kernel hchain_mps.py:build_kernel
```

| File | What it is |
|---|---|
| `hchain_mps.py`, `layout.json` | the state and its kernel |
| `params/` | parameters, one file per chain |
| `scores/` | our two verifier runs per chain with these files |
| `c-state/` | the same states as a C++ function, and two more verifier runs per chain, one with the second sampler |
| `build/` | DMRG (block2 0.5.4), and the scripts that write the parameter files |
| `checks/` | DMRG logs, amplitude checks, exact checks on short chains, kernel check |
| `score_burnin.py` | the verifier with NetKet 3.23's burn-in fix, for NetKet 3.22.4 |

## The local-energy kernel

It contracts `<x|H|psi>` with H as a matrix product operator (block2's SVD construction, cutoff 1e-17). That is the
complete sum over connected configurations, up to about 21,000 of them, without listing them. In the verifier's own
cross-checks it agrees with the full sum to 1.7e-7 hartree or better, where about 1e-6 is allowed. A full run took 41 to
43 minutes on one CPU core with the verifier's code as it is, apart from the burn-in fix. Most of that is the
cross-check. The other runs shared the machine and took up to 73 minutes.

## Checks

- **Exact energies on short chains**, all configurations, no sampling: 6 atoms at 1.8 bohr agrees to 5e-11 hartree;
  10 atoms at 2.8 and 1.0 bohr, cut to 40 multiplets, lie 1.3e-8 and 2.6e-6 hartree above exact.
- **Published energies on longer chains:** 30 atoms at 1.8 bohr gives -16.229689 (DMRG of Motta et al. 2017: -16.22969);
  20 atoms at 3.6 bohr gives -9.6395833 (FCIQMC of Guther et al.: -9.63956 +- 0.00002).
- **Bond dimension:** going from 200 to 400 multiplets lowers the total energy by 1.2e-8 hartree at 1.0 bohr and by less
  than 4e-9 at the other spacings.
- **Amplitudes:** `logpsi-check` passes against a separate numpy contraction, and the flax and C++ versions agree to 2e-15.
