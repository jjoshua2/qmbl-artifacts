# SOC 19 grouped arms DMRG checkpoint

Impurity/TB-DMFT-SOC_19. Bond dimension 960. The frozen checkpoint is licensed under Apache-2.0. The tensor data are stored in 22 binary parts to allow transport without reducing precision. Concatenate in numerical order, then verify the checksum. No extraction or decompression is required.

```sh
cat part-?? > TB-DMFT-SOC_19-chi960.h5
sha256sum -c SHA256SUMS
```

[Solver](https://github.com/jjoshua2/verifier/blob/a8a1e98cbe38451cfbe520e888f611e652c4880d/experiments/impurity/VARIANCE.md) and [research measurements](https://github.com/jjoshua2/open-problems/tree/88629138944f229597e1323d94e8d5e2bc9a69e4/research/impurity-variance-step/checks/soc960). This is an unmodified complex128 export. The energy is a total.
