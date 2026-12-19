# HEG plane-wave Hartree-Fock first states

`heg_planewave_slater_parametric.py` — jax adapter for the plane-wave HF Slater determinant
on QMBL HEG2D/HEG3D instances. `params/*.npz` — per-instance occupied k-point sets (not fitted
parameters; they make the parameter-free HF state visible to the verifier state hash). Weak but
valid first-state baselines for no-bar rows.
