"""Never run on a folder where a solve is running: they share scratch files. Electrons per band around the ring (kx = 0, pi/2 cosine, pi/2 sine, pi), per spin. bands.py L W NF OUTDIR TAG...; plus free fermions"""
import sys, numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
L, W, Nf, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; n = L*W
u = np.array([[.5]*4, [2**-.5, 0, -2**-.5, 0], [0, 2**-.5, 0, -2**-.5], [.5, -.5, .5, -.5]]); e0 = [-2, 0, 0, 2]
f = sorted((e0[k]-2*np.cos(np.pi*m/(L+1)), k) for k in range(4) for m in range(1, L+1)); print('free levels near the edge', [(round(a, 3), k) for a, k in f[Nf-4:Nf+4]], 'filling', np.bincount([k for _, k in f[:Nf]], minlength=4))
if len(sys.argv) > 5:
    d = DMRGDriver(scratch=out+'/tmp', symm_type=SymmetryTypes.SU2, n_threads=1, stack_mem=1 << 30); d.initialize_system(n_sites=n, n_elec=2*Nf, spin=0)
for t in sys.argv[5:]:
    k = d.copy_mps(d.load_mps(tag=t), tag='Y'); p = np.array(d.get_1pdm(k)).reshape(L, W, L, W); print(t, 'per spin', np.round(np.einsum('ka,xaxb,kb->k', u, p, u)/2, 3))
