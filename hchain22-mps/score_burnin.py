"""op_verify.py for NetKet 3.22.4 with three changes that leave every formula alone:
1. the one-line burn-in fix NetKet 3.23.0 made to MCState.sample (netket/netket#2292);
2. speed only: HostLogPsi rounds int8 occupations with np.rint, which goes through float16 (software, about 65 ms per
   sample here); int8 input is already whole, so it is passed on as it is. QMBL_KEEP_RINT=1 keeps the original.
3. speed only: generic_local_energy asks for %d amplitudes per call instead of 64. QMBL_KEEP_CHUNK=1 keeps 64.
usage: python score_burnin.py <verifier checkout> score --instance-file ... (the arguments of op_verify.py)"""
import inspect, os, sys, textwrap
import netket.vqs.mc.mc_state.state as S
src = textwrap.dedent(inspect.getsource(S.MCState.sample))
old = "if self.n_discard_per_chain > 0:"
if old in src:
    exec(compile(src.replace(old, "if n_discard_per_chain > 0:"), "MCState.sample (patched)", "exec"), S.__dict__)
    S.MCState.sample = S.__dict__.pop("sample")
    print("[burn-in fix applied to MCState.sample]", flush=True)
v = sys.argv.pop(1)
sys.path.insert(0, v)
import qrec_verify.external as X
if not os.environ.get("QMBL_KEEP_RINT"):
    src = textwrap.dedent(inspect.getsource(X.HostLogPsi.__call__))
    old = "np.ascontiguousarray(np.rint(x.reshape(-1, self.n_dof)).astype(np.int8))"
    assert old in src
    new = "np.ascontiguousarray(x.reshape(-1, self.n_dof) if x.dtype == np.int8 else np.rint(x.reshape(-1, self.n_dof)).astype(np.int8))"
    exec(compile(src.replace(old, new), "HostLogPsi.__call__ (patched)", "exec"), X.__dict__)
    X.HostLogPsi.__call__ = X.__dict__.pop("__call__")
    print("[int8 input passed on without np.rint]", flush=True)
import op_verify
if not os.environ.get("QMBL_KEEP_CHUNK"):
    from qrec_verify import score as SC
    assert SC.generic_local_energy.__defaults__ == (64,)
    SC.generic_local_energy.__defaults__ = (int(os.environ.get("QMBL_GENERIC_CHUNK", "8192")),)
    print("[generic_local_energy: %d amplitudes per call]" % SC.generic_local_energy.__defaults__, flush=True)
sys.exit(op_verify.main(sys.argv[1:]))
