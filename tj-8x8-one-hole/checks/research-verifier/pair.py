"""The verifier's own run_pair.py with the scorer of this folder: same plan, seeds, saved progress, audit and combine.
A finished pair is relabelled accelerated: verified and claim_ready are set to false, whatever the audit says."""
import os, sys, json, pathlib, importlib.util
here = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("accel_op", here/"op_verify.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import run_pair
rc = run_pair.main(sys.argv[1:], scorer=here); d = pathlib.Path(sys.argv[sys.argv.index("--dir")+1])
for name in ("summary.json", "entry.json"):
    if (d/name).exists():
        r = json.loads((d/name).read_text()); r.update(evidence="accelerated", accelerated_pair=rc == 0, verified=False, claim_ready=False)
        if name == "summary.json": r["mode"] = "accelerated"
        (d/name).write_text(json.dumps(r, indent=2)+"\n")
print("relabelled accelerated, exit", rc); sys.exit(rc)
