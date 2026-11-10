"""The Metal port's ESMFold2 gate: cuda/ef2/gate.py's fold arm - its cases, tolerances and scoring - with its fold
command and baseline pointed at metal/ef2 (metal/ef2/fold runs the native metal/ef2/localfold-ef2; the weights are the
checkout's bundles). The oracle arm needs biohub's forward and is not run here. The A100's baseline is printed beside.

    python3 metal/ef2/gate.py [--write] [--only=6mrr,...]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)   # (this repository; the CUDA gate it runs is its copy in cuda/)
sys.path.insert(0, os.path.join(REPO, "cuda", "ef2"))
import gate  # noqa: E402

a100 = json.load(open(gate.BASELINE)) if os.path.exists(gate.BASELINE) else {}
gate.HERE = HERE
gate.REPO, gate.FIX = REPO, os.path.join(REPO, "fixtures")   # (this repository's featurisers, scorers and fixtures)
sys.path.insert(0, REPO)
import gate_baseline  # noqa: E402
gate.BASELINE = gate_baseline.baseline(gate.HERE, write="--write" in sys.argv)   # (this chip's: metal/gate_baseline.py)
gate.TMP = os.environ.get("GATE_TMP", "/tmp/metal-native-ef2-gate")
gate.oracle_cases = lambda: []
cases = gate.fold_cases
WEIGHTS = os.environ.get("LOCALFOLD_WEIGHTS", os.path.expanduser("~/.cache/localfold"))   # (the checkout's esmfold2 export has no confidence head)
gate.fold_cases = lambda: [(c[0], c[1] + ["--fast", f"--weights-dir={WEIGHTS}"], *c[2:]) for c in cases()]
print("A100 baseline: " + ", ".join(f"{k} {v.get('rmsd')} / {v.get('plddt')}" for k, v in sorted(a100.items())))
gate.main()
