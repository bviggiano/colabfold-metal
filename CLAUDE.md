# Working on colabfold-metal

The native Metal ports, split out of LocalFold (2026-11-10) with their history. [`docs/METAL.md`](docs/METAL.md)
is the full record (the layout, the gates' numbers, speed, memory, and the traps that each cost time); this file is
how to work here.

🔴 **Not built on a Mac since the split.** Its paths were rewritten for standalone use and its gates' cases were
checked to resolve on a machine without Metal. **[`docs/HANDOFF-SPLIT.md`](docs/HANDOFF-SPLIT.md) is the first job
on a Mac**: what changed, what each change could break, what to run, and a Log to report back in.

## The rules of this repository

- **One binary a model, at the top:** `bash build.sh featurise af3 af2 ef2 ...` writes `./cf-af3`, `./cf-af2`,
  `./cf-ef2`, `./cf-bioemu2`, `./cf-rfd4p`, `./cf-bench`, `./cf-selftest`. A folder holds a port's source.
- **No JavaScript; Python only for gates and tools.** The JavaScript a port is compared against is LocalFold's.
- **Shared with colabfold-cuda, byte for byte, at the same paths:** `cpp/` (the featurisers, the weight fetcher, the
  host headers this port includes), `af2/gate.py`, `ef2/gate.py`, `rfd4p/gate.py`, `af3/score.py`, `af3/bonds.py`, `served.py` and
  `gate_baseline.py`. A change to any of them is made in both repositories (`diff` the two trees before committing).
  `cuda/af3/` is colabfold-cuda's AF3 gate, which `af3/gate.py` here takes its cases and the A100's baseline from.
- **Weights:** `~/.cache/localfold`, or `--weights-dir`, for every binary and both backends.
- **A change is gated here, then LocalFold bumps its `metal/` pin.**

## Gates

```
python3 af3/gate.py       # colabfold-cuda's AF3 cases and two of Chai-1's, this chip's baseline, the A100's beside it
python3 af2/gate.py       # the same file as colabfold-cuda's: on a Mac it folds ./cf-af2 against this chip's baseline
python3 ef2/gate.py
python3 rfd4p/gate.py     # the same file as colabfold-cuda's; no Mac baseline yet: its first run is NEW, --write records it
python3 bench/gate.py     # the GEMM's speed, this chip's own times
```

A baseline is one chip's (`<port>/gate-baseline.<chip>.json`, gate_baseline.py); one with none of its own is held
to its generation's, else the M2's. `--write` re-records after a deliberate change - only then.
