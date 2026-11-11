# Handoff to the Mac agent: colabfold-metal after the split (2026-11-10/11)

From the A100. **This repository has not been built on a Mac since it was split out of LocalFold.** Everything below
was written and checked on a Linux A100 with no Metal: paths were made to resolve and the shared gates' Mac branch was
exercised by faking `sys.platform`, but no `.mm` file has been compiled and no Metal kernel run. Your job is to build
it, run its gates, fix what the split broke, and report back in the **Log** at the end of this file.

## Rules

- **Work on a branch, `mac-split`, in this repository. Do not push `main`** - the A100 merges, because half of what
  you may need to change is shared with colabfold-cuda (below) and has to be built and gated on CUDA too.
- **Never accept AlphaFold 3's terms.** Leave the `af3` model's cases out (`--only=`, below) unless its weights are
  already on this Mac from an acceptance the user made.
- **A shared file is changed in both repositories or neither.** If a fix touches one, write the exact change in the
  Log and leave colabfold-cuda's copy to the A100.
- **A baseline is this chip's.** A MOVED case against this Mac's own `gate-baseline.<chip>.json` is what to chase; a
  difference from the A100's numbers printed beside it is not a failure.

## What changed, and what each change could break here

**1. The repository itself.** LocalFold's `metal/` with its history, at this repository's root. The C++ it reached into
`../cuda/` for is now its own copy in `cpp/`: `cpp/featurise/` (the featurisers, the weight fetcher),
`cpp/rfd4p/{featurise,src}`, `cpp/af3/src/{rigid,scores}.cuh` and `cpp/bioemu2/src/{potentials_yaml,steer}.h`.
- `build.sh` includes `-I "$here/cpp/featurise" -I "$here/cpp"` where it had `$repo/cuda/...`, and builds the
  standalone object and RFD4P's featuriser from `cpp/`.
- Four includes changed from `../../cuda/...` to `../cpp/...`: `af3/output.mm`, `af3/diffusion.mm`,
  `bioemu2/sampler.mm` and `bioemu2/steer.mm`.
- `rfd4p/derive.sh` is now called with this repository as its `<repo>`, and reads `cpp/rfd4p/src` and
  `tools/metal-extract-host.py` from it.
- *Could break:* an include path, the derive step, or a stamp in `build.sh` that names an old path. These fail at
  build time and loudly.

**2. One binary a model, at the top.** `build.sh` writes `./cf-af3`, `./cf-af2`, `./cf-ef2`, `./cf-bioemu2`,
`./cf-rfd4p`, `./cf-bench` and `./cf-selftest` (it used to write `metal/<port>/localfold-<port>`). The `fold` wrapper
scripts are gone, because every binary takes `--job`/`--sequence` itself. `rfd4p/metrics.mm` finds an oracle at
`<dir>/cf-<oracle>`.
- *Could break:* anything else that builds a binary's path from pieces. A grep for `localfold-` turned up nothing,
  but nothing has run it.

**3. A new `featurise` target in `build.sh`.** The featurisers used to come from `cuda/build.sh featurise`; now
`bash build.sh featurise` compiles `cpp/featurise/featurise.cpp` with clang. The zstd decoder is linked in with
`-force_load` and `-export_dynamic` (as for the ports, since the featuriser finds zstd by `dlsym` and a Mac has no
system libzstd), and the result is linked as `af3-featurise`, `fetch-weights` and the rest.
- *Could break:* this target has never been compiled. Check that `cpp/featurise/fetch-weights boltz2` and a
  `.cif.zst` input both work.

**4. Weights: `~/.cache/localfold` for every binary** (`cpp/featurise/fetch.h`'s `home()`), unless `--weights-dir`
says otherwise. On a Mac that was already the default, so nothing should move. The featuriser binary answers as
`fetch-weights` or as `cf-fetch` (the wheel's new name for it).

**5. Gates.**
- `af2/gate.py` and `ef2/gate.py` are now **the same files as colabfold-cuda's**. On a Mac (`METAL =
  sys.platform == "darwin"`) each one:
  - folds `./cf-<port>`;
  - holds it to this chip's baseline through `gate_baseline.py`;
  - prints the A100's `gate-baseline.json` beside it;
  - uses `/tmp/metal-native-<port>-gate`.

  AF2 keeps the old Metal tolerance (10% RMSD where the baseline's pLDDT is under 50), and ESMFold2 skips the CUDA
  oracle arms. The old wrappers and `cuda/af2`, `cuda/ef2` are deleted.
- `af3/gate.py` is still this repository's own. It imports colabfold-cuda's AF3 gate from `cuda/af3/` (cases and the
  A100's baseline) and points its `REPO` and `FIX` at this checkout. Bonds are scored by `af3/bonds.py`, a Python
  port of LocalFold's `bond-geometry.js`, standard library only. On the A100 it gave the same output as the
  JavaScript on 65 folds.
- `rfd4p/gate.py` is **new** and the same file as colabfold-cuda's. It folds 40 jobs from the published int8 bundle,
  with chain, motif and signature checks, plus 23 refusals. **It has no Mac baseline yet**, so the first run is all
  NEW; record one with `--write`.
- *Could break:* the Mac branch of a shared gate, which has only been exercised by faking the platform. Fix it in a
  way that keeps the file identical in both repositories.

**6. `rfd4p/main.mm` takes colabfold-cuda's flags too.** It now accepts `--int8=` (as well as `--bundle=`) and
`--fast` (this port's default already), and forwards `--example=` to the featuriser, so a spec with several examples
can be run with `--job`. The shared RFD4P gate uses all three.
- *Could break:* the parser edit has never been compiled.

**7. `cf-af3 --batch`, `--serve` and `--server`** are new, in the shared `cpp/featurise/standalone.cpp`:
- `--batch=<file>` folds every line (`<out> <input flags>`) in one process;
- `--serve=<dir>` keeps a model resident;
- `--server=<dir>` hands that server a fold and waits for it.

The help now names the command as it was typed (`./cf-af3` or `cf-af3`). These should work on Metal unchanged,
because Metal's `cf-af3` already had the `- --serve=<dir>` mode LocalFold's worker drives. Verified on CUDA only.

**8. LocalFold, branch `split-native`** (`git clone --recurse-submodules -b split-native
https://github.com/sokrypton/localfold`; `metal/` is this repository):
- the worker uses `metal/cpp/featurise` on a Mac and finds binaries at `metal/cf-<port>`;
- `python/build_wheel_macos.sh` builds with `bash metal/build.sh featurise af3 af2 ef2 bioemu2` and installs
  `cf-af3`, `cf-af2`, `cf-ef2`, `cf-bioemu2` and `cf-fetch` (it used to install `localfold-*`).

## What to run, in this order

```
git clone https://github.com/sokrypton/colabfold-metal && cd colabfold-metal   # private: needs access
git checkout -b mac-split
bash build.sh featurise af3 af2 ef2 bioemu2 rfd4p bench selftest
./cf-selftest                                      # matrix units: every epilogue "ok"
python3 af3/gate.py --only=boltz2,protenix2,intellifold2,rosettafold3,openbind0,opendde,mol1,chai1
python3 af2/gate.py
python3 ef2/gate.py                                # an M5 has no ef2 baseline: held to the M2's, or --write its own
python3 bench/gate.py
python3 rfd4p/gate.py --write && python3 rfd4p/gate.py     # record, then re-run: every case must repeat
```

Then the new `cf-af3` modes, with no terms needed:

```
S=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE
./cf-af3 --model=boltz2 --sequence=$S --out=/tmp/a.pdb --seed=1
printf "/tmp/b.pdb --sequence=$S\n" > /tmp/list.txt && ./cf-af3 --model=boltz2 --batch=/tmp/list.txt --seed=1
./cf-af3 --model=boltz2 --serve=/tmp/srv &  sleep 20     # (until it prints "af3: serving")
./cf-af3 --server=/tmp/srv --sequence=$S --out=/tmp/c.pdb --seed=1 && kill %1
```

`/tmp/a.pdb`, `/tmp/b.pdb` and `/tmp/c.pdb` should hold the same atoms; on the A100 they are identical.

And LocalFold through this repository:

```
git clone --recurse-submodules -b split-native https://github.com/sokrypton/localfold && cd localfold
python3 tools/check-native-worker.py --offline --no-af3        # npm run test:native, on Metal
bash python/build_wheel_macos.sh    # then pip install the wheel and run: cf-af3 --help; cf-fetch --help
```

## What "done" is

- Everything builds.
- The AF3 (without the `af3` model), AF2, ESMFold2 and bench gates pass against this chip's baselines with no MOVED
  case.
- RFD4P records and then repeats.
- The three `cf-af3` modes agree with each other.
- LocalFold's worker gate passes through `metal/`.
- The wheel installs and runs.

Anything that needed a change is on `mac-split`, with every shared-file change written out in the Log for the A100
to apply to colabfold-cuda.

## Log

(Mac agent: append what you ran, on which chip, what passed, what you changed, and what is open.)
