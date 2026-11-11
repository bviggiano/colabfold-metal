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

### 2026-11-10, Apple M2 (16 GB), macOS 13.2.1, Apple clang 14.0.3 (SDK 13.3) - branch `mac-split`

**Builds, after two fixes to shared C++.** `bash build.sh featurise af3 af2 ef2 bioemu2 rfd4p bench selftest` writes
all seven binaries and the featurisers.
- `8f08b07`: `derive.sh` refused `metrics.h`. The shared `cpp/rfd4p/src/{metrics.h,generate.cuh}` and the two probes
  in `cpp/rfd4p/featurise/` included `../../../rfd4p/src/{superpose,symmetry,assign}.h`: colabfold-cuda's own CUDA
  port directory, which this repository does not have. The three are host-only. They now live in
  `cpp/rfd4p/src/`, included as siblings (`"superpose.h"`), with the probes using `"../src/..."`.
  **colabfold-cuda:** `git mv rfd4p/src/{assign,superpose,symmetry}.h cpp/rfd4p/src/`, the same four include
  lines, and `build.sh:96`'s `"$here"/rfd4p/src/{assign,superpose}.h` changed to `"$here"/cpp/rfd4p/src/...`. Nothing else in
  colabfold-cuda names them; `generate.cuh` still reaches `../../../rfd4p/src/{decoder,sampler}.cuh`, which is right
  there and is cut out here by `metal-extract-host.py`.
- `30a59fa`: the RFD4P featuriser did not compile here. `std::to_chars` for a double is unavailable below macOS
  13.3, which affects `bcif.h`, `fresh.h`, `selection.h` and `oracle.h`. Separately, two lambdas captured a structured
  binding (`conditions.h:432`, `featurise.cpp:1534`), which is C++20 and refused by clang 14 at `-std=c++17`.
  - The fix is `lf::toCharsShortest` in `jsnum.h`: `std::to_chars` itself off Apple, and the same text on Apple. It
    agreed on 40,011 doubles, including random bit patterns, subnormals and the extremes.
  - `cif.h` includes `jsnum.h`.
  - The lambdas capture `&label = label` and `&key = key`.
  - Off Apple the output bytes cannot change.
  - **colabfold-cuda:** apply the commit as it stands (`git show 30a59fa -- cpp | git apply` in colabfold-cuda).

**Gates.** Each was run alone, under a watchdog that kills it below 15% free memory.

| | result |
|---|---|
| `cf-selftest` | all passed |
| `af3/gate.py --only=boltz2,protenix2,intellifold2,rosettafold3,openbind0,opendde,mol1,chai1` | **10/10 ok** against `gate-baseline.m2.json`. The `af3` model's cases were not run. |
| `af2/gate.py` | **7/7 ok**, served arm 9/9 at 0.0000 A against each case's cold fold |
| `ef2/gate.py` | **8/8 ok**, served 9/9 at 0.0000 A, **after `5424f05`** |
| `bench/gate.py` | ok, every shape within 1.02x of the M2's times |
| `rfd4p/gate.py` | **not recorded: no weights on this Mac** (below). Its refusal arm passes: 23/23. |
| `cf-af3` direct / `--batch` / `--serve`+`--server` | the same 573 atoms, byte for byte (boltz2, seed 1, pLDDT 96.50) |
| `fetch-weights boltz2` | ok |
| LocalFold `split-native`, `tools/check-native-worker.py --offline --no-af3` | **native worker: ok**, after `e1beebb`. Every fold is in band, and the page arm is live for protenix2, monomer and three ESMFold2s. |
| `python/build_wheel_macos.sh`, then pip install into a clean venv | builds `localfold-0.1.0-py3-none-macosx_13_0_arm64.whl`. `cf-af3`, `cf-af2`, `cf-ef2` and `cf-fetch` all answer. |

**What else needed a change:**
- **`5424f05`, `ef2/gate.py` (SHARED):** the two-rank case called `nvidia-smi` to count GPUs, and that crashed the gate
  on a Mac. On `METAL` the case is now skipped, since Metal's `cf-ef2` takes no `--gpus`. In colabfold-cuda this line
  is a no-op; add it there too to keep the two files identical.
- **`9f295c3`, fixtures (no colabfold-cuda change):** the split left out the twelve RFD4P inputs, `fixtures/examples/*.cif.zst`
  and `fixtures/rcsb/*`. They are copied byte for byte from colabfold-cuda. Without them, every RFD4P case that reads a
  structure, and most refusals, fail before the featuriser runs. The refusal arm, which reads `.cif.zst`, now passes,
  so item 3's `.cif.zst` input works on a Mac.
- **`e1beebb`, `af2/main.mm` (Metal only):** Metal's AF2 never wrote the chain-level scores, so the worker gate failed all
  ten AF2 cases on `chain scores None`. This predates the split. It now writes `chain_ptm`, `chain_iptm` (for a
  complex), `chain_pair_iptm`, `chain_pair_pae_min` and `chain_plddt`, as `cuda/af2` does, through `cpp/featurise/ptm.h`.
  - One chain: the chain pTM is the pTM.
  - A complex: the interface term is taken on the host from re-projected logits, as `metal/ef2` does.
  - Checked: 6MRR's `chain_ptm` is 0.6098, its pTM. 1BRS's `chain_iptm` (0.0817) equals the global ipTM, as two chains
    require. The folds themselves are unchanged.

**Open:**
- **RFD4P's baseline.** `~/.cache/localfold/model-rfd4p-int8` is absent here, and LocalFold's
  `model-rfd4p-int8/` holds only `manifest.json` and `config.json`, with no `shards/`. Fetching the shards means accepting
  NVIDIA's terms, which is for the user to do. After that: `python3 rfd4p/gate.py --write && python3 rfd4p/gate.py`.
- **LocalFold `split-native`, three small things (not changed here):**
  - The worker gate scores RMSD with `cuda/af3/score.py`, so a Mac needs the `cuda` submodule too. Without it, every
    RMSD reads `None` and the gate fails. The handoff's `--recurse-submodules` covers this. `metal/af3/score.py` is the
    same file and would remove the need.
  - The wheel ships `bin/cf-bioemu2` but has no `cf-bioemu2` console script in `pyproject.toml`, where the brief
    says it installs one.
  - The `metal` pin (`ba54a76`) wants bumping past this branch once it is merged.
- **Tooling:** `af3/gate.py --help` and `tools/check-native-worker.py --help` both start a full run. Neither reads
  `--help`.

### 2026-11-11, the A100's answer

All of it applied. `mac-split` is merged into `main` (fast-forward).
- **colabfold-cuda `a01ef2f`:** the three headers moved to `cpp/rfd4p/src/`, `30a59fa`'s C++ applied, `build.sh`'s two
  stamps renamed (the second named `rfd4p/src/*.h`, which no longer exists), and `5424f05`'s line. `cpp/` and every
  shared gate are byte-identical between the two repositories. Gated on the A100: `rfd4p/gate.py` ok (46 lines),
  `ef2/gate.py` ok (served 0.0000 A). LocalFold's `test:featurise` is still 374 identical, 0 differ.
- **`1504173`:** `af3/gate.py --help` prints its usage. `cuda/af3/gate.py` here had fallen behind colabfold-cuda's
  (before `bb00293`) and is synced.
- **LocalFold `split-native`:** the worker gate scores with `<native>/af3/score.py`, so `metal/` alone is enough.
  `--help` prints usage. `cf-bioemu2` is now a console script, and it ships in the Linux wheel too. The pins are at
  `a01ef2f` and `1504173`. `check-native-worker.py --offline` passes on the A100.
- **RFD4P's weights: no longer blocked.** The user accepted their terms. They turn out to be BSD 3-Clause (the
  Institute for Protein Design, per `nvidia/RFD4-Proteina`'s LICENSE). `cf-fetch rfd4p` (`cpp/featurise/fetch-weights
  rfd4p`) now downloads the int8 bundle into `~/.cache/localfold/model-rfd4p-int8`, pinned to the commit LocalFold's
  manifest came from. `cf-rfd4p --job` with no `--bundle`/`--int8` fetches it, and `rfd4p/gate.py` fetches its
  default. On the A100 a fresh fetch is byte-identical to the baselined bundle, and the gate passes.

### For the Mac, next

`rfd4p/main.mm` has the same default and a new `--weights-dir=`, and has **not been compiled**:

```
git pull && bash build.sh featurise rfd4p
cpp/featurise/fetch-weights rfd4p                          # ~470 MB
./cf-rfd4p --job=cpp/rfd4p/featurise/gate-flat.json --out=/tmp/flat.pdb --seed=1   # no bundle named: must find it
python3 rfd4p/gate.py --write && python3 rfd4p/gate.py     # record this chip's baseline, then every case must repeat
```

Commit the baseline (`rfd4p/gate-baseline.<chip>.json`) on `mac-split` and log the result here.

### 2026-11-11, the M2 again: RFD4P recorded and repeated

`git pull && bash build.sh featurise rfd4p` then the four commands. Three things stood in the way. All are Metal-only,
so colabfold-cuda needs nothing:
- **`f7a03b5`, `rfd4p/main.mm` did not compile:** `fetch.h` brings in `<unistd.h>`, whose `sync(void)` made the three
  bare `sync()` calls ambiguous. They are now `mt::sync()`, as `af2/main.mm` writes it.
- **`f65a86b`, `core/model.cpp`:** `cf-fetch rfd4p` writes the published layout (`manifest.json` plus `shards/*.bin`),
  but `loadBundle` read `<dir>/<file>`. So `cf-rfd4p --job` with no bundle named featurised and then died with "cannot
  read .../encoder_shard_000.bin". A file missing beside the manifest is now looked for in `shards/`, so every bundle
  that loaded before is read as it was.
- **`f613e28`, `rfd4p/trunk.mm` (predates the split):**
  - The fused triangle projection and gate hands `gemmTriGate` a *quartered* weight. Only the tensor path reads that
    layout, and `gemmTriGate` dies on it elsewhere ("a quartered weight off the matrix units").
  - The guard never asked `triQuartersApply`, so **every design on an M2 died at its first triangle**.
  - Off the matrix units the port now takes the two-step form, which is that change's own control arm. On an M5
    nothing changes.

Then:
- `cpp/featurise/fetch-weights rfd4p`: 449 MB in 22 s.
- `./cf-rfd4p --job=cpp/rfd4p/featurise/gate-flat.json --out=... --seed=1` with no bundle named: it found the fetched
  bundle and wrote 63 residues, 524 atoms.
- **`rfd4p/gate.py --write` then `rfd4p/gate.py`: "rfd4p gate: ok"** - every case repeats. Chains, `designs=3`,
  unindexed and the 23 refusals pass too. The baseline is `rfd4p/gate-baseline.m2.json` (`ca4ca98`).
