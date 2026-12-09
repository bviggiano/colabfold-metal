# OpenDDE-v2 and int8 ESMFold2.1 on Metal (2026-12-09)

Written on the A100 box, which cannot build Metal. Everything on branch `opendde-v2` (306dd74 and this note) is
**unbuilt**: the Mac is the first machine to compile and fold it. Do not merge it into `main`; the A100 side does that
once the log at the bottom says it passed.

## Why

LocalFold's page and `pip install localfold` (0.1.3, on PyPI) now offer **OpenDDE-v2** and **Chai-1** on a native
backend, and **ESMFold2.1** downloads as int8. On a Mac the Metal wheel's fetcher (cpp/ at 1cdee92) knew none of the
new names: a reader picking OpenDDE-v2 got `fetching opendde_v2 failed: no model opendde_v2`. LocalFold's server now
offers a model only when the install's fetcher lists it (LocalFold 9661a655), so the page stops offering it - this
branch is what makes the Mac able to fold it instead.

## What changed

- **cpp/ 1cdee92 -> 0356327** (colabfold-cpp). This is the move colabfold-cuda made for OpenDDE-v2 **with no change to
  its port code** (its 104226c touched cpp/ and the gate only):
  - OpenDDE-v2 is a *variant* of OpenDDE in one dialect table (`featurise/dialect.h`, `dialects.inc` - a convention a
    row, a family a column - and `variants.h`): its own weights (af3-any-model 73fab36, `opendde/opendde_v2.int8`,
    1,021 M parameters: pair and single 512, triangle heads 16) and OpenDDE 2.0.0's featurisation (no template
    anywhere -> every empty slot GAP; an unknown polymer residue a masked position). The other families' exports are
    byte-identical (9 families x 5 inputs, checked on the A100).
  - ESMFold2.1 (`esmfold2_1`, `esmfold2_1_fast`) fetched as af3-any-model's **int8** blobs: 225 / 181 MB against 868 /
    698 float32. A re-pin that renames a blob now clears every stale `*.bin.zst` (and its `.raw`) in the directory
    first - otherwise a cache holding the float32 file beside the int8 one is refused by `findBlob` ("more than one").
  - Every download gets four attempts (a range of ESM-C 6B's 5.5 GB dropped once on a Colab T4).
- **ef2/main.mm**: `<name>.int8` reads through `<name>`'s walk (the same records, quantised with a scale each, decoded
  on the device as the AF3 lineage's int8 blobs already are). colabfold-cuda's `ef2.cu` fed3bac is the twin.
- **cuda/af3/gate.py, gate-baseline.json** (this repo's copies): the `opendde_v2-6mrr` case, with the A100's numbers
  as its reference.

Checked before writing this: `af3/*.mm` tests no family by name (every convention comes from the walk's
`trunk.dialect.*` lines, as on CUDA), and OPENDDE-PARITY.md's two Metal changes - the structural bias in every
diffusion block and the dialect's msaDepth - are already in (abac309), so OpenDDE-v2 inherits them.

## What to run

```
git fetch && git checkout opendde-v2 && git submodule update --init cpp
bash build.sh featurise af3 ef2
python3 af3/gate.py --only=opendde_v2        # the new case: fetches ~1 GB of weights the first time
python3 af3/gate.py --only=opendde_v2 --write   # ...then record this chip's baseline
python3 af3/gate.py                          # every other case must be unmoved against this chip's baseline
python3 ef2/gate.py                          # ESMFold2; the 2.1 pair are fetched as int8 now
```

Then the website path, from a LocalFold checkout of `main` with `metal/` on this branch (its server reads the
fetcher's model list, so OpenDDE-v2 appears on the page only with this build):

```
cd metal && git fetch && git checkout opendde-v2 && git submodule update --init cpp
bash build.sh featurise af3 af2 ef2 bioemu2 && cd ..
python3 tools/check-native-worker.py --offline --no-af3    # worker cases, then the page (Chrome)
```

## What the A100 measured (the reference, not the bar)

| case | A100 (CUDA) |
|---|---|
| af3/gate.py `opendde_v2-6mrr` | 1.869 A, pLDDT 86.87, pTM 0.8316 |
| check-native-worker `opendde_v2 6mrr` | 0.682 A (bar 2.0), pLDDT 87.6 |
| check-native-worker `opendde_v2 6mrr + GOL + SEP3` | 1.516 A (bar 2.5), 83 tokens |
| check-native-worker `esmfold2.1-fast ... 6mrr` (int8) | 0.900 A (bar 2.5) - float32 0.913 |
| check-native-worker `esmfold2.1 ... single sequence` (int8) | 1.624 A (bar 2.5) |
| page: `opendde_v2`, `chai1` folded from the model row | 1.5 s, 1.3 s click to result, streamed |

int8 against float32 for ESMFold2.1 on the A100: within 0.045 A and 0.2 pLDDT on 6MRR and 5CAJ, both models.
A fold does not reproduce to the digit across GPUs; a Mac number within the gate's bars and near these is a pass.

## Worth watching

- **Memory.** OpenDDE-v2's pair is 512 wide (OpenDDE's 384, AF3's 128): the trunk's pair tensors are 4x AF3's per
  token pair. On a 16 GB Mac its longest input is well below OpenDDE's; the fit check should refuse, not crash.
- **The int8 cache move.** A Mac that already holds `af3am-esmfold2_1/esmfold2_1.bin.zst` (float32) should see the
  fetcher clear it and fetch `esmfold2_1.int8.bin.zst`, then fold - the first ef2.1 fold after the update.

## Log

### 2026-12-08, Apple M2, 16 GB (macOS 13, the Mac's first build of this branch)

**Build.** `bash build.sh featurise af3 ef2` (then `af2 bioemu2`) compiled 306dd74 with cpp/ at 0356327 unchanged -
no fix was needed anywhere.

**`python3 af3/gate.py --only=opendde_v2`** - folds. Weights fetched on the first run (`opendde_v2.int8.bin.zst`,
749 MB).

| case | M2 (Metal) | A100 (CUDA) |
|---|---|---|
| `opendde_v2-6mrr` | 0.944 A, pLDDT 87.88, pTM 0.8452, 15.4 s | 1.869 A, 86.87, 0.8316 |

Recorded with `--write` in `af3/gate-baseline.m2.json` (the one file this commit changes besides this note). A second
run reproduced it to the digit.

**`python3 af3/gate.py`** (all) - every case that can run here holds this chip's baseline: protenix2, boltz2,
intellifold2, rosettafold3, openbind0, opendde, opendde_v2, mol1, boltz2-5caj-template, chai1-6mrr and
chai1-6mrr-gol-sep3. So the cpp/ move (one dialect table) changed no other family's fold on Metal either. The nine
`af3-*` cases FAILED as they always do on this Mac - `model-af3-int5 holds no *.bin.zst and no manifest.json`:
AlphaFold 3's weights are not on this machine (its terms were not accepted here), so those are not run, not broken.

**`python3 ef2/gate.py`** - all eight fold cases `ok` against the M2 baseline, and the served arm bit-identical
(rms 0.0000 A on all nine served folds). 🔴 This gate folds `ef2-fast-600m` only: it does not touch ESMFold2.1, so it
says nothing about the int8 blobs or `ef2/main.mm`'s `.int8` read. That is covered by the worker run below.

**`python3 tools/check-native-worker.py --offline --no-af3`** - from a LocalFold worktree of `main` (016bebd4) with
`metal/` pointing at this checkout. First run: every case passed but one, and the page arm folded all eight models
from the model row. After the fix below, `--only=opendde --no-page` is `native worker: ok`.

| case | M2 (Metal) | A100 (CUDA) |
|---|---|---|
| `opendde_v2 6mrr` | 1.434 A (bar 2.0), pLDDT 88.2 | 0.682 A, 87.6 |
| `opendde_v2 6mrr + GOL + SEP3` | **FAILED**, then 1.589 A (bar 2.5), 83 tokens, pLDDT 89.4 | 1.516 A |
| `esmfold2.1 released 6mrr, single sequence` (int8) | 1.868 A (bar 2.5), pLDDT 76.4 | 1.624 A |
| `chai1 6mrr` / `5caj templated` / `6mrr + GOL + SEP3` | 1.806 / 1.888 / 1.698 A | - |
| page: `opendde_v2`, `chai1`, `ef2.1-fast` from the model row | 14.8 s, 10.9 s, 31.8 s click to result, streamed | 1.5 s, 1.3 s |

(There is no `esmfold2.1-fast ... 6mrr` worker case in LocalFold 016bebd4's list on a Mac; ef2.1-fast folded through
the page arm, pLDDT 81.7.)

🔴 **THE ONE FAILURE WAS A METAL BUG, OLDER THAN THIS BRANCH, AND IT IS FIXED HERE (`core/model.cpp`, `core/model.h`).**
`opendde_v2 6mrr + GOL + SEP3` died with `batch.bondMatrix is in two places` - through the worker only; the same job
folds standalone (`./cf-af3 --model=opendde_v2 --sequence=... --ligands=GOL --modify=SEP@3`: pLDDT 90.45). The
featuriser's index is clean (no name twice). The cause is `Model::swapPrefix`, which puts OpenDDE's structural batch
(`sbatch.*`) in place of `batch.*` and back: an entry with no `batch.` twin was MOVED, and the call that swaps back
found no `sbatch.` entry to return it to. A plain protein has `sbatch.bondMatrix` and no `batch.bondMatrix` (no bond),
so after its fold the table held a `batch.bondMatrix` the job's index never named - `unloadInput` left it there,
pointing into a released buffer - and the resident server's NEXT job, the first with a bond, collided with it. Plain
OpenDDE has the same path; no gate reached it because no served OpenDDE job with a bond followed one without. CUDA
passes this case, so its twin of the swap does not share it. `swapPrefix` now remembers what it moved and puts it back
on the next call. After the fix: `af3/gate.py` `opendde-6mrr` and `opendde_v2-6mrr` both `ok` to the digit (1.554 /
89.60 and 0.944 / 87.88), and the three OpenDDE worker cases pass on one server in order. The full AF3 gate was NOT
re-run after the fix - only OpenDDE's structural path calls `swapPrefix`.

**The int8 cache move** - worked as the note describes. Before: `af3am-esmfold2_1/esmfold2_1.bin.zst` (868 MB,
float32) and its `.raw`. After the first ef2.1 job: both gone, `esmfold2_1.int8.bin.zst` (225 MB) in their place, and
the fold ran (1.868 A). `af3am-esmfold2_1_fast` was fetched fresh as int8 (181 MB). So `ef2/main.mm`'s `.int8` read
works on Metal for both models.

**Memory** (`--mem`; this Mac keeps 11.45 GB resident). The fit check refuses, it does not crash:

| input | estimate | measured peak | |
|---|---:|---:|---|
| 6MRR, 68 residues | - | 3.07 GB | folds (trunk 11.9 s, diffusion 6.6 s at 200 steps) |
| 5CAJ chain A, 261 residues, single sequence | 5.35 GB | 4.75 GB | folds (trunk 143.6 s, diffusion 26.6 s, total 185 s) |
| 783 residues (3 x 261) | 31.8 GB | - | refused: "needs about 31.8 GB ... past the 11.5 GB this Mac's GPU can keep resident" |
| 1,566 residues | 121.0 GB | - | refused the same way |

So on a 16 GB Mac OpenDDE-v2's longest input is somewhere between 261 and 783 residues (by the estimate's growth,
about 400); the exact line was not searched. The estimate at 261 is 13% above the measured peak.

**State.** This commit: the `swapPrefix` fix and this log. `cf-af3` here is built with the fix. Not merged into `main`.

