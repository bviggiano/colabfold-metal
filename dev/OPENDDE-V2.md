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

(the Mac's results go here: chip, each command's outcome and numbers, anything that failed and why)
