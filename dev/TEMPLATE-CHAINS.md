# Handoff: bring Metal up to colabfold-cpp d33930c (updated 2026-12-09, evening)

Branch `fix/template-chains`. It is **not built**: it was written on the A100 box, which has no Mac. Build it, fix what
the new `cpp` breaks, gate it, and merge it to `main` only if the gates pass. Do not push to `main` without the user.

## 1. Move `cpp` to d33930c

The branch pins `cpp` at `cd05bd7`. colabfold-cpp `main` is now `d33930c`. colabfold-cuda `main` (153bbfe) already
points there; use it as the working reference for every change below.

What d33930c brings, oldest first:

- **cd05bd7: AF3's multi-chain template rules** (the `alphafold3` family only).
  - An untemplated chain gets aatype 0, not GAP.
  - An aligned residue without coordinates keeps its restype, read from `_entity_poly_seq`.
  - Chai-1 gets `coverageMask2d`.
  - Metal's `af3/trunk.mm` already reads `coverageMask2d` (dee103a on this branch).
- **9088665: output folders are made before any fold** (`outputFolder()` in `featurise/standalone.h`), and `writeCif`
  throws on a failed open instead of crashing. This is colabfold-cuda#6.
- **8a55b12: the verified parts of Kieran Didi's colabfold-cpp #2 and #1.**
  - **Featuriser changes** (they reach Metal through `model.bin`, with no code needed):
    - Protenix-2, Mol-1 and OpenDDE: per-chain template padding and Protenix's 32-class order.
    - An atomised residue's tokens share its template row, for AF3 and the Protenix lineage.
    - RF3: template noise sqrt(2)·1e-5, and atom centres for atomised template residues.
    - AF3: a query-only heteromer gets 1 MSA row.
    - The alignment-query check.
    - Chai-1's template count is the number of slots with atoms.
  - **Output changes:**
    - `writeCif` moved from `af3/src/scores.cuh` into a new `structure.h`, with a new signature
      `writeCif(path, x, bfactors, atoms, links)`.
    - `_struct_conn` from template.pdb's LINK records.
    - `label_seq_id` is the position in the chain and `auth_seq_id` the authored number (the new opt-in
      `residueNumbering`).
    - `batch.outputAsymId` is added to `model.bin`.
- **d33930c: a template atom at occupancy 0 is kept, as AF3 keeps it** (colabfold-cpp#3).

## 2. Changes Metal needs in its own code

colabfold-cuda's versions are the guide: cf6c1f1 and 48ba16d.

1. **Build errors from the new `cpp`.** Anything Metal calls from `af3/src/scores.cuh` or the old
   `writeCif(path, x, bfactors)` must follow it into `structure.h`. Compare with colabfold-cuda
   `af3/src/sampler.cuh` / `af3.cu`.
2. **A failed write must end the job with its message, not crash.**
   - `writeCif` (and `pdbLinks`) now throw `std::runtime_error`.
   - Wrap both `writeStructure` calls in `af3/main.mm` (lines ~341 and ~368; the first runs per sample) in
     try/catch: print `Error: <what>` and end the job through Metal's equivalent of `lfExit`, so a served job still
     writes its `.done`.
   - Give `ef2/output.mm`'s three `fopen`s (and `rfd4p/output.mm:212`) a check that names the path and its reason.
     colabfold-cuda's `openOut` in `af3/src/common.cuh` is the model.
3. **Optional, can be a later step.** colabfold-cuda also writes mmCIF for AF2, ESMFold2 and BioEmu2 (Kieran's #4
   C++: `af2/src/af2.cu`, `ef2/src/sampler.cuh`, `bioemu2/src/bioemu2.cu`). That is a new feature, not a fix.

## 3. What to run

- **`python3 af3/gate.py`, with expected moves.** The template rules move templated jobs. On the A100 the
  kitchen-sink job went from pLDDT 84.04 to 84.86. That move came from cd05bd7, and a build from just before cd05bd7
  reproduced the old value. Re-record a moved baseline only after showing the same thing on the Mac: run the build
  before the `cpp` move on that job, then the one after. Say so in the commit.
- **The other gates:** `af2/gate.py`, `ef2/gate.py`, `bioemu2/gate.py`.
- **A Chai-1 fold of a two-chain job with a template on each chain.** Use 1BRS A + D (as in colabfold-cuda#5). It must
  fold. On the GH200 it gave pLDDT 95.94 and ipTM 0.948.
- **The writer fix.** `--out=newdir/sub/x.cif` must create the folder. An output path whose folder is a file must be
  refused before folding. A sample file that can't be written (make it a directory) must end the job with the path.

When everything passes, merge to `main` and bump LocalFold's `metal` pointer. LocalFold stays at `e186c86` until then.

## Commit identity

Commit as `sokrypton <so3@mit.edu>`. Credit reporters with their Co-Authored-By lines, as colabfold-cuda's commits do:

- Kieran Didi `<58345129+kierandidi@users.noreply.github.com>`;
- Dominik Handler `<12491961+dominik-handler@users.noreply.github.com>`;
- Akito Shima `<86416929+asuq@users.noreply.github.com>`.

## Log

### 2026-12-09, Apple M2, 16 GB (macOS 13)

**Built and gated; not merged to `main`.** `cpp` moved to d33930c; `bash build.sh featurise af3 af2 ef2 bioemu2 rfd4p` builds.

- **The one build error** was `scores.cuh` asking `M.has("batch.outputAsymId")` of `af3/output.mm`'s host shim, which had
  no `has`. The shim gained one (`mt::M.has`). Nothing else Metal calls moved: `writeStructure` still goes through
  `scores.cuh`, which now includes `structure.h` itself.
- **Write failures.** Metal's `die` already does what `lfExit` does: it writes a served job's `.done` before `_exit`.
  - `mt::openOut(path, mode)` in `core/` opens the file or dies with `cannot write <path>: <reason>`. It replaces every
    unchecked output `fopen` in `af3/output.mm` (PDB and both confidence files), `af3/main.mm` (ranking CSV),
    `ef2/output.mm` (all three) and `rfd4p/output.mm:212`.
  - Both `writeStructure` calls in `af3/main.mm` are wrapped. A `writeCif` throw dies with its message.
  - The message reads `localfold-metal: <what>` (Metal's prefix), not CUDA's `Error: <what>`.
- **AF3 gate:** every case this Mac can run holds its M2 baseline to the digit. That covers the seven models plus
  opendde_v2 and mol1 on 6MRR, `boltz2-5caj-template`, `chai1-6mrr` and `chai1-6mrr-gol-sep3`.
  - The nine `af3-*` cases (kitchen sink and `af3-1brs-template` among them) are not run, because AlphaFold 3's terms
    are not accepted here.
  - So the kitchen-sink move (84.04 -> 84.86) is **not reproduced on the Mac**, and no baseline was re-recorded.
  - Nothing else moved, so no `--write`.
- **AF2 gate:** all seven cases and both served arms pass. **ESMFold2 gate:** all eight cases and the served arm pass.
  **BioEmu2:** Metal has no `bioemu2/gate.py`, so nothing was run.
- **Chai-1, 1BRS A + D, the crystal as a template on each chain:** it folds.

  | run | pLDDT | pTM | ipTM | complex CA RMSD |
  |---|---:|---:|---:|---:|
  | with templates | 93.92 | 0.9436 | 0.9278 | 0.816 A |
  | no template | 93.80 | 0.9394 | 0.9226 | 0.807 A |
  | previous build (cpp 0356327), with templates | 93.92 | 0.9436 | 0.9278 | — |

  Both templates are 108/108 and 87/87 residues. Coverage is full, so the new mask is all ones and the old and new
  builds agree. Chai-1 folds 1BRS from its sequence alone, so this target cannot show the template's effect.
- **Writer checks:**
  - `--out=newdir/sub/x.cif` creates both folders and writes the mmCIF and its confidence files.
  - `--out=afile/x.cif`, where `afile` is a file, is refused before the weights load:
    `Error: cannot create afile, the folder of afile/x.cif`.
  - A sample path that is a directory (`--samples=2`, `y_sample1.cif` made a directory) ends the job with exit 1:
    `cannot write s/y_sample1.cif: Is a directory`. A `.pdb` output and `cf-ef2` behave the same way.
  - The served `.done` is `die`'s existing path. It was not exercised separately here.
- **Not done:** mmCIF output for AF2, ESMFold2 and BioEmu2 (section 2.3, optional).
- **Left to the user:** merging to `main` and bumping LocalFold's `metal` pointer, since pushing LocalFold `main`
  deploys.
