# Handoff: template fixes on `fix/template-chains` (2026-12-09)

This branch (`dee103a`) is **not built**: it was written on the A100 box, which has no Mac. Build it, gate it, and
merge it to `main` only if the gates pass. Do not push to `main` without the user.

## What changed

1. `cpp` at `cd05bd7` (colabfold-cpp `main`). The featuriser now:
   - Reads a template chain's whole sequence for the `alphafold3` family only (`_entity_poly_seq`). An aligned residue
     with no coordinates keeps its restype, with no atoms.
   - Gives zeros (not GAP) to a chain that a template does not cover, for the `alphafold3` family only.
   - Exports `template.<k>.coverageMask2d` for chai-1: covered_i × covered_j, with no chain term.
   It was checked against the references on CPU: AF3's `template_aatype` equals af3-any-model's batch, and chai-1's
   mask equals chai-lab 0.6.1's own.
2. `af3/trunk.mm`: chai-1 masks each template's stack output by `coverageMask2d` when the export has it. An export from
   before the change falls back to the pseudo-beta mask. The twin is colabfold-cuda `d136a12`, `af3/src/trunk.cuh`.

## What to run

- `python3 af3/gate.py`. It must pass at the existing baselines. On the GH200's CUDA build, every AF3 and Boltz-2 case
  stayed within its baseline. The kitchen sink moved 83.77 → 83.98 pLDDT, within tolerance, because that job carries
  templates.
- A chai-1 fold of a two-chain job with a template on each chain. The one used is in colabfold-cuda's PR #5 thread:
  1BRS A + D with their own chains, made by gemmi from RCSB 1BRS. It must fold without error. On the GH200 it gave
  pLDDT 95.94, ipTM 0.948.

When it passes, merge to `main` and bump LocalFold's `metal` pointer. LocalFold stays at `e186c86` until then.
