# Cleanup before going public (2026-11-15, from the CUDA side)

Branch `cleanup-before-public`, cut from `main` at 766b4bc. Nothing on it has been built - this was prepared on
Linux, where Metal cannot compile. **Build every port and run every gate before merging**:

```
bash build.sh af3 af2 ef2 bioemu2 rfd4p
python3 af3/gate.py; python3 af2/gate.py; python3 ef2/gate.py; python3 bioemu2/gate.py; python3 rfd4p/gate.py
```

## Done on this branch

- **Twenty unreferenced shader kernels removed** - each name occurs nowhere else in the tree (no host lookup, no
  string building it): `af2_tile_bias`; `af3_add_broadcast`, `af3_centroid`, `af3_euler`, `af3_gather_rows`,
  `af3_grouped_permute` (the `_ln` variant stays), `af3_scale_h`, `af3_scale_positions`, `af3_scatter_rows`;
  `be2_edm_out`; `ef2_ada_combine`, `ef2_bias_softmax`, `ef2_gather_atoms`, `ef2_quantise`, `ef2_silu_mul`,
  `ef2_softmax_seq`; `rfd4p_tri_ab_h`, `rfd4p_tri_gather_h`, `rfd4p_mul_sigmoid_h`, `rfd4p_mul_sigmoid_hh` (the base,
  `_hm` and `_hmb` variants stay). Plus `tmD0` in `af3/frames.h`. Their `*Args` structs are left in place: check
  `AdaCombineArgs`, which `ef2/diffusion.mm` still builds, then remove the ones no kernel takes.
- `cpp/rfd4p/featurise/assign-probe` and `superpose-probe` untracked and ignored: Linux x86-64 binaries that
  `build.sh` rebuilds (colabfold-cuda does the same).
- `build.sh`: the unused `repo` variable.

## Still to do, on a Mac

1. **`cpp/` is not byte-identical to colabfold-cuda's** (this repo's `CLAUDE.md` promises it is). It differs in
   `cpp/featurise/esmfold2_export.h` and `fetch.h` (the ESMFold2 blob convention - the `ef2-blobs` branch carries
   them) and `standalone.cpp` (colabfold-cuda 117de49: `--exact`, below). Merge `ef2-blobs`, then copy
   colabfold-cuda's `cpp/` over this one and `diff -r` the two.
2. **`--exact` across ports.** colabfold-cuda's ports now fold on the fast path by default and take `--exact` for
   the float32 oracle path (`--fast` still accepted; both refused). The shared standalone still hands the fold
   `--fast` unless the command names `--exact`, which then reaches the fold - so a Metal port must accept `--exact`
   (as the float32 path) or refuse it by name. Doing the same default here keeps the two repositories' flags one.
2b. **colabfold-cuda's `cpp/` moved again (its 2026-11-16 knob pass), and two new flags reach every fold.** The
   shared help (`cpp/featurise/standalone.cpp`) now lists `--no-fp8` under PRECISION for every port and `--passes=N`
   under ESMFold2's FOLD; `cpp/af3/src/scores.cuh` lost an `AF3_ACC_OUT` dump. A Metal port must accept `--no-fp8`
   (no FP8 on Apple: a no-op) and metal/ef2 `--passes=N` (the trunk's passes, the checkpoint's recycles + 1 when
   absent), or refuse them by name - not ignore them.
2c. **No environment variables at all (colabfold-cuda, 2026-11-16, later the same day).** cpp/ now takes
   `--accept-model-terms=alphafold3` (fetch.h, was LOCALFOLD_ACCEPT_MODEL_TERMS), `--msa-server=<url>` (search.h, was
   LOCALFOLD_MMSEQS_API) and `--ccd-dir=<dir>` (ccd.h, was LOCALFOLD_CCD_DIR), applied by standalone.h's
   `applyProcessFlags` and accepted by every port (ignored where nothing searches, fetches or reads a component, as
   the environment variables they replace were); the multi-GPU rank handoff is
   in-process (new `cpp/featurise/rank.h`, set by the forked rank, no setenv); the gates take `--tmp=<dir>` (was
   GATE_TMP) and build.sh `--archs=`/`--rpath=`/`--cuda-home=`. Only HOME (the default cache) and
   CUDA_VISIBLE_DEVICES remain. Metal's own getenv reads (item 3) and its gates' GATE_TMP should follow, and its
   ports accept these three flags through the shared front end once cpp/ is synced.
2d. **colabfold-cuda split its READMEs (2026-11-16):** each port's README is the user reference and `dev/<port>.md`
   holds the development log, moved verbatim. Doing the same here keeps the two repositories' docs one shape.
   cpp/featurise/standalone.cpp's help changed with it (mol1 listed, ESMFold2's released models "downloaded the
   first time", AF2's f16 accumulators, BioEmu2's summary file) - comes over with the cpp/ sync.
3. **About 70 environment knobs read with `getenv` that no doc or script names** - the project's rule is no
   `LOCALFOLD_*` knobs or mutable globals. Each wants either its winning arm folded in or a parameter instead:
   `core/core.mm`'s GEMM/attention/norm arms (`LOCALFOLD_GEMM_{BK,FLOAT_ACC,TENSOR,TILE,VEC,WIDE,X_HALF}`,
   `LOCALFOLD_ATTN_{NT,TENSOR,TILE,V2,WIDE}`, `LOCALFOLD_GATED_{DUAL,ROWS}`, `LOCALFOLD_GATE_{HALF_ACC,RES}`,
   `LOCALFOLD_LN_EMIT`, `LOCALFOLD_OPM_{ADD,PERMUTED}`, `LOCALFOLD_TRI_REG`, `LOCALFOLD_LF_GEMM_EXT`), the debug ones
   (`LOCALFOLD_DUP`/`_DUP_N`, `LOCALFOLD_CHECK_ARGS`, `LOCALFOLD_COMMIT_EACH`, `LOCALFOLD_SYNC_EACH`,
   `LOCALFOLD_SYNC_RELEASE`, `LF_GPUBUSY`, `LF_X`, `LOCALFOLD_METAL_{SPECS_NAME,STATS,VERBOSE}`), and per model
   `LOCALFOLD_FOLD_{NORM,TRANSITION}`, `LOCALFOLD_PAIR_BIAS`, `LOCALFOLD_CONF_HALF_PAIR`, `LOCALFOLD_OPM_NORM_ONCE`,
   `LOCALFOLD_RFD4P_{CHURN,PROFILE_STEP,TRACE,TRI_FUSED,X1_CANM}`, `AF2_STARTUP`, `AF3_COND_AHEAD`,
   `AF3_PROFILE_TOP`, `CHAI_SECOND_ORDER`, `BE2_{BATCH_COND,COND_STEPS,COUPLING_SPLIT,CS_STAGED,SPLIT_MARGIN,
   SWIGLU_MAX,SWIGLU_SCALE}`, `EF2_{COND_BATCH,DETERMINISTIC,PASSES,STARTUP}`, `EF2_SAVE_{INJECT,LMZ,MSA,PAIR,ZINIT}`,
   `BENCH_{ATTN_TILE,BETA}`. The sixteen `docs/METAL.md` documents are the ones to keep or turn into flags.
   colabfold-cuda settled the same question (2026-11-16) and went further: every knob AND every testing or
   experiment flag is gone (af3 --no-tc-*, --no-tri-bf16, ef2 --no-fused*, the rehearsal hooks --big, --smem-limit,
   --emulate-cc, --gpu-map, the diagnostics --save-seams, --unread ...). What stays is a user's setting (--exact,
   --no-fp8, --memory=, ef2 --passes=), --mem, --profile/--stages, and the oracle checks the gates drive (--oracle=,
   rfd4p's --gen-oracle/--enc-oracle). Each removed arm's code is deleted, its measurement kept in the README as
   history. Doing the same here keeps the two repositories' flags one set.
4. **Docs that describe the monorepo**: `docs/METAL.md` has ~24 `metal/...` command paths (`bash metal/build.sh`,
   `python3 metal/af3/gate.py` - here `bash build.sh`, `python3 af3/gate.py`), names `LOCALFOLD_WEIGHTS_DIR`, which
   nothing reads, and cites LocalFold docs (`docs/AF3.md`, `docs/BIOEMU2.md`, `docs/M2-TO-M5.md`,
   `docs/M5-HANDOFF.md`, `docs/CUDA-TO-METAL.md`) and `opus-55-opt` commits as if they were here. About 69 source
   and script comments cite `metal/...`, `cuda/featurise` or `python/localfold/worker.py` (build.sh, rfd4p/derive.sh,
   tools/metal-extract-host.py, served.py, the gate docstrings). `fixtures/af3-jobs/README.md` cites LocalFold's
   `test/*.test.js`. The README names neither `LOCALFOLD_ACCEPT_MODEL_TERMS` (the non-interactive AF3 terms switch)
   nor `LOCALFOLD_MMSEQS_API`.
5. **Internal notes in a public tree**: `docs/HANDOFF-SPLIT.md` (agent instructions, "private: needs access",
   `split-native` clone lines) - fold what a reader needs into `docs/METAL.md` and delete it; `CLAUDE.md:7` says the
   tree has not been built on a Mac since the split, which HANDOFF-SPLIT's log contradicts; "another agent" in
   `tools/metal-extract-host.py:12` and `rfd4p/derive.sh:11`.
6. Decisions, not errors: `fixtures/af3-jobs/` - ten of fifteen examples are referenced by nothing (vendored
   Apache-2.0 examples, maybe worth keeping); `fixtures/constraints/{pocket,pocket_contact,contact_ligand,
   af3-any-model-features}.json` are referenced by nothing.
