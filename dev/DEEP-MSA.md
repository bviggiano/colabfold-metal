# Deep alignments on Metal: the row-blocked MSA path (handoff, 2026-12-03)

Written on the A100 box, **never built or run on a Mac**. The Mac agent checks it, fixes what does not compile or does
not match, and writes the results into the log at the end. Nothing here is a default anywhere until that is done.

## Why

Three of the AF3-lineage models read far more than AlphaFold 3's 1,024 MSA rows a pass:

| Model | Rows a pass |
|---|---|
| Protenix-2, Mol-1 (`msaNativeSample`) | a random count between 1 and the whole pool (up to 16,383) |
| Chai-1 (`chaiMsaFeatures`) | its whole alignment, up to 16,384 rows (`cpp/featurise/chai_pool.h`) |

On CUDA, a Mol-1 server on a GH200 ran out of memory on a job of 1,409 tokens and 14,025 rows, then hung for two hours.
colabfold-cuda fixed this in four commits:
- `354b8e6`: a fatal error writes the job's `.done` and calls `_exit`.
- `cd5a37e` and `7b2ecd5`: every MSA-side memory choice is made against the most rows a pass reads, and the MSA
  modules run a block of rows at a time.
- `45954bd`: a served job folds exactly as it folds cold.

Metal had the same exposure in a different form. It holds every MSA buffer whole, its fit check counted at most 1,024
rows, and so a deep job passed the check and then paged or crashed.

## What changed on Metal

**`8f53f4e`**
- `core/core.mm` `die()`: writes the served job's `.done` (`SERVE_DONE_PATH`, set by `core/host.cpp` `serveJobs`),
  then calls `_exit(1)` instead of `std::exit(1)`.
- `af3/main.mm`, the fit check: counts the rows the trunk reads, by `makeTrunk`'s rules. Protenix's count reads the
  whole pool; Chai-1 reads up to 16,384 rows.

**This commit: the row-blocked MSA path (`af3/trunk.mm`)**
- **Who takes it.** `Trunk::msaBlocked` is set when `Smax > 1024`, so only those three models with a deep alignment.
  It is decided by the shape alone, never by free memory, so a served fold takes the cold fold's path.
- **Block size.** `msaBlockRows` is the number of MSA rows that keeps about 64M elements of the widest per-row tensor.
- **Fold equivalence.** Every fold of 1,024 rows or fewer runs exactly as before. The blocked path has to fold as the
  whole path would, to within half-precision noise. It cannot be byte-identical, because a LayerNorm taken by `ln()`
  instead of a fused emission rounds differently.
- **`outerProductMean`.**
  - Blocked: the LayerNorm and the left/right projections run a block of rows at a time, into whole L and R. The
    contraction needs every row of those.
  - The dual-norm emission is skipped.
- **`msaAttentionBlocked`** (new).
  - The pair LayerNorm, the logits and the weights are computed once.
  - Then, per block: LayerNorm → values → `af3_msa_v_heads[8]` → the averaging GEMM (`out = sc·d`) → gate →
    `af3_msa_from_heads[8]` → the output projection added into the block's MSA rows.
  - Chai-1's parallel transition runs on each block after that block's LayerNorm, as the whole form runs it after the
    whole MSA's.
  - It uses the untiled `v_heads8` / `from_heads8` kernels, not the `_tiled` ones.
- **`groupedOuterProduct`** (Chai-1): its float LayerNorm and projections run in blocks into whole L and R.
- **`msaBlock`.** When blocked, no MSA-sized norm is emitted across modules: OPM → attention, attention → transition,
  transition → the next block. Pair-sized emissions stay as they are, including Chai-1's `__xhat__` and the triangle's
  left norm.
- **The fit check's MSA factor when blocked.** It is counted, not measured: `1.3 + O/Cm`, and `1.3 + 4·O/Cm` for Chai-1's
  grouped product. Per byte of the f32 MSA, that is the MSA itself, plus L and R held whole, plus 0.3 for the blocks.
  The whole path's factor is 3.2.

## What to check on the Mac, in order

1. **Build.** Run `bash build.sh af3`. Fix compile errors; it was written blind. Likely spots:
   - `msaAttentionBlocked`'s use of `MsaVHeadsArgs` and `MsaFromHeadsArgs`, which follow the whole form's field order;
   - the `lin` and `linH` overloads in the blocked loops.
2. **Nothing else moved.** Run `python3 af3/gate.py`, and `af2/gate.py` and `ef2/gate.py` because `die()` changed. Every
   case has to hold its baseline. None of the gate's cases reads more than 1,024 rows, so none takes the blocked path.
3. **The blocked path on a deep alignment** (5CAJ chain A with `fixtures/5caj-a.a3m`, 7,907 rows):

   ```
   SEQ=$(python3 -c "import sys; sys.path.insert(0,'af3'); import gate; print(gate.chain_sequence('fixtures/5caj-crystal.pdb','A'))")
   for m in protenix2 mol1 chai1; do
     ./cf-af3 --model=$m --sequence=$SEQ --a3m=fixtures/5caj-a.a3m --af3-defaults --seeds=101 --samples=1 --mem --out=/tmp/$m.pdb
     python3 af3/score.py /tmp/$m.pdb fixtures/5caj-crystal.pdb A
   done
   ```

   colabfold-cuda's results for this command, at `45954bd` on an A100:

   | Model | rows read | mean pLDDT | pTM | CA RMSD vs crystal |
   |---|---:|---:|---:|---:|
   | protenix2 | 7,842 | 94.99 | 0.9625 | 2.158 Å |
   | mol1 | 7,842 | 92.75 | 0.9566 | 2.099 Å |
   | chai1 | 7,841 | 94.20 | 0.9581 | 2.310 Å |

   Metal will not match these to the digit, since the two backends round differently. It should be within the
   backends' usual agreement: the gates hold Metal to the A100's baselines with a tolerance, so use that. If a model
   is far off (RMSD above ~3 Å, pLDDT down by more than ~2, or NaN), the blocked path is wrong. Bisect it:
   - Make `msaBlocked` false for that run, a local edit only. The whole path fits 5CAJ on any Mac.
   - Then flip one module at a time: the outer product, the attention, the grouped product.
4. **The fit check's blocked factor.** From step 3's `--mem` output, read the fold's peak against its estimate, and
   replace the counted factor in `af3/main.mm` with a measured one, as `AF3_MSA_FACTOR` was measured. A deeper case
   makes the factor easier to read: Mol-1 at 1,456 tokens and 16,383 rows (CASP17 9oeg, in LocalFold's benchmark) is
   what ran out on CUDA.
5. **Speed.** Fold one deep case (protenix2 on step 3's input) both ways, `msaBlocked` forced off by a local edit and
   on, and record both times. If blocking costs much on a Mac whose memory holds the whole path, the rule could
   become "blocked when the whole path's estimate fails the fit check". That rule depends on the input and the
   card, not on the moment, so it is still deterministic.
6. **A served fold matches its cold fold.** Run `--serve`, fold a big job and then step 3's protenix2 job, and compare
   the result to the cold run. It should be the same PDB. Metal decides no path by free memory, but check, because
   CUDA's did (`45954bd`).
7. **A served job that fails ends.** Make a job fail inside a served fold, for example a deep job beyond the Mac's
   working set. Its `.done` should read `1` with the reason in its `.log`, and the server should exit rather than hang.

## Also to check: per-cell species-pairing flags (colabfold-cuda `1a59aba`, mirrored here unbuilt)

`cpp/` now builds Boltz-2's, IntelliFold-2's and RoseTTAFold3's MSAs the way their own code does
(`cpp/featurise/boltz_pool.h`, `rf3_pool.h`), and a Boltz-2 job marks each paired MSA cell with bit 17 of
`batch.msaPacked` (meta `batch.msaPairedBits`). On Metal, `Trunk::msaPairedRows` carries it through
`fillMsaRows`, and `af3_msa_embed` adds column 34 per cell. Without the meta, nothing changes.
1. Build. The likely compile errors are in `MsaEmbedArgs` (new field `pairedCell`, after `isDna`) and the extra
   argument to `unpackMsaRow` / `unpackSlotRow`.
2. `af3/gate.py` must hold its baselines. Its cases are single-chain, so the flag is never set.
3. A Boltz-2 complex with a paired search, such as barnase-barstar with `--network`, against colabfold-cuda's fold
   of the same job. They should agree within the backends' usual tolerance.

## Log

(the Mac agent: what was built, measured and fixed, dated)
