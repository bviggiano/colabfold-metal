# OpenDDE parity: what metal/af3 still needs (2026-12-05)

colabfold-cuda fa82b6e and LocalFold 6e2220c6 held OpenDDE seam by seam against **genuine OpenDDE** (torch, fp32,
CASP17 30zr, genuine's own features, `ref_pos` and MSA rows) and fixed four defects. The featuriser half is shared
and arrives with this repository's cpp/ pin (colabfold-cpp 8d2e783). Two changes are this port's to make; neither
was built or run here (no Mac on the A100 box).

## 1. The structural-token attention bias in the diffusion transformer (needed)

The expander's per-pair bias (`structural.mm`, `s.bias`, `[i][j]`) is read by the refiner and the confidence head
only. Genuine OpenDDE's `DiffusionTransformer` also adds it to **every head's pair logits in every one of the 24
diffusion blocks** (`extra_attn_bias`; af3-any-model's `extra_pair_bias`). On CUDA it is `DIFF_EXTRA_BIAS` in
`af3/src/diffusion.cuh`: added after each block's logits are laid out, f32 as is, and in the f16 flash form
multiplied by log2(e) like the logits it joins. Without it the denoiser's last-steps correction is **17% off**
genuine's; with it **0.27%**.

## 2. The trunk's MSA rows a pass from the dialect's msaDepth (needed - OpenDDE, Boltz-2)

Update (colabfold-cpp dafdf1e): Boltz-2 reads its whole merged pool, up to 16,384 rows, every pass (`boltz predict`'s
--subsample_msa is a click flag with no default, so it is off), so its msaDepth is 16384 and the same cap below covers
it. IntelliFold-2 is NOT one of these: its MSA embedder draws a random 1,024 rows a pass (randperm[:msa_depth], 1024),
which is AF3's default draw. And AlphaFold 3, RoseTTAFold3 and OpenBind-0 now turn and move every reference conformer
in the shared featuriser (translateConformers 2) - nothing for metal/af3 to do there.

### OpenDDE reads 1,280 MSA rows a pass

Its `msa_depth` is 1,280 (`opendde/config/data.py`), not AF3's 1,024. The dialect now carries `msaDepth` (1280 for
opendde only) and the featuriser writes `batch.numMsa` 1280. `af3/main.mm` caps with `min(pool, o.msaCap, numMsa)`
where `o.msaCap` is 1024, so it silently keeps 1,024: take `trunk.dialect.msaDepth` as the cap where the input has
it (CUDA: `af3.cu`, `msaCap = M.has("trunk.dialect.msaDepth") ? ... : 1024`, reset per input).

## Not needed here

- **CUDA's graph-replay MSA bug**: `embed()` advanced `t.pass` on the host and a replayed recycle graph runs no host
  code, so from the second replay every pass re-drew the captured pass's rows. `main.mm` runs every pass eagerly, so
  `t.pass` advances. If recycle passes are ever replayed (indirect command buffers or similar), set `t.pass` from the
  loop before `drawMsa`.
- **Conformer rotation** (opendde, protenix2, mol1: each centred conformer turned by a uniform random rotation before
  its U(-1, 1) shift, as Protenix's `random_transform`) is in the shared featuriser.

## What it measured (CUDA, A100)

30zr, 20 seeds x 5 samples, the main ligand within 2 A: 36% before -> 60% shipped (int8, fast path); 69% at fp32
`--exact` with genuine's sampler, against genuine's 78% given the same MSA draws (seed-level CIs overlap). On
identical draws the fp32 trunk agrees with genuine to 1e-6 through all ten passes.

Gate after the change: `metal/af3/gate.py --only=opendde` - 6MRR moved 0.817 -> 0.818 A on CUDA (a protein: the
bias mostly separates ligand atoms and residue sub-tokens), so expect a small move and a re-recorded baseline.
