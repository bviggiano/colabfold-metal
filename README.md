# colabfold-metal

Protein structure prediction on a Mac's own GPU: AlphaFold 2, AlphaFold 3 and the models built on it, ESMFold2,
BioEmu2 and RFD4-Proteina, written natively for Metal on Apple silicon. Each model is one command at the top of
the checkout (`./cf-af3`, `./cf-af2`, `./cf-ef2`, ...). You give it a sequence or an AlphaFold 3 job file and it
writes a structure with its confidence scores. It downloads the weights the first time and featurises the input in
the same process. Nothing else needs installing: no Python, no Node, no PyTorch or JAX.

These are the Apple backends of [LocalFold](https://github.com/sokrypton/localfold): its local server runs LocalFold's
page on your Mac and folds through them. This repository also stands alone. It is the Apple twin of
[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda): the same models, inputs, weights and outputs, with
the arithmetic chosen for Apple's GPUs rather than translated from CUDA.

## What is here

| Command | What it runs | Source |
|---|---|---|
| `./cf-af3` | AlphaFold 3 and eight models built on it: Boltz-2, Chai-1 (with its ESM2 3B), Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0, Mol-1 | `af3/` |
| `./cf-af2` | AlphaFold 2: the five monomer models and the five multimer models | `af2/` |
| `./cf-ef2` | ESMFold2: a fold from the sequence alone, no alignment | `ef2/` |
| `./cf-bioemu2` | BioEmu2: an ensemble of structures rather than one | `bioemu2/` |
| `./cf-rfd4p` | RFD4-Proteina, a design model | `rfd4p/` |
| `./cf-bench`, `./cf-selftest` | The GEMM speed gate's benchmark, and the core's own tests | `bench/`, `selftest/` |
| | What every port is written against: the device, memory, the GEMM and flash attention on Apple's 8 x 8 matrix units, the weight decoders | `core/` |
| | The featurisers (a job JSON in, each port's input out), the weight fetcher, and host C++ shared with colabfold-cuda | `cpp/` |

The commands are built into the top of the checkout. Each folder holds a port's source and its gate (`gate.py`).
[`docs/METAL.md`](docs/METAL.md) is the full record: the layout, the gates, how fast, memory, and the traps that each
cost time.

## What you need

- A Mac with Apple silicon (M1 or newer) and macOS 13 or later.
- The Xcode Command Line Tools (`xcode-select --install`), which provide `clang` and Python 3. Python is used while
  building and to run the gates.
- `curl`, which macOS has.

## Install

```
git clone https://github.com/sokrypton/colabfold-metal
cd colabfold-metal
bash build.sh featurise af3 af2 ef2     # the featurisers, ./cf-af3, ./cf-af2 and ./cf-ef2
bash build.sh bioemu2 rfd4p             # any others, by name: ./cf-bioemu2, ./cf-rfd4p
```

The kernels are Metal source compiled when a binary first runs. The ones a run used are listed in
`~/.cache/localfold/metal/` and compiled up front, in parallel, the next time.

## Your first fold

```
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
./cf-af3 --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE \
         --model=boltz2 --out=6mrr.pdb
./cf-ef2 --sequence=GWSTELEKHREEL... --out=6mrr-ef2.pdb
```

The binaries take the same flags as colabfold-cuda's (`--help` lists them) and write the same files: the structure,
and AlphaFold 3's confidence files (pLDDT, PAE, PDE, pTM and ipTM, and the ranking score). Many AF3 folds: `./cf-af3 --batch=<file>`
folds every line (`<out.pdb> <input flags>`) in one process, and `./cf-af3 --serve=<dir>` keeps a model loaded for
each `./cf-af3 --server=<dir> --job=...` to fold warm.

`--search` sends the protein chains to the ColabFold MMseqs2 server (api.colabfold.com) for their alignments;
`--msa-server=<url>` names another. No environment variable is read: every setting is a flag.

## Weights and their terms

A model's weights download the first time it is used, into `~/.cache/localfold`, or into `--weights-dir=<dir>`.
They come from the bundles LocalFold publishes and from
[af3-any-model](https://huggingface.co/sokrypton/af3-any-model).

**The weights are not this repository's, and each carries its authors' licence.** Check it before any use beyond
research:

- **AlphaFold 3** is Google DeepMind's, for academic non-commercial use only. The first download asks you to accept
  the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md);
  `--accept-model-terms=alphafold3` accepts them without the prompt.
- **AlphaFold 2** is under DeepMind's
  [CC BY 4.0 parameters licence](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE).
- **RFD4-Proteina**'s weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the Institute for Protein Design, University of
  Washington; released by NVIDIA).

## Is it right? The gates

The gates fold colabfold-cuda's own cases (a copy of those gates is in `cuda/`), score them against the crystal
structures in `fixtures/`, and hold each to this Mac's own baseline. The A100's result is printed beside every case.

```
python3 af3/gate.py       # nine models, a ligand and a phosphoserine, DNA, templates, a glycan
python3 af2/gate.py
python3 ef2/gate.py
python3 rfd4p/gate.py     # forty RFD4-Proteina jobs from the published int8 bundle (the same file as colabfold-cuda's)
python3 bench/gate.py     # the GEMM's speed, this chip's own times
```

A baseline is one chip's. A chip with none of its own is held to its generation's, else the M2's. `--write`
records one, and `--tmp=<dir>` puts a gate's folds somewhere other than `/tmp`.

## How it fits with LocalFold and colabfold-cuda

- **LocalFold** carries this repository as its `metal/` submodule. On a Mac, its server and worker fold through these
  binaries and this repository's featurisers.
- **colabfold-cuda** is the same set of ports for NVIDIA. `cpp/` is the same files, byte for byte, in both
  repositories, so a change to the featuriser merges from one to the other.
- **The JavaScript references stay in LocalFold.** LocalFold's JavaScript featuriser is the reference the native
  featurisers are held to, and the RFD4-Proteina gate lives there with it, so this repository has no JavaScript.

## Credits and licence

The code is [Beerware](LICENSE). It grew inside LocalFold, so its history and its authors are LocalFold's.

The models are their authors'. For the method, cite the original publications, starting with AlphaFold:

> Jumper J, et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589 (2021).
