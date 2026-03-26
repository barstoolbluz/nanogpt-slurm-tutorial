# Training a Language Model on Slurm with Flox

Training ML models on shared Slurm clusters means wrestling with environment
setup before you can train anything. Module systems drift between nodes —
someone loads CUDA 12.4 on login, but the compute node has 12.1. Conda
environments are heavy, conflict-prone, and take forever to solve. Docker on
HPC requires Singularity or Apptainer, plus admin cooperation to configure it.
Every one of these approaches puts a wall between "I have a model" and "it's
training on the cluster."

Flox replaces all of this. One declarative manifest captures your entire ML
runtime — Python, CUDA, PyTorch, tokenizers — and you push it to FloxHub.
Every compute node pulls the exact same environment on demand. No module loads,
no Conda solves, no container runtimes. You write `flox activate -r` in your
job script and the environment is just *there*.

This tutorial walks through training a language model on a Slurm cluster using
[nanoGPT](https://github.com/karpathy/nanoGPT), Andrej Karpathy's minimal
GPT-2 implementation. Two training targets let you validate fast, then scale
up:

1. **Shakespeare** (~10M parameters) — end-to-end in ~10 minutes, good for
   validating the pipeline
2. **GPT-2 124M** on OpenWebText or FineWeb-Edu — real pre-training, hours to
   days depending on your GPU

The entire workflow lives in the
[nanogpt-slurm](https://github.com/yourusername/nanogpt-slurm) repo: a Flox
manifest, a config file, and a set of Slurm job scripts.

## Prerequisites

- A **Slurm cluster** with at least one GPU node
- **[Flox CLI](https://flox.dev)** installed on all nodes (login + compute)
- A **[FloxHub](https://hub.flox.dev)** account

> **What is Flox?** Flox is a virtual-environment manager built on Nix. You
> declare all dependencies — system libraries, Python, CUDA — in a
> `manifest.toml`, and Flox reproduces them identically on any Linux machine.
> FloxHub is its package registry: push an environment once and any machine
> pulls it on demand via `flox activate -r user/env`. Think of it as a
> declarative, reproducible alternative to module systems and Conda.

## Setup

Clone the repo, edit one variable, test, push:

```bash
git clone https://github.com/yourusername/nanogpt-slurm.git
cd nanogpt-slurm
```

Open `config.sh` and set your FloxHub environment path:

```bash
NANOGPT_FLOX_ENV="youruser/nanogpt-slurm"
```

Every job script sources this file, so this is the only thing you configure.

Test locally:

```bash
flox activate -- python3 -c "import torch; print(torch.cuda.is_available())"
```

Push to FloxHub:

```bash
flox auth login
flox push
```

That's it. Compute nodes will pull this environment when jobs start.

## The Flox Manifest

The manifest at `.flox/env/manifest.toml` is the centerpiece. It declares
everything the training environment needs — no setup scripts, no Dockerfiles,
no module loads.

### Packages

```toml
[install]

# Python
python313Full.pkg-path = "python313Full"

# Package management
uv.pkg-path = "uv"

# Compiler toolchain (libstdc++ needed by PyTorch)
gcc.pkg-path = "gcc"
gcc-unwrapped.pkg-path = "gcc-unwrapped"
gcc-unwrapped.priority = 6

# Source control
git.pkg-path = "git"

# CUDA 12.8 (Linux-only, from flox-cuda catalog)
cuda_nvcc.pkg-path = "flox-cuda/cudaPackages_12_8.cuda_nvcc"
cuda_nvcc.systems = ["aarch64-linux", "x86_64-linux"]
cuda_nvcc.priority = 1

cuda_cudart.pkg-path = "flox-cuda/cudaPackages.cuda_cudart"
cuda_cudart.systems = ["aarch64-linux", "x86_64-linux"]
cuda_cudart.priority = 2

cudatoolkit.pkg-path = "flox-cuda/cudaPackages_12_8.cudatoolkit"
cudatoolkit.systems = ["aarch64-linux", "x86_64-linux"]
cudatoolkit.priority = 3

libcublas.pkg-path = "flox-cuda/cudaPackages.libcublas"
libcublas.systems = ["aarch64-linux", "x86_64-linux"]
libcublas.priority = 4
```

The `[install]` section reads like a bill of materials. Python 3.13, the `uv`
package manager (fast pip replacement), GCC for the C++ runtime PyTorch needs,
git for cloning nanoGPT, and CUDA 12.8 from the `flox-cuda` catalog. The
`systems` constraint on the CUDA packages means they only install on Linux —
if you ever activate this manifest on macOS, the CUDA packages are simply
skipped.

The `priority` fields resolve file conflicts between CUDA packages that ship
overlapping files. Lower numbers win. This is a Nix detail that Flox surfaces
cleanly.

### Environment Variables

```toml
[vars]
CUDA_VERSION = "12.8"
PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
```

`PYTORCH_CUDA_ALLOC_CONF` tunes PyTorch's GPU memory allocator to avoid
fragmentation during training — important when you're pushing a GPU's VRAM
limits.

### The Activation Hook

The `[hook]` section runs on every `flox activate`. This is where the manifest
gets interesting — the hook makes the environment self-bootstrapping.

The GPU auto-detection logic is the key piece:

```bash
# Detect GPU and choose the right PyTorch index
local torch_index
if lspci 2>/dev/null | grep -qi nvidia; then
    echo "  NVIDIA GPU detected — installing CUDA PyTorch (cu128)"
    torch_index="https://download.pytorch.org/whl/cu128"
else
    echo "  No NVIDIA GPU detected — installing CPU-only PyTorch"
    torch_index="https://download.pytorch.org/whl/cpu"
fi

uv pip install --python "$venv/bin/python" \
    torch torchvision torchaudio \
    --index-url "$torch_index"
```

This means the *same manifest* works on GPU compute nodes and CPU-only login
nodes. On a GPU node, you get CUDA-enabled PyTorch. On a login node used for
preprocessing, you get CPU-only PyTorch. The environment adapts at activation
time.

The hook also uses an idempotent flag pattern to avoid reinstalling on every
activation:

```bash
if [ -f "$FLOX_ENV_CACHE/.deps_installed" ]; then
    return 0
fi

# ... install everything ...

touch "$FLOX_ENV_CACHE/.deps_installed"
```

First activation creates the venv, installs PyTorch and supporting packages
(tiktoken, datasets, numpy, tqdm, wandb), and clones nanoGPT. Every
subsequent activation skips all of that — the `.deps_installed` flag makes
re-entry near-instant.

### Profile and Options

```toml
[profile]
common = '''
export NANOGPT_DIR="$FLOX_ENV_CACHE/nanoGPT"
'''

[options]
systems = ["aarch64-linux", "x86_64-linux"]
```

The profile exports `NANOGPT_DIR` so every job script can `cd "$NANOGPT_DIR"`
without caring where Flox cached the nanoGPT clone. The `systems` option
constrains the environment to Linux — this is a CUDA training environment,
after all.

## How `flox activate -r` Distributes the Environment

This is the key Flox-on-HPC insight. When you run `flox push`, your manifest
and its resolved packages go to FloxHub. When a job script runs
`flox activate -r youruser/nanogpt-slurm`, the compute node pulls that
environment from FloxHub and activates it locally.

**First activation** on a node takes ~2-5 minutes: Flox pulls the Nix
packages, the hook creates a venv, pip-installs PyTorch, and clones nanoGPT.
**Subsequent activations** are near-instant — packages are cached and the
`.deps_installed` flag skips the pip install.

Compare this with the alternatives:

- **Module systems**: Admin-managed, versions drift between nodes, no
  user-level customization without `module use` hacks
- **Conda**: Heavy tarballs, solver conflicts on complex CUDA + PyTorch
  stacks, `conda-pack` for distribution
- **Docker/Singularity**: Needs an HPC container runtime, images are large,
  GPU passthrough requires configuration

With Flox, you push once and every node gets the same environment. No admin
tickets, no `.sif` files, no `module load cuda/12.8 python/3.13 gcc/14`.

## The Job Script Pattern

Every job script in the repo follows the same structure. Here's the complete
Shakespeare training script:

```bash
#!/bin/bash
#SBATCH --job-name=shakespeare-train
#SBATCH --output=shakespeare-train-%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00

source "$(cd "$(dirname "$0")" && pwd)/../config.sh"

flox activate -r "$NANOGPT_FLOX_ENV" -- bash -c '
set -euo pipefail
cd "$NANOGPT_DIR"

python3 train.py config/train_shakespeare_char.py \
  --device=cuda \
  --compile=True \
  --dtype=bfloat16 \
  --n_layer=6 \
  --n_head=6 \
  --n_embd=384 \
  --block_size=256 \
  --batch_size=64 \
  --max_iters=5000 \
  --lr_decay_iters=5000 \
  --learning_rate=1e-3 \
  --min_lr=1e-4 \
  --eval_interval=250 \
  --eval_iters=200 \
  --log_interval=10 \
  --out_dir=out-shakespeare \
  --init_from=scratch
'
```

Four structural elements make this work:

1. **`source config.sh`** — loads `NANOGPT_FLOX_ENV`, the single configuration
   point for the entire repo
2. **`flox activate -r "$NANOGPT_FLOX_ENV"`** — pulls the environment from
   FloxHub and activates it
3. **`bash -c '...'`** — everything inside the single quotes runs inside the
   Flox environment
4. **`$NANOGPT_DIR`** — set by the manifest's `[profile]`, points to the
   nanoGPT clone regardless of where the job runs

Every other job script in the repo follows this pattern. The only things that
change are the `#SBATCH` resource requests and the commands inside `bash -c`.

## Quick Start: Shakespeare (~10 min)

The Shakespeare pipeline has three phases: prepare data, train, sample. Slurm's
`--dependency` flag chains them so each phase waits for the previous one to
finish:

```bash
# Prepare the dataset (CPU only)
PREP=$(sbatch --parsable jobs/shakespeare-prep.sh)

# Train on a GPU (starts after prep succeeds)
TRAIN=$(sbatch --parsable --dependency=afterok:$PREP jobs/shakespeare-train.sh)

# Generate text (starts after training succeeds)
sbatch --dependency=afterok:$TRAIN jobs/shakespeare-sample.sh
```

The `--parsable` flag makes `sbatch` print just the job ID, which
`--dependency=afterok:$JOBID` uses to say "don't start this job until job
`$JOBID` finishes successfully." If prep fails, training never starts. If
training fails, sampling never starts. This is how you build pipelines in Slurm.

If your cluster requires a specific GPU partition:

```bash
sbatch --partition=gpu jobs/shakespeare-train.sh
```

Check progress with `squeue -u $USER` and read output with
`cat shakespeare-train-<jobid>.out`.

If the generated text reads like bad Shakespeare, the pipeline works.

## Full Training: GPT-2 124M

This is the real training run — GPT-2 124M has 12 layers, 12 heads, and a 768
embedding dimension, the same architecture as OpenAI's original GPT-2 "small."
It takes hours to days depending on your GPU.

### Data Preparation

Choose one dataset. Both produce the same `train.bin` / `val.bin` format that
nanoGPT expects.

```bash
# Option A: OpenWebText (~2-4 hours, ~20 GB disk)
# Ships with nanoGPT, well-tested
PREP=$(sbatch --parsable jobs/openwebtext-prep.sh)

# Option B: FineWeb-Edu 10BT (~4-6 hours, ~40 GB disk)
# Higher quality, curated for education content
PREP=$(sbatch --parsable jobs/fineweb-prep.sh)
```

The FineWeb-Edu prep script is worth a look — it embeds a full Python
tokenizer inside the job script because nanoGPT doesn't ship with a
FineWeb-Edu prepare script:

```python
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens["<|endoftext|>"]

dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
)

all_tokens = []
for doc in tqdm(dataset, desc="documents"):
    tokens = enc.encode_ordinary(doc["text"])
    tokens.append(eot)
    all_tokens.extend(tokens)
```

It streams the dataset from HuggingFace, tokenizes with GPT-2's BPE encoding,
and saves the result in nanoGPT's uint16 memmap format. Job scripts can contain
substantial inline code when needed — the Flox environment provides all the
dependencies (tiktoken, datasets, numpy) regardless.

### Training

Chain the training job after data prep:

```bash
TRAIN=$(sbatch --parsable --dependency=afterok:$PREP jobs/gpt2-train.sh)
```

The training script uses the standard nanoGPT hyperparameters for GPT-2 124M.
Here are the key arguments (see `jobs/gpt2-train.sh` for the full command):

```bash
python3 train.py \
  --dataset=openwebtext \
  --init_from=scratch \
  --out_dir=out-gpt2-124m \
  --device=cuda \
  --compile=True \
  --dtype=bfloat16 \
  --n_layer=12 \
  --n_head=12 \
  --n_embd=768 \
  --block_size=1024 \
  --batch_size=16 \
  --gradient_accumulation_steps=32 \
  --learning_rate=6e-4 \
  --max_iters=19073 \
  --always_save_checkpoint=True
  # ... plus LR schedule, weight decay, grad clipping — see the full script
```

The `batch_size` and `gradient_accumulation_steps` values target an effective
batch size of ~524K tokens per step. You'll need to adjust these for your GPU's
VRAM. The formula:

```
gradient_accumulation_steps = 524288 / (batch_size × 1024)
```

| GPU | VRAM | `batch_size` | `gradient_accumulation_steps` | Est. time |
|-----|------|:------------:|:-----------------------------:|-----------|
| A100 / H100 | 40-80 GB | 32 | 16 | ~4-8 hrs |
| RTX 5090 | 32 GB | 16 | 32 | ~8-20 hrs |
| RTX 4090 / A5000 | 24 GB | 12 | 43 | ~12-24 hrs |
| RTX 4080 / T4 | 16 GB | 8 | 64 | ~20-36 hrs |
| RTX 3080 / RTX 4060 | 8-12 GB | 4 | 128 | ~36-72 hrs |

Edit `batch_size` and `gradient_accumulation_steps` in `jobs/gpt2-train.sh` to
match your hardware. The effective batch size stays the same — smaller micro-batches
just mean more gradient accumulation steps.

If you prepared FineWeb-Edu instead of OpenWebText, change `--dataset=openwebtext`
to `--dataset=fineweb_edu` in the training script.

### Inference

After training, generate text and evaluate:

```bash
# Generate text samples
sbatch --dependency=afterok:$TRAIN jobs/gpt2-sample.sh

# Compute validation loss and perplexity
sbatch --dependency=afterok:$TRAIN jobs/gpt2-eval.sh
```

The evaluation script loads the checkpoint and runs it against held-out
validation data:

```python
ckpt = torch.load("out-gpt2-124m/ckpt.pt", map_location="cuda", weights_only=False)
conf = GPTConfig(**ckpt["model_args"])
model = GPT(conf)
model.load_state_dict(ckpt["model"], strict=False)
model.to("cuda")
model.eval()

# Estimate val loss over 200 batches
losses = []
for _ in range(200):
    ix = torch.randint(len(val_data) - block_size, (16,))
    x = torch.stack([torch.from_numpy(val_data[i:i+block_size].astype(np.int64)) for i in ix]).to("cuda")
    y = torch.stack([torch.from_numpy(val_data[i+1:i+1+block_size].astype(np.int64)) for i in ix]).to("cuda")
    with torch.no_grad():
        _, loss = model(x, y)
    losses.append(loss.item())

avg_loss = sum(losses) / len(losses)
perplexity = math.exp(avg_loss)
```

This loads the model from the checkpoint, runs it on validation data, and
reports the cross-entropy loss and perplexity. For GPT-2 124M trained on
OpenWebText, expect a validation loss around 2.85-3.1 and perplexity around
17-22.

## Resuming Training

nanoGPT checkpoints automatically every `eval_interval` steps. To resume an
interrupted or completed training run, change one flag:

```bash
--init_from=scratch  →  --init_from=resume
```

When nanoGPT sees `--init_from=resume`, it loads `ckpt.pt` from the output
directory and restores the model weights, optimizer state, and iteration count.
Training continues exactly where it left off.

This is useful for long runs that hit Slurm's time limit. Set your `--time` to
match your partition's maximum, let the job checkpoint and exit, then resubmit
with `--init_from=resume`.

## The Same Environment Across Contexts

One of the best things about the Flox manifest is that it works across every
context you'd use it in — not just Slurm batch jobs.

**Local testing** on the login node:

```bash
flox activate -- python3 -c "import torch; print(torch.cuda.is_available())"
```

**Slurm batch jobs** (what we've been doing):

```bash
flox activate -r "$NANOGPT_FLOX_ENV" -- bash -c 'cd "$NANOGPT_DIR" && python3 train.py ...'
```

**Interactive GPU sessions** for debugging:

```bash
salloc --gres=gpu:1 --time=01:00:00
flox activate -r youruser/nanogpt-slurm
cd "$NANOGPT_DIR"
python3 train.py config/train_shakespeare_char.py --device=cuda --max_iters=100
```

**Pre-warming nodes** before a big training run:

```bash
for node in node01 node02 node03; do
    ssh "$node" "flox activate -r youruser/nanogpt-slurm -- true" &
done
wait
```

The `-- true` trick activates the environment (triggering the full install
hook) and immediately exits. Every subsequent activation on that node is
near-instant.

In every case, it's the same manifest, the same packages, the same Python, the
same CUDA. No "works on my machine" — it works on every machine.

## Trade-offs and Limitations

No tool is without trade-offs. Here's an honest assessment:

**First activation latency.** The first `flox activate` on a node takes ~2-5
minutes: Flox pulls Nix packages, the hook creates a venv, pip-installs
PyTorch, and clones nanoGPT. For short jobs this is significant overhead.
Mitigate it by pre-warming nodes before submitting training runs.

**Network dependency.** Compute nodes need outbound access to FloxHub (for Nix
packages), PyPI (for PyTorch and friends), and GitHub (for cloning nanoGPT) on
first activation. If your cluster's compute nodes are network-isolated, you'll
need to pre-warm from a node that has access, or configure a proxy.

**CUDA version pinning.** The manifest pins CUDA 12.8. This is good for
reproducibility — you know exactly what CUDA version every node gets. But it
means updating the manifest when you want a new CUDA version. This is a
deliberate trade-off: explicit versioning over implicit drift.

**pip inside the hook.** PyTorch is installed via pip at activation time, not
built by Nix. This is pragmatic — PyTorch's pip wheels are well-tested and
iterate faster than Nix builds — but less reproducible than a fully Nix-built
PyTorch. The `.deps_installed` flag means the pip install only runs once, but
two activations weeks apart could theoretically get different PyTorch patch
versions. Pin versions in the `uv pip install` command if this matters to you.

## Getting Started

The full repo is at
[nanogpt-slurm](https://github.com/yourusername/nanogpt-slurm). Clone it,
edit `config.sh`, push to FloxHub, and submit your first Shakespeare training
run. The whole process from clone to generated text takes about 15 minutes.

The [Flox Catalog](https://flox.dev/docs) has 150,000+ packages available,
including the `flox-cuda` catalog for CUDA development. If you need to extend
the manifest — adding profiling tools, different Python versions, or additional
CUDA libraries — it's a `flox install` away.

- [Install Flox](https://flox.dev/get)
- [FloxHub](https://hub.flox.dev)
- [Flox documentation](https://flox.dev/docs)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
