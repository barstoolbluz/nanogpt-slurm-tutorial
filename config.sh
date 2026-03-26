# nanogpt-slurm configuration
# Source this file in job scripts. Edit the variable below for your setup.

# FloxHub environment path (e.g., "youruser/nanogpt-slurm")
# Push your environment first: flox auth login && flox push
NANOGPT_FLOX_ENV="${NANOGPT_FLOX_ENV:-youruser/nanogpt-slurm}"

# Batch size guidance — see the GPU Sizing Guide in README.md
# The training scripts hardcode batch_size and gradient_accumulation_steps.
# To adjust for your GPU:
#   1. Find your GPU in the README table
#   2. Edit batch_size in the training script
#   3. Recompute: gradient_accumulation_steps = 524288 / (batch_size * 1024)
#
# Example settings:
#   32 GB VRAM (A100, RTX 5090):  batch_size=16, grad_accum=32
#   24 GB VRAM (RTX 4090, A5000): batch_size=12, grad_accum=43
#   16 GB VRAM (RTX 4080, T4):    batch_size=8,  grad_accum=64
#    8 GB VRAM (RTX 3080, etc.):  batch_size=4,  grad_accum=128
