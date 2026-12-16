# Where does math live? Which layers matter for LoRA fine-tuning?

Final research project for the Johns Hopkins University course CS 601.671 NLP: Self-supervised Models.

LoRA adapters are usually attached to every layer of a language model. We test where they help most when Qwen2.5-0.5B is fine-tuned on math, by keeping the number of trainable parameters fixed and changing which matrices and layers are adapted.

There are two tasks:
- **GSM8K**: math word problems.
- **Addition**: synthetic sums of 2 to 5 numbers below 10,000, such as `What is 89 + 6686 + 4?`, answered directly without intermediate steps.

## Hypotheses and findings

GSM8K placements are compared by test loss, addition placements by accuracy and test loss.

| Hypothesis | Finding |
|---|---|
| **H1**: the benefit of an adapter is not uniform over depth | **Strong on addition, small on GSM8K.** On addition, any block in layers 0–15 gives 35–37% accuracy, layers 16–19 give 26% and layers 20–23 give 20%. On GSM8K the test loss of the blocks differs by only 0.012. |
| **H2**: a fixed budget works as well in the best blocks as spread over all layers | **Rejected at a shared learning rate.** On addition, rank 2 on all 24 layers reaches 41.9% and rank 6 on the two best blocks 37.2%. Part of this gap may come from the larger LoRA scaling factor at rank 2. |
| **H3**: at an equal budget, MLP matrices help more than attention matrices | **Holds in direction, with a small effect.** On addition it cannot be separated from the learning rate at high rank. |

**Forgetting** is the increase in loss on general text (WikiText-2) after fine-tuning. It is lowest when the middle layers (8–15) are adapted and highest for the first and last blocks. The learning rate matters more than placement: tripling it causes more forgetting than any placement does.

## Experiments

| Experiment | Configurations (`src/lora_layers/configs.py`) | Rank | Trainable parameters |
|---|---|---|---|
| Baselines | `base_8shot`, `full_ft`, `lora_all_r8` (all 7 matrices, all layers) | 8 | 4.40M (LoRA) |
| (a) Matrix type | `mat_{gate,up,down}_r8`, `mat_{q,o}_r26`, `mat_{k,v}_r45` | 8/26/45 | 1.11–1.12M |
| (a) Matrix group | `grp_mlp_r3`, `grp_attn_r9` | 3/9 | 1.22–1.24M |
| (b) Depth | `depth_b0` … `depth_b5` (one block of 4 layers, all 7 matrices) | 8 | 0.73M |
| (c) Allocation | `alloc_all_r2`, `alloc_best_r6` (the 2 blocks with the lowest validation loss) | 2/6 | 1.10M |

All runs share these settings:
- α = 32 with α/r scaling and no dropout.
- One epoch (218 steps) with an effective batch size of 32 and a maximum length of 512 tokens.
- AdamW with a 10-step warm-up, then a constant learning rate, and gradient clipping at 1.0.
- Loss on the solution tokens only.
- 500 training problems held out for validation.

The learning rate is tuned on validation loss, separately for full fine-tuning (3e-6) and all-layer LoRA (1e-4). The other LoRA configurations reuse the LoRA rate. The depth, allocation, group and all-layer LoRA configurations use two seeds, the others one. Confidence intervals are 95% paired bootstrap intervals over the test problems.

## Setup

```bash
bash setup.sh
```

This creates the environment with `uv`, downloads the model, GSM8K and WikiText-2, generates the addition task and runs the tests.

## Running the study

On a Slurm cluster with two GPUs:

```bash
sbatch slurm/smoke.sbatch                         # quick pipeline check on one GPU
sbatch slurm/run_all.sbatch                       # GSM8K, written to results/
sbatch slurm/run_all.sbatch --dataset addition    # addition, written to results_addition/
```

Finished runs are skipped when a job is submitted again.

A single run, or only the tables and plots:

```bash
.venv/bin/python -m lora_layers.train --config depth_b2 --lr 1e-4 --seed 0 --out results/runs
.venv/bin/python -m lora_layers.analyze --plots-only
```

Train on CUDA only. On Apple MPS, bf16 gives wrong losses for this model.

## Layout

```
src/lora_layers/    training, evaluation, forgetting and analysis code
tests/              unit and end-to-end tests
slurm/              job scripts
scripts/            packing code and results for transfer
results/            GSM8K: runs/ (configs, metrics, training logs), summary/ (tables), plots/
results_addition/   the same for addition
```

## Tests

```bash
uv run pytest -q && uv run ruff check src tests
```
