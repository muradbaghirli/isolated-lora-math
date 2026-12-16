#!/bin/bash
# Pipeline check on 1 GPU with tiny data (~10-15 min), every phase included.
# Uses 4 runs per GPU, the same as the full study, so it also checks GPU memory.
# Submit from the project root:
#   sbatch slurm/smoke.sbatch                       GSM8K, results in results_smoke/
#   sbatch slurm/smoke.sbatch --dataset addition    addition, results in results_addition_smoke/
#   sbatch slurm/smoke.sbatch --phase prompt        the prompt check on results_smoke/ (~3 min)
#SBATCH --job-name=lora-smoke
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job $SLURM_JOB_ID on $(hostname), gpus: ${CUDA_VISIBLE_DEVICES:-none}"
.venv/bin/python -m lora_layers.run_all --smoke --slots-per-gpu 4 "$@"
