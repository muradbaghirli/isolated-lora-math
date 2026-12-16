#!/bin/bash
# Full study: 36 training runs + 8-shot baseline + post-evaluation + analysis on 2 GPUs,
# 4 runs per GPU. Submit from the project root:
#   sbatch slurm/run_all.sbatch                       GSM8K, results in results/
#   sbatch slurm/run_all.sbatch --dataset addition    addition, results in results_addition/
#   sbatch slurm/run_all.sbatch --phase post          only post-evaluation and analysis
# Re-submitting skips finished runs. All arguments go to lora_layers.run_all.
#SBATCH --job-name=lora-layers
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job $SLURM_JOB_ID on $(hostname), gpus: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
.venv/bin/python -m lora_layers.run_all --slots-per-gpu 4 "$@"
