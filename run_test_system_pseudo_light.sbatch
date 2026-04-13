#!/bin/bash
#SBATCH -J guwen_pseudo_light
#SBATCH -A naiss2025-22-712
#SBATCH -p alvis
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:T4:1
#SBATCH -c 2                       # CPU 减少到 2
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

cd /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline
mkdir -p logs

module purge
module load Python/3.10.8-GCCcore-12.2.0
source /mimer/NOBACKUP/groups/cik_data/yueyan/envs/pipeline_env/bin/activate

export HF_HOME=/mimer/NOBACKUP/groups/cik_data/yueyan/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE"

nvidia-smi || true
python -u test_system_pseudo.py
