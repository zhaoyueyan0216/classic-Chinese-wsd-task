#!/bin/bash
#SBATCH -J guwen_ablation6
#SBATCH -A naiss2025-22-712
#SBATCH -p alvis
#SBATCH -t 100:00:00
#SBATCH -c 4
#SBATCH --gres=gpu:T4:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e

echo "===== JOB START ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

cd /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline
mkdir -p logs

module purge
module load Python/3.10.8-GCCcore-12.2.0
module load Java/21.0.8

source /mimer/NOBACKUP/groups/cik_data/yueyan/envs/pipeline_env/bin/activate

echo "Python path:"
which python
echo "Python version:"
python --version

echo "Java path:"
which java
echo "Javac path:"
which javac

export HF_HOME=/mimer/NOBACKUP/groups/cik_data/yueyan/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets

mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"
mkdir -p "$HF_DATASETS_CACHE"

echo "HF_HOME: $HF_HOME"
echo "Current dir: $(pwd)"

echo "===== GPU INFO ====="
nvidia-smi || true
python -c "import torch; print('cuda available =', torch.cuda.is_available())"

echo "===== START ABLATION (no similarity) ====="

# 👇 核心改动
python -u "Ablation study.py" ablation_no_similarity

echo "===== JOB FINISHED ====="
echo "End time: $(date)"
