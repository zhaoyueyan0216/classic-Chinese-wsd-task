#!/bin/bash
#SBATCH -J guwen_pseudobm25
#SBATCH -A naiss2025-22-712
#SBATCH -p alvis
#SBATCH -t 100:00:00
#SBATCH --gres=gpu:T4:1
#SBATCH -c 4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# 进入项目目录
cd /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline

# 创建日志目录
mkdir -p logs

# 加载环境
module purge
module load Python/3.10.8-GCCcore-12.2.0

# 激活虚拟环境
source /mimer/NOBACKUP/groups/cik_data/yueyan/envs/pipeline_env/bin/activate

# HuggingFace 缓存路径
export HF_HOME=/mimer/NOBACKUP/groups/cik_data/yueyan/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets

mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"
mkdir -p "$HF_DATASETS_CACHE"

# 打印 GPU 信息
echo "===== GPU INFO ====="
nvidia-smi || true

# 运行程序
echo "===== START JOB ====="
python -u test_system_pseudo_v2.py

echo "===== JOB FINISHED ====="
