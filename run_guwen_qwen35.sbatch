#!/bin/bash
#SBATCH -J guwen_qwen35
#SBATCH -A naiss2025-22-712
#SBATCH -p alvis
#SBATCH -t 100:00:00
#SBATCH -c 4
#SBATCH --gres=gpu:T4:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

echo "===== JOB START ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

# 进入项目目录
cd /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline

# 创建日志目录
mkdir -p logs

# 清理环境
module purge

# 加载环境
module load Python/3.10.8-GCCcore-12.2.0
module load Java/21.0.8

# 激活虚拟环境
source /mimer/NOBACKUP/groups/cik_data/yueyan/envs/pipeline_env/bin/activate

echo "Python path:"
which python

echo "Python version:"
python --version

# HuggingFace 缓存路径
export HF_HOME=/mimer/NOBACKUP/groups/cik_data/yueyan/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets

mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"
mkdir -p "$HF_DATASETS_CACHE"

# 👉 建议加这个（避免奇怪报错）
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

# 👉 如果你有token（推荐）
# export HF_TOKEN=你的token

# 打印 GPU 信息
echo "===== GPU INFO ====="
nvidia-smi || true

echo "===== START PROGRAM ====="

# 👉 关键修改：换成你的Qwen脚本
python -u test_system_pseudo_Qwen.py

echo "===== JOB FINISHED ====="
echo "End time: $(date)"
