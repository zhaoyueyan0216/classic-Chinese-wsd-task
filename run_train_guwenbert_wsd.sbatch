#!/bin/bash
#SBATCH -J guwen_wsd_train
#SBATCH -A naiss2025-22-712
#SBATCH -p alvis
#SBATCH -t 100:00:00
#SBATCH --gres=gpu:T4:1
#SBATCH -c 4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

echo "===== JOB START ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

# 进入项目目录
cd /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline || exit 1

# 创建日志目录
mkdir -p logs

# 清理环境
module purge

# 加载环境
module load Python/3.10.8-GCCcore-12.2.0
module load Java/21.0.8

# 激活虚拟环境
source /mimer/NOBACKUP/groups/cik_data/yueyan/envs/pipeline_env/bin/activate

echo "===== PYTHON INFO ====="
which python
python --version

# HuggingFace 缓存路径
export HF_HOME=/mimer/NOBACKUP/groups/cik_data/yueyan/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets

mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"
mkdir -p "$HF_DATASETS_CACHE"

# 可选：减少 tokenizer 并行警告
export TOKENIZERS_PARALLELISM=false

# 打印 GPU 信息
echo "===== GPU INFO ====="
nvidia-smi || true

echo "===== START TRAINING ====="

python -u train_guwenbert_wsd.py \
  --pair_train_json /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/dataprocess/training_data_pair.json \
  --test_context_json /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/data/character/character_contexts_merged_genres_sample.json \
  --senses_json /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/dataprocess/data/senses.json \
  --model_name /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/llm_cache/models--ethanyt--guwenbert-base/snapshots/eff0d4a5196d7bf7b8be746c5c6437e89d8b9061 \
  --output_dir /mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/guwenbert_output \
  --batch_size 8 \
  --epochs 3

echo "===== JOB FINISHED ====="
echo "End time: $(date)"
