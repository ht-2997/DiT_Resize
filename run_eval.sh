#!/bin/bash
#SBATCH --job-name=eval                     # 作业名称
#SBATCH --partition=batch                   # GPU分区（根据集群实际分配情况替换）
#SBATCH --nodes=1                           # 节点数
#SBATCH --ntasks-per-node=1                 # 每个节点的任务数
#SBATCH --cpus-per-task=8                   # 每个任务使用的CPU核心数
#SBATCH --gres=gpu:1                        # 使用2个GPU
#SBATCH --mem=32G                           # 内存设置
#SBATCH --time=1:00:00                     # 最大运行时间
#SBATCH --output=/opt/wangzhiwei/projects/DiT_Resize/log/%x_%j.out
#SBATCH --error=/opt/wangzhiwei/projects/DiT_Resize/log/%x_%j.err


set -e  # 遇到错误立即退出

# 设置语言环境
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
export PYTHONUTF8=1

# 加载CUDA模块
module purge
module load cuda/12.8


# 激活conda环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate DiT

echo "当前激活的 Conda 环境: $(conda info --envs | grep '*' | awk '{print $1}')"
if [ "$(conda info --envs | grep '*' | awk '{print $1}')" != "DiT" ]; then
  echo "Error: Conda 环境激活失败！"
  exit 1
fi

DATA_ROOT="/opt/public/wangzhiwei/Ultrasound_Mark_Data/New_Mark/temp_test"
CHECKPOINT_PATH="/opt/wangzhiwei/projects/DiT_DGSolver/results/000-DiT-B-2/checkpoints/epoch_2000.pt"
OUTPUT_DIR="/opt/wangzhiwei/projects/DiT_DGSolver/inferences/0_mri-vae_2000epoch"
MODEL="DiT-B/2"
IMAGE_SIZE=512
VAE_PATH="/opt/public/huangtao/mri_vae" # "/opt/public/huangtao/mri_vae" / "/opt/public/wangzhiwei/sd-vae-ft-ema"
MUL_NUM=1.551750 # 1.551750 / 0.18215
VAE_SCALE_FACTOR=4
LOG_FILE="/opt/wangzhiwei/projects/DiT_DGSolver/inferences/eval_index/0_mri-vae_2000epoch.log"

srun python eval.py \
    --model "$MODEL" \
    --checkpoint "$CHECKPOINT_PATH" \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --image-size "$IMAGE_SIZE" \
    --save-images \
    --vae-path "$VAE_PATH" \
    --mul-num "$MUL_NUM" \
    --vae-scale-factor "$VAE_SCALE_FACTOR" > "$LOG_FILE" 2>&1

echo "Done!!!"