#!/bin/bash
#SBATCH --job-name=custom_DiT_infer         # 作业名称
#SBATCH --partition=batch                   # GPU分区（根据集群实际分配情况替换）
#SBATCH --nodes=1                           # 节点数
#SBATCH --ntasks-per-node=1                 # 每个节点的任务数
#SBATCH --cpus-per-task=8                   # 每个任务使用的CPU核心数
#SBATCH --gres=gpu:1                        # 使用2个GPU
#SBATCH --mem=32G                           # 内存设置
#SBATCH --time=5:00:00                     # 最大运行时间
#SBATCH --output=/opt/wangzhiwei/projects/DiT_custom/log/%x_%j.out
#SBATCH --error=/opt/wangzhiwei/projects/DiT_custom/log/%x_%j.err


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

MODEL="DiT-B/2"
VAE="ema"
CHECKPOINT_PATH="/opt/wangzhiwei/projects/DiT_custom/results/002-DiT-B-2/checkpoints/0084000.pt"
INPUT_DIR="/opt/public/wangzhiwei/Ultrasound_Mark_Data/New_Mark/temp_test/images"
OUTPUT_DIR="/opt/wangzhiwei/projects/DiT_custom/inferences/2_singleGPU_16-batch_dataAug-2/inference_results-84000"


if [ -z "$MASTER_PORT" ]; then
  export MASTER_PORT=$((10000 + RANDOM % 50000))
fi
echo "Using MASTER_PORT=$MASTER_PORT"

srun python inference.py \
    --model "$MODEL" \
    --vae "$VAE" \
    --checkpoint "$CHECKPOINT_PATH" \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --image-size 512

echo "Done!!!"