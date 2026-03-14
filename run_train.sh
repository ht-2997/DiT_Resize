#!/bin/bash
#SBATCH --job-name=demarker                 # 作业名称
#SBATCH --partition=batch                   # GPU分区（根据集群实际分配情况替换）
#SBATCH --nodes=1                           # 节点数
#SBATCH --ntasks-per-node=1                 # 每个节点的任务数
#SBATCH --cpus-per-task=16                   # 每个任务使用的CPU核心数
#SBATCH --gres=gpu:2                        # 使用2个GPU
#SBATCH --mem=48G                           # 内存设置
#SBATCH --time=96:00:00                     # 最大运行时间
#SBATCH --output=/home/huangtao/env/DiT_Resize/content/log/%x_%j.out
#SBATCH --error=/home/huangtao/env/DiT_Resize/content/log/%x_%j.err


set -e  # 遇到错误立即退出

# 设置语言环境
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
export PYTHONUTF8=1

# 加载CUDA模块
module purge
module load cuda/12.9


# 激活conda环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate DiT

echo "当前激活的 Conda 环境: $(conda info --envs | grep '*' | awk '{print $1}')"
if [ "$(conda info --envs | grep '*' | awk '{print $1}')" != "DiT" ]; then
  echo "Error: Conda 环境激活失败！"
  exit 1
fi

DATA_PATH_1="/opt/public/wangzhiwei/Ultrasound_Mark_Data/DiT_dataset"
DATA_PATH_2="/opt/public/wangzhiwei/Ultrasound_Mark_Data/DiT_SynData_1300"

RESULT_PATH="/home/huangtao/env/DiT_Resize/content/results"
PRETRAINED_PATH='/opt/wangzhiwei/projects/DiT_Resize/results/017-DiT-S-2/checkpoints/epoch_3000.pt'

# ==========================================
# 核弹级网络配置 (兼容性优先)
# ==========================================

# 1. 基础地址配置
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$(shuf -i 20000-60000 -n 1)

# 2. 强制指定物理网卡 (bond0)
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export TP_SOCKET_IFNAME=bond0

# 3. 禁用所有高级加速特性 (解决 Illegal Memory Access 的关键)
export NCCL_P2P_DISABLE=1     # 禁用 GPU 直连
export NCCL_IB_DISABLE=1      # 禁用 InfiniBand
export NCCL_SHM_DISABLE=1     # 禁用共享内存 (新增! 很多时候是这里出的问题)

# 4. 强制使用最基础的 Socket 网络后端
export NCCL_NET=Socket

# 5. 调试日志 (如果还报错，这个能告诉我们更多信息)
export NCCL_DEBUG=INFO

echo "------------------------------------------------"
echo "Master IP: $MASTER_ADDR"
#echo "Mode: Safe Mode (No P2P/IB/SHM)"
echo "------------------------------------------------"


srun torchrun \
    --nproc_per_node=2 \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    --nnodes=1 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    train.py \
    --model DiT-S/2 \
    --data-path $DATA_PATH_1 \
    --results-dir $RESULT_PATH \
    --image-size 640 \
    --global-batch-size 8 \
    --epochs 1000 \
    --ckpt-epoch 200 \
    --log-every 50 \
    --num-workers 8 \
    --lr 0.00001 \
    --pretrained-path $PRETRAINED_PATH