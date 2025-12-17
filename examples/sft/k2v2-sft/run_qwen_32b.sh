#!/bin/bash
#SBATCH --job-name=qwen-32b-k2v2-sft
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1      # One task per node
#SBATCH --cpus-per-task=64       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --gres=gpu:8             # number of gpus per node
#SBATCH --output=./stdout/yuxin_%x_%j.out
#SBATCH --error=./stdout/yuxin_%x_%j.err
#SBATCH --qos=iq

srun --cpu-bind=none bash -c 'export HF_HOME=/path/to/your/hf_cache_$(hostname)_$SLURM_PROCID && mkdir -p $HF_HOME && mkdir -p $HF_HOME'

source /path/to/your/conda.sh
conda activate verl_yuxin
# srun --nodes=1 --ntasks-per-node=1 --cpus-per-task=1 --gres=gpu:1 --exclusive --mem=0 --partition=highprio-qos --qos=highprio-qos --time=00:00:00 bash -c 'rm -rf $HF_HOME && rm -rf $TRITON_HOME'

nodes=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
echo "Nodes to check: ${nodes[@]}"

echo "SLURM_NNODES: $SLURM_NNODES"
echo $HF_HOME
total_gpus=$((SLURM_NNODES * 8))
echo "total_gpus: $total_gpus"
host_list=""
for node in "${nodes[@]}"; do
    if [ -z "$host_list" ]; then
        host_list="$node"
    else
        host_list="$host_list,$node"
    fi
done

cd /path/to/your/verl
export WANDB_API_KEY=your_wandb_api_key
# Get master node information
MASTER_NODE_IP=$(scontrol show hostnames | head -n 1)

# Launch distributed training using srun
srun --cpu-bind=none \
    bash -c 'HF_HOME=/path/to/your/hf_cache_$(hostname)_$SLURM_PROCID \
    TRITON_HOME=/tmp/triton_cache \
    FORCE_TORCHRUN=1 NNODES='$SLURM_NNODES' NODE_RANK=$SLURM_PROCID MASTER_ADDR='$MASTER_NODE_IP' MASTER_PORT=29500 \
    llamafactory-cli train /path/to/your/config.yaml'