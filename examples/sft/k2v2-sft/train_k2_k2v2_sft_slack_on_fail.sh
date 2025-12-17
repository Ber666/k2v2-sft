#!/bin/bash
#SBATCH --job-name=k2-0085000-verl-k2v2-sft
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --output=./stdout/%x_%j.out
#SBATCH --error=./stdout/%x_%j.err
#SBATCH --qos=iq
#SBATCH --mail-user=your_email@example.com
#SBATCH --mail-type=ALL

WEBHOOK_URL="https://hooks.slack.com/your/webhook/url"

# Fail fast so we can alert on non-zero exit
set -euo pipefail

# Send a one-line Slack message only if the job exits non-zero
trap 'rc=$?;
if [[ $rc -ne 0 ]]; then
  msg="Job $SLURM_JOB_NAME ($SLURM_JOB_ID) FAILED with code $rc on $(hostname)"
  payload=$(printf "{\"text\":\"%s\"}" "$msg")
  curl -sS -X POST -H "Content-Type: application/json" -d "$payload" "$WEBHOOK_URL" || true
fi' EXIT

# Prepare environment
source /path/to/your/conda.sh
conda activate your_env

# Get node info
nodes=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
MASTER_NODE_IP=${nodes[0]}
# export WANDB_API_KEY=your_wandb_api_key
export WANDB_API_KEY=your_wandb_api_key

cd /path/to/your/verl

# Launch distributed training
srun --cpu-bind=none \
  bash -c '
    set -euo pipefail
    HF_HOME=/path/to/your/hf_cache/hf_cache_$(hostname)_$SLURM_PROCID
    TRITON_HOME=/tmp/triton_cache
    HYDRA_FULL_ERROR=1
    mkdir -p $HF_HOME
    mkdir -p $TRITON_HOME
    export HF_HOME
    export TRITON_HOME
    export HYDRA_FULL_ERROR
    torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_PROCID --master_addr='$MASTER_NODE_IP' --master_port=29500 \
      -m verl.trainer.fsdp_sft_trainer \
      data.train_files=/path/to/your/data.parquet \
      data.val_files=null \
      data.multiturn.enable=true \
      data.multiturn.messages_key=conversations \
      data.chat_template=null \
      data.max_length=32768 \
      data.truncation=right \
      model.use_liger=true \
      model.partial_pretrain=/path/to/your/model \
      model.trust_remote_code=true \
      model.strategy=fsdp2 \
      data.micro_batch_size_per_gpu=1 \
      data.train_batch_size=2048 \
      optim.lr=8e-5 \
      optim.lr_scheduler=cosine \
      optim.warmup_steps_ratio=0.05 \
      optim.clip_grad=0.5 \
      trainer.default_local_dir=/path/to/your/output \
      trainer.project_name=k2-verl-sft \
      trainer.experiment_name=verl-k2-0085000-k2v2-sft_64_nodes \
      trainer.total_epochs=2 \
      trainer.logger=[console,wandb] \
      trainer.save_freq=100 \
      trainer.test_freq=-1 \
      ulysses_sequence_parallel_size=2 \
      use_remove_padding=true
  ' 