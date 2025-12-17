#!/bin/bash
#SBATCH --job-name=qwen-32b-sft
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --output=./stdout/%x_%j.out
#SBATCH --error=./stdout/%x_%j.err
#SBATCH --qos=iq

# Prepare environment
source /path/to/your/conda.sh
conda activate verl_yuxin

# Get node info
nodes=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
MASTER_NODE_IP=${nodes[0]}
export WANDB_API_KEY=your_wandb_api_key

cd /path/to/your/verl

# Launch distributed training
srun --cpu-bind=none \
  bash -c '
    HF_HOME=/path/to/your/hf_cache_$(hostname)_$SLURM_PROCID
    mkdir -p $HF_HOME
    torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_PROCID --master_addr='$MASTER_NODE_IP' --master_port=29500 \
      -m verl.trainer.fsdp_sft_trainer \
      data.train_files=/path/to/your/data.parquet \
      data.val_files=null \
      data.multiturn.enable=true \
      data.multiturn.messages_key=conversations \
      data.chat_template=null \
      data.max_length=32768 \
      data.truncation=right \
      model.partial_pretrain=/path/to/your/model \
      model.trust_remote_code=true \
      model.strategy=fsdp2 \
      data.micro_batch_size_per_gpu=2 \
      data.train_batch_size=64 \
      optim.lr=8e-5 \
      optim.lr_scheduler=cosine \
      optim.warmup_steps_ratio=0.05 \
      trainer.default_local_dir=/path/to/your/output \
      trainer.project_name=llamafactory \
      trainer.experiment_name=verl-qwen32b-k2v2-sft-yuxin \
      trainer.total_epochs=1 \
      trainer.logger=[console,wandb] \
      trainer.save_freq=-1 \
      trainer.test_freq=-1 \
      ulysses_sequence_parallel_size=2 \
      use_remove_padding=true
  ' 