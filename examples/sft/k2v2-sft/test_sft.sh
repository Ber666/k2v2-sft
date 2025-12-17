#!/bin/bash
#SBATCH --job-name=verl-sft-test
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1       # one launcher per node
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8              # eight GPUs each task
#SBATCH --output=./stdout/verl_sft_%x_%j.out
#SBATCH --error=./stdout/verl_sft_%x_%j.err
#SBATCH --qos=lowprio
#SBATCH --partition=lowprio

# # ——— Pre-warm HF cache on each node ———
# srun --cpu-bind=none bash -c '
#   export HF_HOME=/path/to/your/hf_cache_$(hostname)_$SLURM_PROCID
#   mkdir -p $HF_HOME
# '

# ——— Environment setup ———
source /path/to/your/conda.sh
conda activate tz-Reasoning360
cd /path/to/your/verl

# ——— Rendezvous configuration ———
nodes=( $(scontrol show hostnames $SLURM_NODELIST) )
MASTER_ADDR=${nodes[0]}
MASTER_PORT=29500
NNODES=$SLURM_NNODES

# ——— Launch one “launcher” per node via srun ———
srun \
  --cpu-bind=none \
  --nodes=$SLURM_NNODES \
  --ntasks-per-node=1 \
  --gres=gpu:8 \
  bash -c " \
    export MASTER_ADDR='${MASTER_ADDR}'; \
    export MASTER_PORT='${MASTER_PORT}'; \
    export NNODES='${NNODES}'; \
    export NODE_RANK=\$SLURM_PROCID; \
    export FORCE_TORCHRUN=1; \
    python -m verl.trainer.fsdp_sft_trainer \
      data.train_files=${HOME}/data/gsm8k/train.parquet \
      data.val_files=${HOME}/data/gsm8k/test.parquet \
      data.prompt_key=question \
      data.response_key=answer \
      data.micro_batch_size_per_gpu=4 \
      optim.lr=1e-4 \
      model.partial_pretrain=/path/to/your/model \
      model.use_liger=true \
      ulysses_sequence_parallel_size=2 \
      use_remove_padding=true \
      trainer.default_local_dir=/path/to/your/output \
      trainer.project_name=test_verl_sft \
      trainer.experiment_name=test_verl_sft \
      trainer.logger=console \
      trainer.total_epochs=1 \
    \"\$@\" \
  " _ "$@"
