#!/bin/bash
#SBATCH --job-name=verl-sft-test
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8
#SBATCH --output=./stdout/verl_sft_%x_%j.out
#SBATCH --error=./stdout/verl_sft_%x_%j.err
#SBATCH --qos=lowprio
#SBATCH --partition=lowprio

srun --cpu-bind=none bash -c 'export HF_HOME=/path/to/your/hf_cache_$(hostname)_$SLURM_PROCID && mkdir -p $HF_HOME && mkdir -p $HF_HOME'

source /path/to/your/conda.sh
conda activate tz-Reasoning360
cd /path/to/your/verl

# get the first host as rendezvous endpoint
MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n1)
MASTER_PORT=29500    # you can pick any free port

# how many GPUs per node:
GPUS_PER_NODE=8

torchrun \
  --nnodes=2 \
  --nproc_per_node=$GPUS_PER_NODE \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.prompt_key=question \
    data.response_key=answer \
    data.micro_batch_size_per_gpu=4 \
    optim.lr=1e-4 \
    model.partial_pretrain=/path/to/your/model \
    model.use_liger=True \
    trainer.default_local_dir=/path/to/your/output \
    trainer.project_name=test_verl_sft \
    trainer.experiment_name=test_verl_sft \
    trainer.logger=console \
    trainer.total_epochs=1 \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true \
    "$@"
