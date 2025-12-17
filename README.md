# K2V2 SFT

Supervised Fine-Tuning (SFT) module for K2V2, built on [verl](https://github.com/volcengine/verl). This stage comes after pre-training and before RL.

## Environment Setup

```bash
# Create conda environment
conda create -n k2v2-sft python=3.10
conda activate k2v2-sft

# Install verl
pip install -e .

# Install vLLM (for inference)
pip install vllm>=0.8.2
```

See [verl installation docs](https://verl.readthedocs.io/en/latest/start/install.html) for more options.

## Usage

1. Prepare your SFT dataset in parquet format (ShareGPT or ChatML)
2. Update paths in your training script:
   - `data.train_files` - training data path
   - `model.partial_pretrain` - pre-trained model checkpoint
   - `trainer.default_local_dir` - output directory
3. Run training:
   ```bash
   sbatch examples/sft/k2v2-sft/train_k2_k2v2_sft.sh
   ```

## Checkpoint Conversion

Convert verl sharded checkpoints to Hugging Face format:

```bash
python -m verl.model_merger merge --backend fsdp \
    --local_dir /path/to/checkpoint \
    --target_dir /path/to/output
```

## Modified Files (from upstream verl)

- `verl/trainer/config/sft_trainer.yaml` - added `model.custom_chat_template`
- `verl/trainer/fsdp_sft_trainer.py` - custom chat template support, optional validation, fixing bugs in loss mask.
- `verl/utils/dataset/multiturn_sft_dataset.py` - ShareGPT to ChatML conversion