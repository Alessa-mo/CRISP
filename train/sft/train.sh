#!/bin/bash
# Full-parameter SFT training launch script (ms-swift + Megatron backend).
# Replace the placeholder paths / address below with values for your environment.

# ---- Multi-node cluster settings ----
export NNODES=2
export NODE_RANK=1
export MASTER_ADDR=<MASTER_NODE_IP>
export MASTER_PORT=29500
export NPROC_PER_NODE=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# Global model/data cache path. Point this at a directory reachable by all nodes
# (a shared filesystem is strongly recommended), or keep it identical on each node.
export MODELSCOPE_CACHE=<CACHE_DIR>

# Entry point: `megatron sft` reads the environment variables above and brings up
# the multi-node cluster automatically.
nohup megatron sft \
    --model <MODEL_PATH> \
    --tuner_type full \
    --save_safetensors true \
    --save_steps 200 \
    --eval_steps 400 \
    --finetune true \
    --dataset '<DATA_DIR>/train.jsonl' \
    --val_dataset '<DATA_DIR>/test.jsonl' \
    --load_from_cache_file true \
    --add_non_thinking_prefix true \
    --loss_scale last_round \
    --bf16 true \
    --num_train_epochs 3 \
    --micro_batch_size 2 \
    --global_batch_size 64 \
    --lr 2e-5 \
    --lr_warmup_fraction 0.05 \
    --output_dir <OUTPUT_DIR>/full_sft_output \
    --save_total_limit 12 \
    --tensorboard_dir <OUTPUT_DIR>/tb_logs \
    --logging_steps 1 \
    --max_length 131072 \
    --dataset_num_proc 32 \
    --dataloader_num_workers 8 \
    --tensor_model_parallel_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 8 \
    --sequence_parallel true \
    --padding_free true \
    --attention_backend flash \
    --no_save_optim true \
    > <OUTPUT_DIR>/train.log 2>&1 &
