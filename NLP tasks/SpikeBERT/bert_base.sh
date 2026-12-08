python -m torch.distributed.run \
    --nproc_per_node 4 --nnodes 1 --master_port 44144 \
    run_pretrain.py \
    --dataset_name /data/L202500354/zhangdh/dataset/bert-dataset/static_1 \
    --model_name_or_path /data/L202500354/zhangdh/hf_model/bert-base-uncased \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 64 \
    --learning_rate 2e-4 \
    --max_train_steps 500000 \
    --num_warmup_steps 5000 \
    --output_dir ./base_spike \
    --max_seq_length 128 \
    --checkpointing_steps 50000 \
    --resume_from_checkpoint latest \
    --with_tracking \
    --report_to wandb
