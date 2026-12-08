export HOST_NODE_ADDR=127.0.0.1:2963
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=ALL
export TORCH_DISTRIBUTED_DEBUG=INFO
export NCCL_SOCKET_IFNAME=lo

name=train_10_384

NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 torchrun --nnodes=1 --nproc_per_node=4 --rdzv_endpoint=$HOST_NODE_ADDR train.py\
 --pin_mem --dist_eval -c ./conf/10_512_t4.yml --exp $name --log_dir ./log/$name --output_dir ./output/$name --resume /data/L202500354/hachizhang/PAMI/maxformer/version1/output/train_10_512/checkpoint-161.pth.tar
 