# TPAMI code

This tree is the source code extracted from `/data/L202500354/hachizhang/PAMI` and arranged by task, following the layout of [Bipolar-Spiking-transformer](https://github.com/Hachi-Zhang/Bipolar-Spiking-transformer).

Checkpoints, training logs, wandb runs, rendered figures, and saved spectra or rank dumps are not included. Each task directory contains the model, training, and evaluation code only.

## Code map

| Task | Directory | What is inside |
| --- | --- | --- |
| Image classification | `Image Classification/SDT-V3` | Spike-Driven Transformer V3 with RFLayer on the value branch and a bidirectional decay mask. |
| Image classification | `Image Classification/MaxFormer` | MaxFormer with RFLayer and a bidirectional decay mask on spiking self-attention. |
| Image classification | `Image Classification/Spikingformer` | Spikingformer with RFLayer on the value path. |
| Semantic segmentation | `Semantic Segmentation/SDT-V3` | ADE20K segmentation with the RF SDT-V3 backbone. Configs cover about 5M, 10M, and 19M. |
| Text | `NLP tasks/SpikeBERT` | SpikeBERT pretraining and GLUE fine-tuning with a head-wise bidirectional decay mask. |
| Event-based tracking | `Event-based Tracking/SDTrack` | SDTrack on FE108, VisEvent, and FELT. The transformer blocks use the same RF attention. |

The public repository also contains a long-sequence visual classification track. That code is not in this PAMI tree, so it is not included here.

## Image classification

ImageNet is expected as `train/` and `val/` class folders. The configs and shell scripts still point at `/data/L202500354/zhangdh/dataset/imagenet-1k/ImageNet-1K`. Several scripts also pass `--resume` to checkpoints that were not copied. For a new run, change the data path and remove `--resume`.

### SDT-V3

From `Image Classification/SDT-V3`:

```bash
bash train_ours.sh
```

This launches `Efficient_Spiking_Transformer_s_ours` in `models.py`.

### MaxFormer

From `Image Classification/MaxFormer`:

```bash
torchrun --nnodes=1 --nproc_per_node=4 train.py \
  --pin_mem --dist_eval \
  -c ./conf/10_512_t4.yml \
  --exp train_10_512 \
  --log_dir ./log/train_10_512 \
  --output_dir ./output/train_10_512
```

Other sizes and time steps are `conf/10_384_t4.yml`, `conf/10_512_t1.yml`, `conf/10_768_t1.yml`, and `conf/10_768_t4.yml`.

### Spikingformer

From `Image Classification/Spikingformer`:

```bash
python -m torch.distributed.launch --nproc_per_node=4 train.py \
  --config imagenet.yml \
  -data-dir /path/to/imagenet \
  --output ./output
```

`energy_consumption_on_imagenet.py` estimates synaptic operations. `test.py` evaluates a checkpoint.

## Semantic segmentation

`Semantic Segmentation/SDT-V3` is an MMSegmentation checkout. The backbone is `mmseg/models/backbones/sdtv3.py`, and its attention uses RFLayer. Install that checkout, then run from `tools/`.

ADE20K configs are `configs/EFSDTv2/fpn_sdtv3_512x512_5M_ade20k.py`, `fpn_sdtv3_512x512_10M_ade20k.py`, and `fpn_sdtv3_512x512_19M_ade20k.py`. `tools/train.sh` launches the 5M config.

## Text

SpikeBERT pretraining reads a Hugging Face dataset from disk and a BERT tokenizer directory. `bert_base.sh` points at:

- dataset: `/data/L202500354/zhangdh/dataset/bert-dataset/static_1`
- tokenizer: `/data/L202500354/zhangdh/hf_model/bert-base-uncased`

From `NLP tasks/SpikeBERT`:

```bash
python -m torch.distributed.run --nproc_per_node 4 --nnodes 1 \
  run_pretrain.py \
  --dataset_name /path/to/bert-dataset \
  --model_name_or_path /path/to/bert-base-uncased \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  --learning_rate 2e-4 \
  --max_train_steps 500000 \
  --num_warmup_steps 5000 \
  --output_dir ./base_spike \
  --max_seq_length 128
```

GLUE fine-tuning is in `spike_ft-10w/`. From that directory:

```bash
bash run.sh sst2 5 snn
```

The first argument is the GLUE task name, the second is the number of epochs, and the third is the output subdirectory.

## Event-based tracking

`Event-based Tracking/SDTrack` follows the public SDTrack layout. Its transformer blocks use the same RF attention as `Image Classification/SDT-V3`: `RFLayer` on the value branch, then a bidirectional decay mask on the attention scores.

From `Event-based Tracking/SDTrack`, after the dataset paths in `lib/train/admin/local.py` are set:

```bash
bash train_tiny_fe108.sh
bash train_tiny_visevent.sh
bash train_tiny_felt.sh
```

The matching test scripts are `test_tiny_fe108.sh`, `test_tiny_visevent.sh`, and `test_tiny_felt.sh`. An original SDTrack ImageNet checkpoint does not include the new RF parameters; they are left randomly initialized by the non-strict load in `build_SDTrack`.

## Dependencies

The task directories do not share one pinned environment.

- Image classification uses PyTorch, torchvision, timm, and einops. SDT-V3 also imports torchinfo. MaxFormer and Spikingformer use SpikingJelly's `clock_driven` API, including the CuPy neuron backend.
- Semantic segmentation uses the MMSegmentation stack in each checkout (`mmcv`, `mmengine`, and the local `mmseg` package).
- SpikeBERT uses `transformers`, `accelerate`, `datasets`, and `evaluate`, plus SpikingJelly's `clock_driven.functional` in the pretraining script.

## What was left in PAMI

Each task directory holds the training and evaluation source directly. Where an earlier and a later SDT-V3 classification copy both existed, the later files are the ones kept. Checkpoints, logs, wandb runs, rendered figures, and spectrum or rank dumps remain in `PAMI`. SpikeBERT imports the installed `spikingjelly` package.

## Upstream code

| Task | Base | Upstream |
| --- | --- | --- |
| SDT-V3 classification and segmentation | Spike-Driven Transformer V3, MMSegmentation | [BICLab/Spike-Driven-Transformer-V3](https://github.com/BICLab/Spike-Driven-Transformer-V3), [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) |
| MaxFormer | QKFormer | [zhouchenlin2096/QKFormer](https://github.com/zhouchenlin2096/QKFormer) |
| Spikingformer | Spikingformer | [TheBrainLab/Spikingformer](https://github.com/TheBrainLab/Spikingformer) |
| SpikeBERT | SpikeBERT | SpikeBERT pretraining and GLUE fine-tuning code |
