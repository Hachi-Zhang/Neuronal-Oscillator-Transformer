# Event-based Tracking

`SDTrack/` is the FE108, VisEvent, and FELT tracker from [Bipolar-Spiking-transformer](https://github.com/Hachi-Zhang/Bipolar-Spiking-transformer/tree/main/Event-based%20Tracking/SDTrack). The box head, dataset code, and train/test scripts are unchanged.

The transformer blocks (`block3` and `block4` in `lib/models/SDTrack/SDTrack_shuai.py`) now use the RF attention from the image-classification experiment:

- `RFLayer` modulates the value map along the token axis before batch norm and the value spike.
- A head-wise bidirectional decay mask reweights the query-key scores.
- The previous base-2 softmax in `MS_Attention_linear` is no longer used.

An ImageNet checkpoint from the original SDTrack does not contain `RFLayer` or the decay parameters. `build_SDTrack` loads it with `strict=False`, so those new parameters stay randomly initialized and need to be trained.

Dataset paths are set in `lib/train/admin/local.py` and `lib/test/evaluation/local.py`. See `SDTrack/readme.md` for the original setup and the FE108, VisEvent, and FELT commands.
