"""
Run the SDT-v3 (5M) SNN segmentation model over the full ADE20K validation set,
compute per-image mIoU, select the best-performing samples, and render clean
3-panel visualizations:  Original Image | Ground Truth | Prediction.

Outputs go to an independent folder (see OUT_DIR).
"""
import os
import os.path as osp
import csv
import heapq
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner, load_checkpoint
from mmseg.registry import MODELS
from spikingjelly.clock_driven import functional

CFG = '/data/L202500354/hachizhang/PAMI/seg/tools/work_dirs/fpn_sdtv3_512x512_5M_ade20k/fpn_sdtv3_512x512_5M_ade20k.py'
CKPT = '/data/L202500354/hachizhang/PAMI/seg/tools/work_dirs/fpn_sdtv3_512x512_5M_ade20k/best_mIoU_iter_145000.pth'
OUT_DIR = '/data/L202500354/hachizhang/PAMI/seg/vis_results/best_samples_iter145000'
IGNORE = 255


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--topk', type=int, default=60, help='number of best samples to render')
    p.add_argument('--overview', type=int, default=20, help='rows in the overview montage')
    p.add_argument('--dpi', type=int, default=550, help='DPI for the per-sample 3-panel figures')
    p.add_argument('--overview-dpi', type=int, default=200,
                   help='DPI for the tall overview montage (kept lower to bound file size)')
    p.add_argument('--min-valid-pixels', type=int, default=2000,
                   help='skip images with too few labelled pixels (unreliable mIoU)')
    return p.parse_args()


def per_image_iou(pred, gt, num_classes):
    """Per-image mIoU over the union of classes present in GT or prediction."""
    valid = gt != IGNORE
    gt_v = gt[valid]
    pred_v = pred[valid]
    classes = np.union1d(np.unique(gt_v), np.unique(pred_v))
    classes = classes[classes < num_classes]
    ious = []
    inter_c = {}
    union_c = {}
    for c in classes:
        p_c = pred_v == c
        g_c = gt_v == c
        inter = int(np.logical_and(p_c, g_c).sum())
        union = int(np.logical_or(p_c, g_c).sum())
        inter_c[int(c)] = inter
        union_c[int(c)] = union
        if union > 0:
            ious.append(inter / union)
    miou = float(np.mean(ious)) if ious else 0.0
    return miou, inter_c, union_c


def colorize(label, palette):
    """Map an HxW label map to an RGB image using the palette; IGNORE -> black."""
    h, w = label.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in np.unique(label):
        if c == IGNORE or c >= len(palette):
            continue
        rgb[label == c] = palette[c]
    return rgb


def render_panel(img, gt, pred, classes, palette, miou, name, out_path, dpi=550):
    """3-panel figure: Image | GT | Prediction, with a legend of GT classes."""
    gt_rgb = colorize(gt, palette)
    pred_rgb = colorize(pred, palette)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8))
    for ax, im, title in zip(axes, [img, gt_rgb, pred_rgb],
                             ['Image', 'Ground Truth', 'Prediction']):
        ax.imshow(im)
        ax.set_title(title, fontsize=15)
        ax.axis('off')

    # legend: classes present in GT (the objects that should be segmented)
    gt_classes = [c for c in np.unique(gt) if c != IGNORE and c < len(classes)]
    handles = [Patch(facecolor=np.array(palette[c]) / 255.0, edgecolor='gray',
                     label=classes[c]) for c in gt_classes]
    if handles:
        ncol = min(6, max(1, len(handles)))
        fig.legend(handles=handles, loc='lower center', ncol=ncol, fontsize=10,
                   frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f'{name}   |   per-image mIoU = {miou * 100:.2f}%', fontsize=14)
    fig.subplots_adjust(bottom=0.16, top=0.90, wspace=0.03)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def render_overview(samples, palette, out_path, dpi=200):
    """Montage: each row = Image | GT | Prediction for the top samples."""
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3.0 * n))
    if n == 1:
        axes = axes[None, :]
    col_titles = ['Image', 'Ground Truth', 'Prediction']
    for r, s in enumerate(samples):
        panels = [s['img'], colorize(s['gt'], palette), colorize(s['pred'], palette)]
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(panels[c])
            ax.axis('off')
            if r == 0:
                ax.set_title(col_titles[c], fontsize=14)
        axes[r, 0].text(-0.04, 0.5, f"#{s['rank']}\n{s['miou'] * 100:.1f}%",
                        transform=axes[r, 0].transAxes, ha='right', va='center',
                        fontsize=10, rotation=0)
    fig.subplots_adjust(wspace=0.02, hspace=0.05)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(osp.join(OUT_DIR, 'panels'), exist_ok=True)

    cfg = Config.fromfile(CFG)
    init_default_scope('mmseg')
    cfg.model.backbone.init_cfg = None  # no need to reload backbone pretrain for eval

    model = MODELS.build(cfg.model)
    load_checkpoint(model, CKPT, map_location='cpu')
    model = model.to('cuda').eval()

    loader = Runner.build_dataloader(cfg.test_dataloader)
    ds = loader.dataset
    classes = list(ds.metainfo['classes'])
    palette = [tuple(c) for c in ds.metainfo['palette']]
    num_classes = len(classes)
    total = len(loader)
    print(f'[info] dataset size = {total}, num_classes = {num_classes}')

    # global confusion accumulators for a dataset-level mIoU sanity check
    g_inter = np.zeros(num_classes, dtype=np.float64)
    g_union = np.zeros(num_classes, dtype=np.float64)

    heap = []          # min-heap of (miou, counter, sample_dict)
    counter = 0
    ranking = []       # (name, miou) for every image

    limit = int(os.environ.get('VIS_LIMIT', '0'))  # 0 = full dataset; >0 = dry-run cap

    for i, data in enumerate(loader):
        if limit and i >= limit:
            break
        functional.reset_net(model)
        with torch.no_grad():
            out = model.test_step(data)[0]
        pred = out.pred_sem_seg.data[0].cpu().numpy().astype(np.int64)
        gt = out.gt_sem_seg.data[0].cpu().numpy().astype(np.int64)
        name = osp.splitext(osp.basename(out.img_path))[0]

        miou, inter_c, union_c = per_image_iou(pred, gt, num_classes)
        for c, v in inter_c.items():
            g_inter[c] += v
            g_union[c] += union_c[c]
        ranking.append((name, miou))

        n_valid = int((gt != IGNORE).sum())
        if n_valid >= args.min_valid_pixels:
            img = out.img_path  # store path; load image later only for selected
            sample = dict(name=name, miou=miou, img_path=img,
                          pred=pred.astype(np.uint8), gt=gt.astype(np.uint8))
            counter += 1
            if len(heap) < args.topk:
                heapq.heappush(heap, (miou, counter, sample))
            elif miou > heap[0][0]:
                heapq.heapreplace(heap, (miou, counter, sample))

        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f'[infer] {i + 1}/{total}', flush=True)

    # dataset-level mIoU (should be close to the reported best_mIoU)
    valid_c = g_union > 0
    dataset_miou = float(np.mean(g_inter[valid_c] / g_union[valid_c])) * 100
    print(f'[info] dataset-level mIoU (sanity check) = {dataset_miou:.2f}%')

    # sort all images by mIoU -> ranking_all.csv
    ranking.sort(key=lambda x: x[1], reverse=True)
    with open(osp.join(OUT_DIR, 'ranking_all.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'image', 'per_image_mIoU(%)'])
        for r, (nm, mi) in enumerate(ranking, 1):
            w.writerow([r, nm, f'{mi * 100:.2f}'])

    # selected top-K, best first
    selected = sorted(heap, key=lambda x: x[0], reverse=True)
    print(f'[info] rendering {len(selected)} best samples...')
    import mmcv
    sel_rows = []
    overview_samples = []
    for rank, (miou, _, s) in enumerate(selected, 1):
        img = mmcv.imread(s['img_path'], channel_order='rgb')
        out_name = f"rank{rank:03d}_{s['name']}_miou{miou * 100:.1f}.png"
        render_panel(img, s['gt'].astype(np.int64), s['pred'].astype(np.int64),
                     classes, palette, miou, s['name'],
                     osp.join(OUT_DIR, 'panels', out_name), dpi=args.dpi)
        sel_rows.append([rank, s['name'], f'{miou * 100:.2f}', out_name])
        if rank <= args.overview:
            overview_samples.append(dict(rank=rank, miou=miou, img=img,
                                         gt=s['gt'].astype(np.int64),
                                         pred=s['pred'].astype(np.int64)))

    with open(osp.join(OUT_DIR, 'selected.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'image', 'per_image_mIoU(%)', 'panel_file'])
        w.writerows(sel_rows)

    if overview_samples:
        render_overview(overview_samples, palette,
                        osp.join(OUT_DIR, 'overview_top%d.png' % len(overview_samples)),
                        dpi=args.overview_dpi)

    print(f'[done] outputs written to: {OUT_DIR}')


if __name__ == '__main__':
    main()
