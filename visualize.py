"""Show what a trained model predicts on validation or test crops.

Writes two images next to the checkpoint:
    pred_<split>.png      input crops with the gaze as an arrow from the face centre (solid = predicted,
                          dashed = ground truth) and the angular error; the arrow is shorter the more
                          the person looks into the camera
    heatmaps_<split>.png  predicted vs target heatmaps of the first samples, per scale

Usage:
    python visualize.py runs/<name>/best.pt
    python visualize.py runs/<name>/best.pt --split test --num 24
"""

import argparse
import os

import matplotlib
import numpy as np
import torch
from torch.utils.data import default_collate

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from datasets.xgaze_dataset import normalize_matrix  # noqa: E402
from train import (build_model, gaze_errors_deg, load_info, make_dataset, predict, predicted_gaze,  # noqa: E402
                   split_subjects)

COLOR = 'tab:orange'


def gaze_arrow(direction, face_centre, K, full_to_input, n, length=0.7):
    """Pixel start and end of an arrow from the face centre along a 3D gaze direction.

    The arrow is the image motion of a point leaving the face along the gaze, scaled by the sine of
    the angle to the viewing ray, so it shrinks to a dot when the person looks into the camera.
    """
    A = normalize_matrix(n) @ full_to_input @ K
    p = A @ face_centre
    p = p[:2] / p[2]
    v = A @ direction                      # the gaze VP with the direction's sign
    step = v[:2] - p * v[2]
    ray = face_centre / np.linalg.norm(face_centre)
    strength = np.linalg.norm(np.cross(direction, ray))
    end = p + length * strength * step / np.linalg.norm(step)
    return (p + 1.0) * n / 2, (end + 1.0) * n / 2


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('checkpoint')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--num', type=int, default=18, help='number of crops to show')
    p.add_argument('--heatmaps', type=int, default=2, help='number of samples whose heatmaps are shown')
    p.add_argument('--seed', type=int, default=0, help='which random samples to show')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = argparse.Namespace(**ckpt['args'])
    device = torch.device(args.device)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    _, val, test = split_subjects(cfg, load_info(cfg))
    dataset = make_dataset(cfg, val if args.split == 'val' else test, 'eval')
    idx = np.random.default_rng(args.seed).choice(len(dataset), size=min(args.num, len(dataset)), replace=False)
    batch = default_collate([dataset[int(i)] for i in idx])
    with torch.no_grad():
        heatmaps = predict(model, batch['image'].to(device), cfg)[-1].cpu().numpy()

    errors, _ = gaze_errors_deg(heatmaps, batch, cfg)
    pred = predicted_gaze(heatmaps, batch, cfg)
    true = batch['gaze'].numpy()
    images = batch['image'].permute(0, 2, 3, 1).numpy()
    n_px = cfg.input_size
    out_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    title = f'{os.path.basename(out_dir)}, epoch {ckpt["epoch"] + 1}, {args.split}'

    # crops with predicted (solid) and true (dashed) gaze
    cols = 6
    rows = -(-len(idx) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows), squeeze=False)
    for k, ax in enumerate(axs.flat):
        ax.axis('off')
        if k >= len(idx):
            continue
        ax.imshow(images[k])
        cam = [batch[key][k].numpy().astype(np.float64) for key in ('face_centre', 'K', 'full_to_input')]
        for d, style in ((true[k], dict(ls='--', lw=1.4)), (pred[k], dict(ls='-', lw=2.4))):
            start, end = gaze_arrow(d, *cam, n_px)
            ax.annotate('', xy=end, xytext=start,
                        arrowprops=dict(arrowstyle='-|>', color=COLOR, mutation_scale=12, **style))
        ax.plot(*start, 'o', ms=3.5, mfc='white', mec='black', mew=0.6)
        ax.set_xlim(0, n_px)
        ax.set_ylim(n_px, 0)
        ax.set_title(f'{batch["subject"][k][-4:]} cam{int(batch["cam"][k]):02d}  err {errors[k]:.0f} deg', fontsize=8)
    fig.suptitle(f'{title}: gaze, solid = predicted, dashed = true', fontsize=10)
    fig.tight_layout()
    path = os.path.join(out_dir, f'pred_{args.split}.png')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print('wrote', path)

    # heatmaps: for each sample, rows = predicted, target; columns = scales
    targets = batch['heatmaps'].numpy()
    S = len(cfg.scales)
    n_show = min(args.heatmaps, len(idx))
    fig, axs = plt.subplots(2, n_show * (S + 1), squeeze=False, figsize=(1.6 * n_show * (S + 1), 1.6 * 2))
    for k in range(n_show):
        c0 = k * (S + 1)
        axs[0, c0].axis('off')
        axs[1, c0].axis('off')
        axs[0, c0].imshow(images[k])
        axs[0, c0].set_title(f'{batch["subject"][k][-4:]} cam{int(batch["cam"][k]):02d}', fontsize=8)
        for r, (src, name) in enumerate(((heatmaps, 'pred'), (targets, 'target'))):
            for s in range(S):
                ax = axs[r, c0 + 1 + s]
                ax.imshow(src[k, s].T, cmap='viridis')
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f'scale {cfg.scales[s]:g}', fontsize=8)
                if s == 0:
                    ax.set_ylabel(name, fontsize=7)
    fig.suptitle(f'{title}: heatmaps in diamond space', fontsize=10)
    fig.tight_layout()
    path = os.path.join(out_dir, f'heatmaps_{args.split}.png')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print('wrote', path)
    print(f'median gaze error of the shown samples: {np.median(errors):.1f} deg')


if __name__ == '__main__':
    main()
