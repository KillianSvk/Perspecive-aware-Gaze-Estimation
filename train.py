"""Train the hourglass network to predict the gaze vanishing point on ETH-XGaze face crops.

PyTorch counterpart of deep_vp's train_heatmap.py, with its main-model settings as defaults: MSE on
the heatmaps of every stack (intermediate supervision), Adam, batch 32, lr 1e-3 dropped to 1e-4 at
epoch 60, 75 epochs. deep_vp did the drop by resuming a second run; here it is a scheduler step.

Data: the output of datasets/xgaze_preprocess.py. The train subjects of its split are divided into
training and validation subjects (--val-subjects, picked with --seed); the test subjects are only
used with --evaluate.

The label is one VP, v = K @ gaze (one heatmap per diamond-space scale, 4 by default).

Validation reports the heatmap loss, the share of heatmap channels whose peak lands on the right
pixel, and the angle between the predicted and the true gaze: the predicted VP is turned back into
a direction with the true camera matrix, g = K^-1 v. err is the gaze error with the direction along
that line taken towards the camera (gaze_towards_camera); line_err ignores the sign. They differ
only where the sign is wrong.

Usage:
    python train.py                                    # train with the defaults
    python train.py --resume runs/<name>/last.pt       # continue an interrupted run
    python train.py --evaluate runs/<name>/best.pt --eval-split test
    tensorboard --logdir runs
"""

import argparse
import csv
import json
import os
import random
import sys
import time
import types

# tensorboard imports TensorFlow when it is installed (slow, and it prints misleading "no GPU" logs);
# the presence of this module is tensorboard's own switch for using its TF-free stub instead
sys.modules.setdefault('tensorboard.compat.notf', types.ModuleType('tensorboard.compat.notf'))

# numpy's BLAS and OpenCV each start a thread per core in every process; with 8 DataLoader workers
# that oversubscribes the CPU (loader 140 -> ~400 samples/s when limited). The variables must be set
# before numpy is imported, workers inherit them; OpenCV is limited in _init_worker. The main process
# only feeds the GPU, so it loses nothing.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.xgaze_dataset import (DEFAULT_ROTATION, DEFAULT_SCALES, XGazeVPDataset, gaze_towards_camera,
                                    normalize_matrix)
from models.hourglass import create_hourglass_network, heatmap_mean_accuracy
from utils.diamond_space import decode_heatmaps

# settings that define a run; on --resume and --evaluate they are taken from the checkpoint
RUN_KEYS = ('data', 'out', 'name', 'num_stacks', 'channels', 'mobilenet', 'input_size', 'heatmap_size', 'scales',
            'rotation', 'batch_size', 'val_subjects', 'limit_subjects', 'seed', 'amp')


def restore_run_args(args, saved):
    """Overwrite the run-defining settings in args with those saved in a checkpoint."""
    for k in RUN_KEYS:
        if k in saved:
            setattr(args, k, saved[k])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--data', default='~/home/school/datasets/xgaze_vp', help='preprocessed dataset folder')
    p.add_argument('--out', default='runs', help='folder for run directories')
    p.add_argument('--name', default=None, help='run name (default: built from the settings)')
    p.add_argument('--epochs', type=int, default=75)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lr-drop', type=int, nargs='*', default=[60], help='epochs at which lr is multiplied by 0.1')
    p.add_argument('-b', '--batch-size', type=int, default=32)
    p.add_argument('-n', '--num-stacks', type=int, default=2)
    p.add_argument('-c', '--channels', type=int, default=256)
    p.add_argument('-m', '--mobilenet', action='store_true', help='separable-conv bottlenecks')
    p.add_argument('-i', '--input-size', type=int, default=128)
    p.add_argument('-o', '--heatmap-size', type=int, default=64)
    p.add_argument('-s', '--scales', type=float, nargs='+', default=list(DEFAULT_SCALES))
    p.add_argument('--rotation', type=float, default=DEFAULT_ROTATION,
                   help='diamond-space rotation in degrees (deep_vp: 0); see utils/diamond_space.py')
    p.add_argument('--val-subjects', type=int, default=5, help='train subjects held out for validation')
    p.add_argument('--amp', choices=['off', 'bf16', 'fp16'], default='off',
                   help='mixed precision; on the RX 9070 XT fp16 is ~2x faster than fp32, bf16 gave NaN losses')
    p.add_argument('-w', '--workers', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--log-every', type=int, default=50, help='iterations between progress lines')
    p.add_argument('--resume', default=None, help='checkpoint to continue training from')
    p.add_argument('--evaluate', default=None, help='only evaluate this checkpoint and exit')
    p.add_argument('--eval-split', choices=['val', 'test'], default='val')
    # for quick tests
    p.add_argument('--limit-subjects', type=int, default=None, help='use only the first N train subjects')
    p.add_argument('--max-iters', type=int, default=None, help='stop each epoch after N iterations')
    return p.parse_args()


def load_info(args):
    with open(os.path.join(args.data, 'info.json')) as f:
        return json.load(f)


def split_subjects(args, info):
    train = sorted(info['split']['train'])
    if args.limit_subjects:
        train = train[:args.limit_subjects]
    val = sorted(random.Random(args.seed).sample(train, args.val_subjects))
    return [s for s in train if s not in val], val, sorted(info['split']['test'])


def build_model(args):
    return create_hourglass_network(len(args.scales), args.num_stacks, inres=args.input_size,
                                    outres=args.heatmap_size, num_channels=args.channels,
                                    bottleneck='mobilenet' if args.mobilenet else 'bottleneck')


def make_dataset(args, subjects, transform):
    return XGazeVPDataset(args.data, subjects=subjects, transform=transform, input_size=args.input_size,
                          heatmap_size=args.heatmap_size, scales=args.scales, rotation=args.rotation)


def _init_worker(_):
    cv2.setNumThreads(1)  # see the OMP_NUM_THREADS note at the top


def make_loader(dataset, args, train):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=train, drop_last=train,
                      num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
                      worker_init_fn=_init_worker)


def autocast(args):
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(args.amp)
    return torch.autocast('cuda', dtype=dtype, enabled=dtype is not None)


def heatmap_loss(outputs, target):
    return sum(F.mse_loss(o.float(), target) for o in outputs)


def predict(model, x, args):
    """Model outputs (list per stack) for x, run in chunks padded to the training batch size.

    MIOpen (the ROCm convolution library) runs a minutes-long kernel search for every new input
    shape, so evaluation reuses the batch shape that training already tuned.
    """
    chunks = []
    for chunk in x.split(args.batch_size):
        n = len(chunk)
        if n < args.batch_size:
            chunk = torch.cat([chunk, chunk.new_zeros(args.batch_size - n, *chunk.shape[1:])])
        with autocast(args):
            outputs = model(chunk)
        chunks.append([o[:n].float() for o in outputs])
    return [torch.cat(stack) for stack in zip(*chunks)]


def predicted_vps(heatmaps, args):
    """Predicted VPs (N, 3) in crop-normalised input coordinates: the highest peak over the scales."""
    vps, peaks = decode_heatmaps(heatmaps, args.scales, args.rotation)         # (N, 1, S, 3), (N, 1, S)
    return np.take_along_axis(vps[:, 0], peaks[:, 0].argmax(-1)[:, None, None], axis=1)[:, 0]


def predicted_gaze(heatmaps, batch, args):
    """Predicted unit gaze directions (N, 3) in camera coordinates.

    Uses only the image and its camera: the VP mapped back to the full image, g = K^-1 v, pointed
    towards the camera (gaze_towards_camera, with the viewing ray through the input centre, i.e.
    the face).
    """
    to_full = np.linalg.inv(normalize_matrix(args.input_size) @ batch['full_to_input'].numpy())
    to_dir = np.linalg.inv(batch['K'].numpy()) @ to_full                      # input coords -> 3D directions
    g = np.einsum('nij,nj->ni', to_dir, predicted_vps(heatmaps, args))
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    ray = to_dir[:, :, 2] * np.sign(to_dir[:, 2:3, 2])                         # input centre, in front of the camera
    return gaze_towards_camera(g, ray)


def gaze_errors_deg(heatmaps, batch, args):
    """Angle (degrees) between predicted and true gaze, (N,) each: (err, line_err).

    err: as directions, with the sign predicted_gaze picks. line_err: without sign, i.e. how far
    the predicted gaze line (the VP) is from the true one.
    """
    cos = (predicted_gaze(heatmaps, batch, args) * batch['gaze'].numpy()).sum(-1)
    return (np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))),
            np.degrees(np.arccos(np.clip(np.abs(cos), 0.0, 1.0))))


@torch.no_grad()
def evaluate(model, loader, args, device):
    model.eval()
    loss_sum, acc_sum, n_batches, errors, line_errors = 0.0, 0.0, 0, [], []
    for it, batch in enumerate(loader):
        if args.max_iters and it >= args.max_iters:
            break
        x = batch['image'].to(device, non_blocking=True)
        y = batch['heatmaps'].to(device, non_blocking=True)
        outputs = predict(model, x, args)
        last = outputs[-1]
        loss_sum += heatmap_loss(outputs, y).item()
        acc_sum += heatmap_mean_accuracy(last, y).item()
        n_batches += 1
        err, line_err = gaze_errors_deg(last.cpu().numpy(), batch, args)
        errors.append(err)
        line_errors.append(line_err)
    errors, line_errors = np.concatenate(errors), np.concatenate(line_errors)
    return {'loss': loss_sum / n_batches, 'heatmap_acc': acc_sum / n_batches,
            'median_err': float(np.median(errors)), 'mean_err': float(errors.mean()),
            'median_line_err': float(np.median(line_errors)), 'mean_line_err': float(line_errors.mean())}


def format_metrics(m):
    return '  '.join(f'{k} {v:.4f}' if 'loss' in k or 'acc' in k else f'{k} {v:.2f}' for k, v in m.items())


def run_evaluation(args, device):
    ckpt = torch.load(args.evaluate, map_location='cpu', weights_only=False)
    restore_run_args(args, ckpt['args'])
    model = build_model(args).to(device)
    model.load_state_dict(ckpt['model'])
    _, val, test = split_subjects(args, load_info(args))
    subjects = val if args.eval_split == 'val' else test
    dataset = make_dataset(args, subjects, 'eval')
    print(f'evaluating {args.evaluate} (epoch {ckpt["epoch"] + 1}) on {args.eval_split}: '
          f'{len(subjects)} subjects, {len(dataset)} samples')
    print(format_metrics(evaluate(model, make_loader(dataset, args, train=False), args, device)))


def train(args, device):
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        restore_run_args(args, ckpt['args'])

    train_subjects, val_subjects, _ = split_subjects(args, load_info(args))
    if args.name is None:
        args.name = (f'gaze_{"m" if args.mobilenet else "b"}_{args.input_size}in_{args.heatmap_size}out_'
                     f'{len(args.scales)}s_{args.num_stacks}n_{args.batch_size}b_{args.channels}c')
    run_dir = os.path.join(args.out, args.name)
    if not args.resume and os.path.exists(os.path.join(run_dir, 'last.pt')):
        raise SystemExit(f'{run_dir} already has a run: continue it with --resume {run_dir}/last.pt '
                         'or choose another --name')
    os.makedirs(run_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    model = build_model(args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_drop, gamma=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp == 'fp16')
    start_epoch, best_err = 0, float('inf')
    if ckpt is not None:
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch, best_err = ckpt['epoch'] + 1, ckpt['best_err']

    train_set = make_dataset(args, train_subjects, 'train')
    val_set = make_dataset(args, val_subjects, 'eval')
    train_loader = make_loader(train_set, args, train=True)
    val_loader = make_loader(val_set, args, train=False)

    print(f'run: {run_dir}')
    print(f'train: {len(train_subjects)} subjects, {len(train_set)} samples | '
          f'val: {len(val_subjects)} subjects ({", ".join(val_subjects)}), {len(val_set)} samples')
    print(f'model: {sum(p.numel() for p in model.parameters()):,} params, {len(args.scales)} '
          f'heatmaps | device {torch.cuda.get_device_name(device)} | amp {args.amp}')
    print(f'epochs {start_epoch + 1}..{args.epochs}, lr {optimizer.param_groups[0]["lr"]:g}, '
          f'drops 10x at epochs {sorted(scheduler.milestones)}')

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(run_dir)
    log_path = os.path.join(run_dir, 'log.csv')
    new_log = not os.path.exists(log_path)

    iters_per_epoch = len(train_loader) if not args.max_iters else min(args.max_iters, len(train_loader))
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t_epoch = t_log = time.time()
        loss_sum, loss_log, n_log = 0.0, 0.0, 0
        for it, batch in enumerate(train_loader):
            if args.max_iters and it >= args.max_iters:
                break
            x = batch['image'].to(device, non_blocking=True)
            y = batch['heatmaps'].to(device, non_blocking=True)
            with autocast(args):
                outputs = model(x)
            loss = heatmap_loss(outputs, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'loss is {loss.item()} at epoch {epoch + 1}, iteration {it}')
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_val = loss.item()
            loss_sum += loss_val
            loss_log += loss_val
            n_log += 1
            step = epoch * iters_per_epoch + it
            if (it + 1) % args.log_every == 0:
                rate = n_log * args.batch_size / (time.time() - t_log)
                print(f'epoch {epoch + 1} [{it + 1}/{iters_per_epoch}] loss {loss_log / n_log:.5f} '
                      f'({rate:.0f} samples/s)', flush=True)
                writer.add_scalar('train/loss', loss_log / n_log, step)
                t_log, loss_log, n_log = time.time(), 0.0, 0

        lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        train_loss = loss_sum / iters_per_epoch
        val = evaluate(model, val_loader, args, device)
        minutes = (time.time() - t_epoch) / 60

        writer.add_scalar('epoch/train_loss', train_loss, epoch + 1)
        writer.add_scalar('epoch/lr', lr, epoch + 1)
        for k, v in val.items():
            writer.add_scalar(f'val/{k}', v, epoch + 1)
        writer.flush()
        row = {'epoch': epoch + 1, 'lr': lr, 'train_loss': train_loss, **{f'val_{k}': v for k, v in val.items()},
               'minutes': minutes}
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new_log:
                w.writeheader()
                new_log = False
            w.writerow(row)

        is_best = val['median_err'] < best_err
        best_err = min(best_err, val['median_err'])
        print(f'== epoch {epoch + 1}/{args.epochs} ({minutes:.1f} min) lr {lr:g} train_loss {train_loss:.5f} | '
              f'val {format_metrics(val)}{"  (best)" if is_best else ""}', flush=True)

        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                 'best_err': best_err, 'val': val, 'args': vars(args)}
        torch.save(state, os.path.join(run_dir, 'last.tmp.pt'))
        os.replace(os.path.join(run_dir, 'last.tmp.pt'), os.path.join(run_dir, 'last.pt'))
        if is_best:
            torch.save(state, os.path.join(run_dir, 'best.pt'))
    writer.close()


def main():
    args = parse_args()
    args.data = os.path.expanduser(args.data)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    if args.evaluate:
        run_evaluation(args, device)
    else:
        train(args, device)


if __name__ == '__main__':
    main()
