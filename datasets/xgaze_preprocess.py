"""Crop faces from the raw ETH-XGaze images and store them with their camera, head-pose and gaze labels.

The dataset (xgaze_dataset.py) builds the gaze vanishing point from K, full_to_crop, the head pose
(for the face centre) and the gaze target.

Usage:
    python -m datasets.xgaze_preprocess /path/to/xgaze_raw ~/home/school/datasets/xgaze_vp [--workers 8]

Output (re-running skips subjects that are already done):
    info.json                            settings and the train/test split (from xgaze_raw/split.json)
    images/<subject>/<frame>_<cam>.jpg   square face crops, `size` x `size` px
    meta/<subject>.npz                   per-sample labels, one row per crop:
        frame, cam        frame number, camera index
        image_size        (W, H) of the full-resolution image
        K                 (3, 3) camera intrinsics of the full image
        full_to_crop      (3, 3) maps full-image coordinates to crop coordinates (scale + translation)
        head_R, head_t    head rotation (3, 3) and translation (3,) in camera coordinates (mm)
        gaze_target       (3,) gaze point in camera coordinates (mm)
        landmarks         (68, 2) facial landmarks in crop coordinates

Crops are centred on the bounding box of the 68 landmarks and are `context` times its longer side,
so there is room around the face for rotations, shifts and perspective warps during training.

All coordinates are continuous pixel coordinates in which pixel i covers [i, i + 1), torchvision's
convention. ETH-XGaze's calibration and landmarks use OpenCV's (pixel i centred at i) and are
shifted by +0.5 here.

Images from cameras 3, 6 and 13 are stored upside down in the raw data while their labels are for
the upright image, so they are rotated 180 degrees. Their principal point is exactly the image
centre, so K is unchanged by the rotation.
"""

import argparse
import csv
import json
import os
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np

UPSIDE_DOWN_CAMS = (3, 6, 13)
REDUCTION = 4  # decode JPEGs at 1/4 resolution: a face crop is still ~2x larger than `size`
MIN_FACE_PX = 100  # skip samples whose landmark box is smaller than this (full-res px)


def read_cameras(raw_root):
    cams = {}
    calib_dir = os.path.join(raw_root, 'calibration', 'cam_calibration')
    for name in sorted(os.listdir(calib_dir)):
        root = ET.parse(os.path.join(calib_dir, name)).getroot()
        K = np.array(root.find('Camera_Matrix/data').text.split(), dtype=np.float64).reshape(3, 3)
        K[0, 2] += 0.5  # OpenCV -> torchvision pixel convention
        K[1, 2] += 0.5
        size = (int(root.find('image_Width').text), int(root.find('image_Height').text))
        cams[int(name[3:5])] = (K, size)
    return cams


def read_annotations(raw_root, subject):
    rows = {}
    with open(os.path.join(raw_root, 'data', 'annotation_train', subject + '.csv')) as f:
        for row in csv.reader(f):
            rows[(row[0], row[1])] = row
    return rows


def process_subject(job):
    raw_root, out_dir, subject, context, size, quality = job
    cv2.setNumThreads(1)
    meta_path = os.path.join(out_dir, 'meta', subject + '.npz')
    if os.path.exists(meta_path):
        return subject, 0, 0, 'already done'

    cams = read_cameras(raw_root)
    annotations = read_annotations(raw_root, subject)
    img_dir = os.path.join(out_dir, 'images', subject)
    os.makedirs(img_dir, exist_ok=True)

    fields = {k: [] for k in ('frame', 'cam', 'image_size', 'K', 'full_to_crop', 'head_R', 'head_t',
                              'gaze_target', 'landmarks')}
    skipped = 0
    subject_dir = os.path.join(raw_root, 'data', 'train', subject)
    for frame in sorted(os.listdir(subject_dir)):
        for cam_file in sorted(os.listdir(os.path.join(subject_dir, frame))):
            row = annotations.get((frame, cam_file))
            cam = int(cam_file[3:5])
            if row is None or cam not in cams:
                skipped += 1
                continue
            K, (W, H) = cams[cam]

            # EXIF orientation is applied (portrait cameras 4, 5, 8, 9)
            img = cv2.imread(os.path.join(subject_dir, frame, cam_file), cv2.IMREAD_REDUCED_COLOR_4)
            if img is None:
                skipped += 1
                continue
            if cam in UPSIDE_DOWN_CAMS:
                img = cv2.rotate(img, cv2.ROTATE_180)
            h, w = img.shape[:2]
            if (w * REDUCTION, h * REDUCTION) != (W, H):
                skipped += 1
                continue

            values = np.array(row[2:], dtype=np.float64)
            gaze_target, rvec, head_t = values[2:5], values[5:8], values[8:11]
            landmarks = values[11:147].reshape(68, 2) + 0.5
            lo, hi = landmarks.min(0), landmarks.max(0)
            box = (hi - lo).max()
            if not np.isfinite(landmarks).all() or box < MIN_FACE_PX:
                skipped += 1
                continue

            # square crop in reduced-resolution pixels, pasted onto black where it leaves the image
            n = int(round(context * box / REDUCTION))
            centre = (lo + hi) / 2 / REDUCTION
            x0, y0 = (int(round(v - n / 2)) for v in centre)
            canvas = np.zeros((n, n, 3), np.uint8)
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + n, w), min(y0 + n, h)
            if xb > xa and yb > ya:
                canvas[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
            crop = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

            s = size / n
            full_to_crop = np.array([[s / REDUCTION, 0, -x0 * s],
                                     [0, s / REDUCTION, -y0 * s],
                                     [0, 0, 1.0]])
            head_R = cv2.Rodrigues(rvec)[0]

            frame_no = int(frame[5:])
            cv2.imwrite(os.path.join(img_dir, f'{frame_no:04d}_{cam:02d}.jpg'), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, quality])
            for k, v in (('frame', frame_no), ('cam', cam), ('image_size', (W, H)), ('K', K),
                         ('full_to_crop', full_to_crop), ('head_R', head_R), ('head_t', head_t),
                         ('gaze_target', gaze_target),
                         ('landmarks', landmarks @ full_to_crop[:2, :2].T + full_to_crop[:2, 2])):
                fields[k].append(v)

    arrays = {k: np.asarray(v) for k, v in fields.items()}
    tmp_path = meta_path[:-4] + '.tmp.npz'
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, meta_path)
    return subject, len(fields['frame']), skipped, 'ok'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('raw_root', help='ETH-XGaze raw folder (contains calibration/ and data/)')
    parser.add_argument('out_dir', help='output folder')
    parser.add_argument('--context', type=float, default=2.5, help='crop side / longer side of the landmark box')
    parser.add_argument('--size', type=int, default=512, help='stored crop size in px')
    parser.add_argument('--quality', type=int, default=95, help='JPEG quality')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--subjects', nargs='*', help='only these subjects (default: all with images)')
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(os.path.join(out_dir, 'meta'), exist_ok=True)
    info = {'source': os.path.abspath(args.raw_root), 'context': args.context, 'size': args.size,
            'upside_down_cams': list(UPSIDE_DOWN_CAMS),
            'coordinates': 'continuous pixels, pixel i covers [i, i+1)'}
    split_path = os.path.join(args.raw_root, 'split.json')
    if os.path.exists(split_path):
        with open(split_path) as f:
            info['split'] = json.load(f)

    info_path = os.path.join(out_dir, 'info.json')
    if os.path.exists(info_path):
        with open(info_path) as f:
            old = json.load(f)
        if (old['context'], old['size']) != (args.context, args.size):
            raise SystemExit(f'{out_dir} was made with context={old["context"]}, size={old["size"]}; '
                             'use another output folder')
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=1)

    subjects = args.subjects or sorted(os.listdir(os.path.join(args.raw_root, 'data', 'train')))
    jobs = [(args.raw_root, out_dir, s, args.context, args.size, args.quality) for s in subjects]
    start, total = time.time(), 0
    with Pool(args.workers) as pool:
        for i, (subject, n, skipped, status) in enumerate(pool.imap_unordered(process_subject, jobs), 1):
            total += n
            print(f'[{i}/{len(jobs)}] {subject}: {status}, {n} crops, {skipped} skipped '
                  f'({time.time() - start:.0f}s)', flush=True)
    print(f'done: {total} new crops in {out_dir}')


if __name__ == '__main__':
    main()
