"""PyTorch Dataset of ETH-XGaze face crops with heatmaps of the gaze vanishing point.

The label is one vanishing point, the gaze VP: v = K @ gaze, with gaze = gaze target - face centre
(ETH-XGaze's definition, see face_centres). A VP fixes the gaze only up to sign; see
gaze_towards_camera.

Reads the output of datasets/xgaze_preprocess.py. Augmentation is any torchvision.transforms.v2
pipeline: the dataset passes four reference points through it as KeyPoints, recovers the exact
homography the pipeline applied from where they land, and moves the VP with it (the VP can be far
away or at infinity, so it is not passed as a keypoint itself).

Rules for the transform:
- Geometric ops must be projective (crop, resize, flip, rotation, affine, perspective); elastic
  or other non-linear warps would make the labels wrong.
- It must output an `input_size` x `input_size` image. The stored crops have extra context around
  the face; the default transforms cut the network input as `crop_scale` x the landmark box.
- torchvision moves keypoints within 0.05 px of the image, except RandomHorizontalFlip, which is
  1 px off (at the resolution where it runs). That shifts the VP by a negligible amount; put the
  flip early in the pipeline to keep it smaller still.
"""

import glob
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from utils.diamond_space import generate_heatmaps

DEFAULT_SCALES = (0.03, 0.1, 0.3, 1.0)
DEFAULT_ROTATION = 45.0  # diamond-space rotation in degrees, see utils/diamond_space.py
FACE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xgaze_face_model.txt')
_face_points = None


def face_centres(head_R, head_t):
    """ETH-XGaze's face centre (gaze origin) in camera coordinates, (..., 3) from (..., 3, 3) and (..., 3).

    As in ETH-XGaze's normalisation code: their 3D face model placed with the head pose, then the mean
    of the eye-corner centre (model points 20, 23, 26, 29) and the nose centre (points 15, 19).
    """
    global _face_points
    if _face_points is None:
        _face_points = np.loadtxt(FACE_MODEL)[[20, 23, 26, 29, 15, 19]]
    pts = np.einsum('...ij,kj->...ki', head_R, _face_points) + np.asarray(head_t)[..., None, :]
    return (pts[..., :4, :].mean(-2) + pts[..., 4:, :].mean(-2)) / 2


def gaze_towards_camera(directions, rays):
    """Flip the 3D gaze directions (..., 3) that point away from the camera, i.e. along the viewing rays (..., 3).

    A VP gives the gaze line, not which way along it the person looks. Eyes that can be seen look
    back towards the camera's side, so this picks that direction. It is wrong when the gaze is more
    than 90 deg from the reversed viewing ray: 2.5% of ETH-XGaze crops, all from side cameras.
    """
    dot = (directions * rays).sum(-1, keepdims=True)
    return np.where(dot > 0, -directions, directions)


def _crop_px(info, crop_scale):
    return int(round(info['size'] * crop_scale / info['context']))


def eval_transform(info, input_size=128, crop_scale=1.6):
    """Centre crop of `crop_scale` x the landmark box, resized to the network input."""
    return v2.Compose([v2.CenterCrop(_crop_px(info, crop_scale)), v2.Resize(input_size)])


def train_transform(info, input_size=128, crop_scale=1.6):
    """Default augmentation; rotations and shifts are around the face centre (the stored crop centre)."""
    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(degrees=15, translate=(0.04, 0.04), scale=(0.9, 1.1)),
        v2.RandomPerspective(distortion_scale=0.2, p=0.5),
        v2.CenterCrop(_crop_px(info, crop_scale)),
        v2.Resize(input_size),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    ])


def homography_from_points(src, dst):
    """3x3 homography mapping 4 src points to 4 dst points (both (4, 2))."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def normalize_matrix(input_size):
    """Maps input-image pixels to crop-normalised coordinates (centre 0, edges +-1)."""
    return np.array([[2.0 / input_size, 0, -1.0], [0, 2.0 / input_size, -1.0], [0, 0, 1.0]])


def vps_to_full_image(vps, full_to_input, input_size):
    """Crop-normalised homogeneous VPs (..., 3) -> pixel coordinates in the full original image (..., 2).

    Use the sample's `full_to_input`; VPs at infinity come out as inf.
    """
    M = np.linalg.inv(normalize_matrix(input_size) @ np.asarray(full_to_input, dtype=np.float64))
    v = np.asarray(vps, dtype=np.float64) @ M.T
    with np.errstate(divide='ignore', invalid='ignore'):
        return v[..., :2] / v[..., 2:3]


class XGazeVPDataset(Dataset):
    """Face crops with heatmaps of the gaze vanishing point.

    Args:
        root: output folder of xgaze_preprocess.py.
        split: 'train' or 'test' subjects from info.json's split (ignored if `subjects` is given).
        subjects: explicit list of subjects, e.g. to hold some training subjects out for validation.
        transform: 'eval' (default), 'train', or your own torchvision v2 transform (see module docstring).
        input_size: network input size the transform produces.
        heatmap_size: output heatmap size.
        scales: diamond-space scales (deep_vp default: 0.03, 0.1, 0.3, 1).
        sigma: Gaussian sigma in heatmap pixels (default heatmap_size / 64).
        rotation: diamond-space rotation in degrees; decode with the same value.

    Each sample is a dict:
        image          (3, input_size, input_size) float in [0, 1]
        heatmaps       (len(scales), heatmap_size, heatmap_size), one channel per diamond-space scale
        vp             (3,) homogeneous gaze VP in crop-normalised input coordinates (unit norm)
        gaze           (3,) unit gaze direction in camera coordinates, from the face centre to the target
        full_to_input  (3, 3) maps full-image pixels to input pixels (for vps_to_full_image)
        K              (3, 3) intrinsics of the full image
        face_centre    (3,) gaze origin in camera coordinates (mm)
        gaze_target, subject, frame, cam
    """

    def __init__(self, root, split='train', subjects=None, transform=None, input_size=128, heatmap_size=64,
                 scales=DEFAULT_SCALES, sigma=None, rotation=DEFAULT_ROTATION):
        root = os.path.expanduser(root)
        with open(os.path.join(root, 'info.json')) as f:
            self.info = json.load(f)
        if subjects is None:
            if 'split' in self.info:
                subjects = self.info['split'][split]
            else:
                subjects = [os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(root, 'meta', '*.npz')))]

        self.root = root
        if transform is None or transform == 'eval':
            transform = eval_transform(self.info, input_size)
        elif transform == 'train':
            transform = train_transform(self.info, input_size)
        self.transform = transform
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.scales = tuple(scales)
        self.sigma = sigma
        self.rotation = rotation

        parts, names = [], []
        for s in subjects:
            path = os.path.join(root, 'meta', s + '.npz')
            if not os.path.exists(path):
                raise FileNotFoundError(f'{path} not found - has {s} been preprocessed?')
            with np.load(path) as d:
                parts.append({k: d[k] for k in d.files})
            names += [s] * len(parts[-1]['frame'])
        self.meta = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.subject = np.array(names)

        # gaze direction, then its VP in the stored crop: full_to_crop @ K @ gaze
        self.face_centre = face_centres(self.meta['head_R'], self.meta['head_t'])
        gaze = self.meta['gaze_target'] - self.face_centre
        self.gaze = gaze / np.linalg.norm(gaze, axis=-1, keepdims=True)
        self.crop_vp = np.einsum('nij,nj->ni', self.meta['full_to_crop'] @ self.meta['K'], self.gaze)

        S = self.info['size']
        self._ref = np.array([[S / 4, S / 4], [3 * S / 4, S / 4], [3 * S / 4, 3 * S / 4], [S / 4, 3 * S / 4]],
                             dtype=np.float32)

    def __len__(self):
        return len(self.subject)

    def image_path(self, i):
        return os.path.join(self.root, 'images', self.subject[i],
                            f'{self.meta["frame"][i]:04d}_{self.meta["cam"][i]:02d}.jpg')

    def load_image(self, i):
        """Stored crop i as a uint8 (3, S, S) RGB tensor."""
        # OpenCV rather than torchvision.io: the ROCm torchvision build has no JPEG decoder. Also faster
        # than Pillow here (training loader 401 vs 364 samples/s). In DataLoader workers, call
        # cv2.setNumThreads(1), or every worker starts a thread per core.
        bgr = cv2.imread(self.image_path(i), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.image_path(i))
        return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)

    def __getitem__(self, i):
        image = tv_tensors.Image(self.load_image(i))
        S = self.info['size']
        ref = tv_tensors.KeyPoints(torch.from_numpy(self._ref), canvas_size=(S, S))

        image, ref_out = self.transform(image, ref)
        if tuple(image.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(f'transform produced {tuple(image.shape[-2:])}, expected {self.input_size}')
        if image.dtype == torch.uint8:
            image = v2.functional.to_dtype(image, torch.float32, scale=True)

        crop_to_input = homography_from_points(self._ref, ref_out.numpy())
        full_to_input = crop_to_input @ self.meta['full_to_crop'][i]
        vp = normalize_matrix(self.input_size) @ crop_to_input @ self.crop_vp[i]
        vp /= np.linalg.norm(vp)
        heatmaps = generate_heatmaps(vp[None], self.heatmap_size, self.scales, self.sigma, self.rotation)

        return {
            'image': image.as_subclass(torch.Tensor),
            'heatmaps': torch.from_numpy(heatmaps),
            'vp': torch.from_numpy(vp).float(),
            'gaze': torch.from_numpy(self.gaze[i]),
            'full_to_input': torch.from_numpy(full_to_input),
            'K': torch.from_numpy(self.meta['K'][i]),
            'face_centre': torch.from_numpy(self.face_centre[i]),
            'gaze_target': torch.from_numpy(self.meta['gaze_target'][i]),
            'subject': str(self.subject[i]),
            'frame': int(self.meta['frame'][i]),
            'cam': int(self.meta['cam'][i]),
        }
