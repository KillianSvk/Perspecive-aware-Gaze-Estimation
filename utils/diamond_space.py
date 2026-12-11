"""Diamond-space encoding of vanishing points as heatmaps (port of deep_vp/utils/diamond_space.py).

Vanishing points (VPs) are homogeneous 3-vectors (x, y, w), so points at infinity (w = 0) work.
They are expressed in crop-normalised coordinates: the network input's centre is (0, 0) and its
edges are at +-1, as in deep_vp.

The diamond transform maps the whole projective plane into the diamond |u| + |v| <= 1. Points at
infinity land on the diameter u = 0 (opposite directions on the same point, a VP has no sign). The
horizontal line through the crop centre (y = 0) lands on the diamond's border, where opposite
border points are the same point: a VP crossing that line jumps to the other side of the heatmap.
A scale s first maps vp -> s * vp, so small scales resolve far-away VPs and large scales nearby
ones. Rotated by 45 degrees, the diamond fills a square heatmap.

`rotation` (degrees) turns the VPs about the crop centre before the transform (and back when
decoding), which moves that seam off y = 0. deep_vp has none. The gaze line passes through the face,
i.e. near the crop centre, so gaze along the seam line puts the VP on the seam. On ETH-XGaze gaze
lines point in all image directions (horizontal most often, vertical least), so the rotation matters
little: 6.3% of peaks are < 2 px from the edge at scale 1 with rotation 0, 5.1% with 45, 4.3% with
90. 45 keeps the seam off both horizontal and vertical gaze, the likely dominant directions in
other setups too.

Heatmap layout follows deep_vp: channel = vp_index * len(scales) + scale_index, and the first array
axis of a heatmap is the first heatmap coordinate returned by vp_to_heatmap.
"""

import numpy as np

_R = np.array([[1.0, -1.0], [1.0, 1.0]])
_R_INV = np.linalg.inv(_R)


def _sign(a):
    # sign with sign(0) = +1, which keeps the transform continuous across the axes
    return np.where(a >= 0, 1.0, -1.0)


def _rotate(vp, degrees):
    """Rotate (..., 3) homogeneous points about the origin."""
    if not degrees:
        return vp
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    out = np.array(vp, dtype=np.float64, copy=True)
    out[..., 0] = c * vp[..., 0] - s * vp[..., 1]
    out[..., 1] = s * vp[..., 0] + c * vp[..., 1]
    return out


def diamond_from_vp(vp):
    """(..., 3) homogeneous VPs -> (..., 2) diamond coordinates."""
    vp = np.asarray(vp, dtype=np.float64)
    vp = vp * np.where(vp[..., 2:3] < 0, -1.0, 1.0)  # the formula needs w >= 0
    x, y, w = vp[..., 0], vp[..., 1], vp[..., 2]
    den = _sign(x) * _sign(y) * x + y + _sign(y) * w
    return np.stack([-w, -x], axis=-1) / den[..., None]


def vp_from_diamond(d):
    """(..., 2) diamond coordinates -> (..., 3) homogeneous VPs (w = 0 on the diameter u = 0, y = 0 on the border)."""
    d = np.asarray(d, dtype=np.float64)
    u, v = d[..., 0], d[..., 1]
    return np.stack([v, np.abs(u) + np.abs(v) - 1.0, u], axis=-1)


def vp_to_heatmap(vp, res, scale=1.0, rotation=0.0):
    """(..., 3) homogeneous VPs -> (..., 2) continuous heatmap coordinates in [0, res - 1]."""
    vp = _rotate(np.asarray(vp, dtype=np.float64), rotation)
    vp_scaled = np.concatenate([vp[..., :2] * scale, vp[..., 2:]], axis=-1)
    d = diamond_from_vp(vp_scaled)
    return (d @ _R.T + 1.0) * (res - 1) / 2


def heatmap_to_vp(coords, res, scale=1.0, rotation=0.0):
    """(..., 2) heatmap coordinates -> (..., 3) homogeneous VPs."""
    coords = np.asarray(coords, dtype=np.float64)
    d = (2.0 / (res - 1) * coords - 1.0) @ _R_INV.T
    vp = vp_from_diamond(d)
    return _rotate(np.concatenate([vp[..., :2] / scale, vp[..., 2:]], axis=-1), -rotation)


def generate_heatmaps(vps, res, scales, sigma=None, rotation=0.0):
    """Gaussian target heatmaps for (n, 3) homogeneous VPs -> (n * len(scales), res, res) float32.

    sigma defaults to res / 64 as in deep_vp; each peak has value 1.
    """
    sigma = res / 64 if sigma is None else sigma
    coords = np.stack([vp_to_heatmap(vps, res, s, rotation) for s in scales], axis=1).reshape(-1, 2)  # vp-major
    grid = np.arange(res, dtype=np.float64)
    gi = np.exp(-(grid[None, :] - coords[:, 0:1]) ** 2 / (2 * sigma ** 2))  # first axis
    gj = np.exp(-(grid[None, :] - coords[:, 1:2]) ** 2 / (2 * sigma ** 2))  # second axis
    return (gi[:, :, None] * gj[:, None, :]).astype(np.float32)


def decode_heatmaps(heatmaps, scales, rotation=0.0):
    """Heatmaps (..., n_vps * len(scales), res, res) -> VPs (..., n_vps, len(scales), 3) and peak values (..., n_vps, len(scales)).

    The VP of each channel is the argmax, refined by the weighted mean of its 3x3 neighbourhood.
    Pick one scale per VP afterwards, e.g. the one with the highest peak.
    """
    h = np.asarray(heatmaps, dtype=np.float64)
    *lead, c, res, _ = h.shape
    flat = h.reshape(-1, res, res)
    idx = flat.reshape(len(flat), -1).argmax(axis=1)
    i, j = np.unravel_index(idx, (res, res))
    peaks = flat[np.arange(len(flat)), i, j]

    pad = np.pad(flat, ((0, 0), (1, 1), (1, 1)))
    offs = np.arange(-1, 2)
    win = np.stack([pad[np.arange(len(flat)), i + 1 + di, j + 1 + dj] for di in offs for dj in offs], axis=1)
    win = np.clip(win, 0, None).reshape(-1, 3, 3)
    wsum = win.sum(axis=(1, 2)) + 1e-12
    ci = i + (win.sum(axis=2) * offs).sum(axis=1) / wsum
    cj = j + (win.sum(axis=1) * offs).sum(axis=1) / wsum

    n_scales = len(scales)
    scale_per_channel = np.tile(np.asarray(scales, dtype=np.float64), c // n_scales)
    scale_per_channel = np.tile(scale_per_channel, len(flat) // c)
    coords = np.stack([ci, cj], axis=-1)
    d = (2.0 / (res - 1) * coords - 1.0) @ _R_INV.T
    vp = vp_from_diamond(d)
    vp[:, :2] /= scale_per_channel[:, None]
    vp = _rotate(vp, -rotation)
    shape = (*lead, c // n_scales, n_scales)
    return vp.reshape(*shape, 3), peaks.reshape(shape)
