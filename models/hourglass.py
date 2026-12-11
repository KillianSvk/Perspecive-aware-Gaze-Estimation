"""PyTorch port of the stacked hourglass network from deep_vp.

Source: https://github.com/kocurvik/deep_vp/blob/main/models/hourglass.py
(itself adapted from https://github.com/yuanyuanli85/Stacked_Hourglass_Network_Keras/)

Notes on the port:
- Tensors are NCHW: input (N, 3, H, W), each output (N, num_classes, H_out, W_out).
- forward() returns a list with one heatmap tensor per stack (for intermediate
  supervision); the last element is the final prediction.
- Layer order (conv -> ReLU -> BatchNorm), BatchNorm eps/momentum, weight init
  (glorot_uniform kernels, zero biases) and TF-style 'same' padding of the
  strided 7x7 conv all follow Keras, so converted Keras weights give the same outputs.
- The last stack has no next-stage head convs: they feed no output, so Keras
  drops them from the model and they would only be unused parameters here.
- The training-script helpers (load_model, parse_command_line) are not ported.
"""

import torch
import torch.nn.functional as F
from torch import nn

# Keras BatchNormalization defaults (Keras momentum=0.99 is PyTorch momentum=0.01).
BN_EPS = 1e-3
BN_MOMENTUM = 0.01


def heatmap_mean_accuracy(y_pred, y_gt):
    """Fraction of heatmap channels whose peak (argmax) location matches the ground truth.

    Both tensors are (N, C, H, W). Unlike the Keras version this needs no
    batch/heatmap/scale sizes up front.
    """
    argmax_pred = y_pred.flatten(2).argmax(dim=2)
    argmax_gt = y_gt.flatten(2).argmax(dim=2)
    return (argmax_pred == argmax_gt).float().mean()


def _bn(num_features):
    return nn.BatchNorm2d(num_features, eps=BN_EPS, momentum=BN_MOMENTUM)


class Conv2dSame(nn.Conv2d):
    """Conv2d with TensorFlow 'same' padding, which is asymmetric for strided convs on even inputs."""

    def forward(self, x):
        pads = []
        for size, k, s, d in zip(x.shape[-2:], self.kernel_size, self.stride, self.dilation):
            out_size = -(-size // s)
            total = max((out_size - 1) * s + (k - 1) * d + 1 - size, 0)
            pads.append((total // 2, total - total // 2))
        (top, bottom), (left, right) = pads
        return super().forward(F.pad(x, (left, right, top, bottom)))


class SeparableConv2d(nn.Module):
    """Keras SeparableConv2D: depthwise conv without bias, then a 1x1 pointwise conv with bias."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, padding=kernel_size // 2,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def _conv(in_channels, out_channels, kernel_size, mobile):
    if mobile:
        return SeparableConv2d(in_channels, out_channels, kernel_size)
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)


class Bottleneck(nn.Module):
    """Residual block (`bottleneck_block`, or `bottleneck_mobile` when mobile=True).

    Residual path: 1x1 -> 3x3 -> 1x1 convs with [out/2, out/2, out] channels, each conv -> ReLU -> BN.
    Skip path: identity if the channel counts match, otherwise a 1x1 conv + ReLU (no BN).
    """

    def __init__(self, in_channels, out_channels, mobile=False):
        super().__init__()
        mid = out_channels // 2
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(_conv(in_channels, out_channels, 1, mobile), nn.ReLU())
        self.conv1 = _conv(in_channels, mid, 1, mobile)
        self.bn1 = _bn(mid)
        self.conv2 = _conv(mid, mid, 3, mobile)
        self.bn2 = _bn(mid)
        self.conv3 = _conv(mid, out_channels, 1, mobile)
        self.bn3 = _bn(out_channels)

    def forward(self, x):
        skip = self.skip(x)
        x = self.bn1(F.relu(self.conv1(x)))
        x = self.bn2(F.relu(self.conv2(x)))
        x = self.bn3(F.relu(self.conv3(x)))
        return skip + x


class FrontModule(nn.Module):
    """7x7 conv + 3 bottlenecks; downsamples the input by init_reduction (1, 2 or 4)."""

    def __init__(self, num_channels, mobile, init_reduction=1):
        super().__init__()
        # The front conv is a regular conv even in mobilenet mode, as in the original.
        self.conv = Conv2dSame(3, 64, 7, stride=2 if init_reduction == 4 else 1)
        self.bn = _bn(64)
        self.res1 = Bottleneck(64, num_channels // 2, mobile)
        self.pool = nn.MaxPool2d(2) if init_reduction in (2, 4) else nn.Identity()
        self.res2 = Bottleneck(num_channels // 2, num_channels // 2, mobile)
        self.res3 = Bottleneck(num_channels // 2, num_channels, mobile)

    def forward(self, x):
        x = self.bn(F.relu(self.conv(x)))
        x = self.pool(self.res1(x))
        return self.res3(self.res2(x))


class LeftToRight(nn.Module):
    """`connect_left_to_right`: bottleneck(left) + upsample(right), followed by another bottleneck."""

    def __init__(self, num_channels, mobile):
        super().__init__()
        self.connect = Bottleneck(num_channels, num_channels, mobile)
        self.connect_conv = Bottleneck(num_channels, num_channels, mobile)

    def forward(self, left, right):
        x = self.connect(left) + F.interpolate(right, scale_factor=2, mode='nearest')
        return self.connect_conv(x)


class HourglassModule(nn.Module):
    """A single hourglass with its two heads (`hourglass_module`).

    forward(x) returns (head_next_stage, head_parts). head_next_stage is None
    when has_next_stage=False (the last stack).
    """

    def __init__(self, num_classes, num_channels, mobile, has_next_stage=True):
        super().__init__()

        def block():
            return Bottleneck(num_channels, num_channels, mobile)

        # Left half: f1, f2, f4, f8 at 1, 1/2, 1/4, 1/8 resolution.
        self.l1, self.l2, self.l4, self.l8 = block(), block(), block(), block()
        self.pool = nn.MaxPool2d(2)

        # Bottom (lowest resolution): 3 stacked bottlenecks + a parallel one.
        self.lf8_connect = block()
        self.lf8 = nn.Sequential(block(), block(), block())

        # Right half.
        self.rf4 = LeftToRight(num_channels, mobile)
        self.rf2 = LeftToRight(num_channels, mobile)
        self.rf1 = LeftToRight(num_channels, mobile)

        # Heads use regular convs even in mobilenet mode, as in the original.
        self.head_conv = nn.Conv2d(num_channels, num_channels, 1)
        self.head_bn = _bn(num_channels)
        self.out = nn.Conv2d(num_channels, num_classes, 1)
        self.has_next_stage = has_next_stage
        if has_next_stage:
            self.next_head_conv = nn.Conv2d(num_channels, num_channels, 1)
            self.next_parts_conv = nn.Conv2d(num_classes, num_channels, 1)

    def forward(self, x):
        f1 = self.l1(x)
        f2 = self.l2(self.pool(f1))
        f4 = self.l4(self.pool(f2))
        f8 = self.l8(self.pool(f4))

        rf8 = self.lf8(f8) + self.lf8_connect(f8)
        rf4 = self.rf4(f4, rf8)
        rf2 = self.rf2(f2, rf4)
        rf1 = self.rf1(f1, rf2)

        head = self.head_bn(F.relu(self.head_conv(rf1)))
        head_parts = self.out(head)  # linear activation: intermediate supervision output
        if not self.has_next_stage:
            return None, head_parts
        head_next_stage = self.next_head_conv(head) + self.next_parts_conv(head_parts) + x
        return head_next_stage, head_parts


class HourglassNetwork(nn.Module):
    """Stacked hourglass network (`create_hourglass_network`).

    Args:
        num_classes: number of output heatmap channels.
        num_stacks: number of stacked hourglass modules.
        inres, outres: input and heatmap resolution. Only their ratio is used
            (1, 2 or 4) and picks the downsampling in the front module. The
            network is fully convolutional: any input whose size divided by the
            ratio is a multiple of 8 works.
        num_channels: feature channels inside the hourglasses.
        bottleneck: 'bottleneck' for regular convs or 'mobilenet' for separable convs.
        zero_head: start the heatmap output convs at zero (deep_vp: glorot like the rest). The
            targets are near-zero almost everywhere, so a random head starts ~300x worse than
            predicting zeros, and Adam spent the first epochs only shrinking that noise; on
            ETH-XGaze the network then never found the peaks. Zero init fixed this (memorizing
            256 crops: VP error 55 deg -> 1 deg after 800 steps).
    """

    def __init__(self, num_classes, num_stacks, inres=128, outres=128, num_channels=256,
                 bottleneck='bottleneck', zero_head=True):
        super().__init__()
        self.zero_head = zero_head
        if inres % outres or inres // outres not in (1, 2, 4):
            raise ValueError(f'inres / outres must be 1, 2 or 4, got {inres} / {outres}')
        mobile = bottleneck == 'mobilenet'

        self.front = FrontModule(num_channels, mobile, inres // outres)
        self.stacks = nn.ModuleList(
            HourglassModule(num_classes, num_channels, mobile, has_next_stage=i < num_stacks - 1)
            for i in range(num_stacks)
        )
        self.reset_parameters()

    def reset_parameters(self):
        # Keras defaults: glorot_uniform kernels, zero biases.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.zero_head:
            for stack in self.stacks:
                nn.init.zeros_(stack.out.weight)

    def forward(self, x):
        x = self.front(x)
        if x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError(f'hourglass input size must be divisible by 8, got {tuple(x.shape[-2:])}')
        outputs = []
        for stack in self.stacks:
            x, head_parts = stack(x)
            outputs.append(head_parts)
        return outputs


def create_hourglass_network(num_classes, num_stacks, inres=128, outres=128, num_channels=256,
                             bottleneck='bottleneck', zero_head=True):
    return HourglassNetwork(num_classes, num_stacks, inres=inres, outres=outres,
                            num_channels=num_channels, bottleneck=bottleneck, zero_head=zero_head)


if __name__ == '__main__':
    # deep_vp training defaults: 4 scales x 2 vanishing points, 2 stacks, 128 -> 64.
    for variant in ('bottleneck', 'mobilenet'):
        model = create_hourglass_network(8, 2, inres=128, outres=64, num_channels=256, bottleneck=variant)
        outs = model(torch.randn(2, 3, 128, 128))
        n_params = sum(p.numel() for p in model.parameters())
        print(f'{variant}: {n_params:,} params, outputs {[tuple(o.shape) for o in outs]}')
