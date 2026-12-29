"""Lightweight four-stage encoder-decoder for WCE illumination correction.

Module names are kept identical to the training code so the released checkpoints
load with ``strict=True``. Mapping to the terminology used in the paper:

    LFRM      -> Global-Local Feature Aggregation (GLFA)
    CAB_dsc   -> GLFA global branch (DSC + channel attention + spatial attention)
    MDFSA     -> Multi-Directional Feature Aggregation Block (MDFAB)
    HFE       -> Structure-aware Weighting (SW)
    FreqTanhGate -> Tanh gating inside SW
"""
import torch
import torch.nn.functional as F
from torch import nn


class depthwise_separable_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.depth_conv = nn.Conv2d(ch_in, ch_in, kernel_size=3, padding=1, groups=ch_in)
        self.point_conv = nn.Conv2d(ch_in, ch_out, kernel_size=1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class SALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super().__init__()
        self.max_pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.avg_pool = nn.AvgPool2d(5, stride=1, padding=2)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel, 1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(self.max_pool(x)))


class CAB_dsc(nn.Module):
    def __init__(self, n_feat, reduction, bias):
        super().__init__()
        self.body = nn.Sequential(
            depthwise_separable_conv(n_feat, n_feat),
            nn.ReLU(True),
            depthwise_separable_conv(n_feat, n_feat),
        )
        self.CA = SALayer(n_feat, reduction)
        self.CA_fea = CALayer(n_feat, reduction)
        self.conv = depthwise_separable_conv(n_feat, n_feat)

    def forward(self, x):
        res = self.body(x)
        res = res + self.CA_fea(res) + self.CA(res)
        return self.conv(res)


class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, s_factor):
        super().__init__()
        self.up_R = nn.Sequential(
            nn.Upsample(scale_factor=s_factor, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
        )

    def forward(self, x):
        return self.up_R(x)


class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels, s_factor):
        super().__init__()
        self.down_R = nn.Sequential(
            nn.Upsample(scale_factor=s_factor, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False),
        )

    def forward(self, x):
        return self.down_R(x)


class FreqTanhGate(nn.Module):
    def __init__(self, channels, init_alpha=0.7):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(init_alpha))
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        return x * torch.tanh(self.alpha * self.norm(x))


class MDFSA(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv_3x1 = nn.Conv2d(features, features, (3, 1), padding=(1, 0))
        self.conv_1x3 = nn.Conv2d(features, features, (1, 3), padding=(0, 1))
        self.reduce = nn.Conv2d(features, features, kernel_size=1, bias=False)
        self.act = nn.ReLU(True)

    def forward(self, x):
        return self.act(self.reduce(self.conv_3x1(x) + self.conv_1x3(x)))


class HFE(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.mp = nn.MaxPool2d(5, stride=1, padding=2)
        self.freq_tanh_gate = FreqTanhGate(features)
        self.conv = nn.Conv2d(features, features, 1)

    def forward(self, x):
        return self.freq_tanh_gate(self.conv(self.mp(x))) * x


class LFRM(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.fuse1 = CAB_dsc(features, reduction=16, bias=True)
        self.MDFSA = MDFSA(features)

    def forward(self, x):
        return self.fuse1(x) + self.MDFSA(x)


class EC_MSSCADF(nn.Module):
    """Full network. Expects RGB input in the range [0, 255] and returns RGB in [0, 255]."""

    def __init__(self, in_channels=3, out_channels=3, feature_nums=24):
        super().__init__()
        self.fea_conv = nn.Conv2d(in_channels, feature_nums, kernel_size=3, padding=1)

        self.CA1 = LFRM(feature_nums)
        self.down_1 = DownSample(feature_nums, feature_nums * 2, s_factor=0.5)

        self.CA2 = LFRM(feature_nums * 2)
        self.down_2 = DownSample(feature_nums * 2, feature_nums * 4, s_factor=0.5)

        self.CA3 = LFRM(feature_nums * 4)
        self.down_3 = DownSample(feature_nums * 4, feature_nums * 8, s_factor=0.5)

        self.CA4 = LFRM(feature_nums * 8)
        self.skip4 = HFE(feature_nums * 8)
        self.up_3 = UpSample(feature_nums * 8, feature_nums * 4, s_factor=2)

        self.CA5 = LFRM(feature_nums * 4)
        self.skip3 = HFE(feature_nums * 4)
        self.up_2 = UpSample(feature_nums * 4, feature_nums * 2, s_factor=2)

        self.CA6 = LFRM(feature_nums * 2)
        self.skip2 = HFE(feature_nums * 2)
        self.up_1 = UpSample(feature_nums * 2, feature_nums, s_factor=2)

        self.CA7 = LFRM(feature_nums)
        self.skip1 = HFE(feature_nums)
        self.last_conv = nn.Conv2d(feature_nums, out_channels, kernel_size=3, padding=1)

    def forward(self, inputs):
        # Reflect-pad to a multiple of 8 for the three down-sampling stages; cropped back at the end.
        factor = 8
        _, _, h, w = inputs.shape
        H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
        padh = H - h if h % factor != 0 else 0
        padw = W - w if w % factor != 0 else 0
        inputs = F.pad(inputs, (0, padw, 0, padh), 'reflect')

        illu_x = self.fea_conv(inputs)

        CA1 = self.CA1(illu_x)
        down_1 = self.down_1(CA1)

        CA2 = self.CA2(down_1)
        down_2 = self.down_2(CA2)

        CA3 = self.CA3(down_2)
        down_3 = self.down_3(CA3)

        CA4 = self.CA4(down_3)
        up_3 = self.up_3(CA4 + self.skip4(down_3))

        CA5 = self.CA5(up_3)
        up_2 = self.up_2(CA5 + self.skip3(down_2))

        CA6 = self.CA6(up_2)
        up_1 = self.up_1(CA6 + self.skip2(down_1))

        CA7 = self.CA7(up_1)
        out = self.last_conv(CA7 + self.skip1(illu_x))

        return out[:, :, :h, :w]
