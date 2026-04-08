# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv

# class ResBlock_s(nn.Module):
#     def __init__(self, in_channels, dim_out, stride=1, negative_slope=0.1):
#         super().__init__()
#
#         self.conv1 = nn.Conv2d(
#             in_channels, dim_out, kernel_size=3,
#             stride=stride, padding=1, bias=False
#         )
#         self.bn1 = nn.BatchNorm2d(dim_out)
#         self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
#
#         self.conv2 = nn.Conv2d(
#             dim_out, dim_out, kernel_size=3,
#             stride=1, padding=1, bias=False
#         )
#         self.bn2 = nn.BatchNorm2d(dim_out)
#         self.shortcut = nn.Sequential()
#
#         # when input/output channels mismatch or stride>1, use 1×1 conv to adjust shortcut dimensions
#         if stride != 1 or in_channels != dim_out:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_channels, dim_out, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(dim_out)  # shortcut only includes conv + BN, no activation function
#             )
#
#     def forward(self, x):
#         identity = self.shortcut(x)
#
#         # first layer：conv→bn→LeakyReLU
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.leaky_relu(out)
#
#         # second layer：conv→bn→LeakyReLU
#         out = self.conv2(out)
#         out = self.bn2(out)
#         out = self.leaky_relu(out)
#
#         out = out + identity
#         return out


class ResBlock_d(nn.Module):
    def __init__(self, in_channels, dim_out, stride=1, negative_slope=0.1):
        super().__init__()

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
        self.conv1 = nn.Conv2d(
            in_channels, dim_out, kernel_size=3,
            stride=stride, padding=1, bias=False
        )

        self.bn2 = nn.BatchNorm2d(dim_out)
        self.conv2 = nn.Conv2d(
            dim_out, dim_out, kernel_size=3,
            stride=1, padding=1, bias=False
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != dim_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, dim_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(dim_out)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.bn1(x)
        out = self.leaky_relu(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.leaky_relu(out)
        out = self.conv2(out)

        out += identity
        return out



class Channel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, groups=dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.gap(x)
        x3 = self.dwconv(x1)
        x5 = self.sigmoid(x3)

        return x5



class Spatial(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, 1, 1, 1)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x2 = self.conv1(x)
        x4 = self.bn(x2)
        x6 = self.sigmoid(x4)

        return x6



# Spatial-Channel Fusion Module
class SCFM_0(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim - dim // 2
        self.two = dim // 2

        self.conv1 = Conv(dim - dim // 2, dim_out, 1, 1)
        self.conv2 = Conv(dim // 2, dim_out, 1, 1)
        self.res1 = ResBlock_d(self.one, self.one)
        self.res2 = ResBlock_d(self.one, dim_out)
        self.spatial = Spatial(dim_out)
        self.channel = Channel(dim_out)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x11 = self.res1(x1)
        x111 = self.res2(x11)
        x22 = self.conv2(x2)
        x33 = self.spatial(x22) * x111
        x44 = self.channel(x111) * x22
        x5 = x33 + x44

        return x5


class SCFM_1(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim // 2
        self.two = dim - dim // 2
        self.conv1 = Conv(dim // 2, dim_out, 1, 1)
        self.conv2 = Conv(dim - dim // 2, dim_out, 1, 1)
        self.res1 = ResBlock_d(self.one, self.one)
        self.res2 = ResBlock_d(self.one, dim_out)
        self.spatial = Spatial(dim_out)
        self.channel = Channel(dim_out)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x11 = self.res1(x1)
        x111 = self.res2(x11)
        x22 = self.conv2(x2)
        x33 = self.spatial(x22) * x111
        x44 = self.channel(x111) * x22
        x5 = x33 + x44

        return x5


class SCFM_2(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim - dim // 2
        self.two = dim // 2

        self.conv1 = Conv(dim - dim // 2, dim_out, 1, 1)
        self.conv2 = Conv(dim // 2, dim_out, 1, 1)
        self.res1 = ResBlock_d(self.one, self.one)
        self.res2 = ResBlock_d(self.one, dim_out)
        self.spatial = Spatial(dim_out)
        self.channel = Channel(dim_out)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x11 = self.res1(x1)
        x111 = self.res2(x11)
        x22 = self.conv2(x2)
        x33 = self.spatial(x22) * x111
        x44 = self.channel(x111) * x22
        x5 = x33 + x44

        return x5


class SCFM_3(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim // 2
        self.two = dim - dim // 2
        self.conv1 = Conv(dim // 2, dim_out, 1, 1)
        self.conv2 = Conv(dim - dim // 2, dim, 1, 1)
        self.conv3 = Conv(dim, dim, 1, 1)
        self.res1 = ResBlock_d(self.one, self.one)
        self.res2 = ResBlock_d(self.one, dim_out)
        self.spatial = Spatial(dim_out)
        self.channel = Channel(dim_out)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x11 = self.res1(x1)
        x111 = self.res2(x11)
        x22 = self.conv2(x2)
        x33 = self.spatial(x22) * x111
        x44 = self.channel(x111) * x22
        x5 = x33 + x44
        x5 = self.conv3(x5)

        return x5