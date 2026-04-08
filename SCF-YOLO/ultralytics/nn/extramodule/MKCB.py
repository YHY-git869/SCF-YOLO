# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


class BasicConv(nn.Module):
    # reusable basic convolution unit in RFB
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU(inplace=False) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class MKCB(nn.Module):
    def __init__(self, dim, act=True):
        super().__init__()
        self.dim = dim
        self.split_dim = dim // 3

        # parallel depthwise convolution branches (3×3/5×5/7×7 kernels, dilation=1, depthwise convolution groups=dim)
        self.branch1 = nn.Sequential(
            BasicConv(dim, dim, kernel_size=3, padding=1, groups=dim, relu=act),  # 3×3 DW
            BasicConv(dim, self.split_dim, kernel_size=1, relu=False)  # 1×1 convolution for dimension reduction
        )
        self.branch2 = nn.Sequential(
            BasicConv(dim, dim, kernel_size=5, padding=2, groups=dim, relu=act),  # 5×5 DW
            BasicConv(dim, self.split_dim, kernel_size=1, relu=False)
        )
        self.branch3 = nn.Sequential(
            BasicConv(dim, dim, kernel_size=7, padding=3, groups=dim, relu=act),  # 7×7 DW
            BasicConv(dim, dim - 2 * self.split_dim, kernel_size=1, relu=False)  # handle cases where channel count is not divisible
        )

        # feature fusion and residual connection
        self.fuse = BasicConv(dim, dim, kernel_size=1, relu=act)
        self.shortcut = BasicConv(dim, dim, kernel_size=1, relu=False)  # Residual shortcut

    def forward(self, x):
        # parallel branches extract multi-scale features
        x1 = self.branch1(x)  # 3×3 receptive field branch
        x2 = self.branch2(x)  # 5×5 receptive field branch
        x3 = self.branch3(x)  # 7×7 receptive field branch

        # concatenate branch features and fuse
        x_cat = torch.cat([x1, x2, x3], dim=1)
        x_fuse = self.fuse(x_cat)

        # residual connection (fused feature + original input shortcut)
        x_short = self.shortcut(x)
        out = x_fuse + x_short
        return out
