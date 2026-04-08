# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


# Grouped Downsampling Convolution
class GDConv(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.conv11 = Conv(dim, dim, 3, 2, 1, g=dim // 2, act=False)
        self.conv22 = Conv(dim, dim_out, 1, 1)

    def forward(self, x):
        x2 = self.conv11(x)
        x2 = self.conv22(x2)
        return x2
