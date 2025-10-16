#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2025/10/16 11:07
# @Author : Oliver Zhu

# -*- coding: utf-8 -*-
import torch, torch.nn as nn

class KptHead(nn.Module):
    """
    ROI 条件式关键点头（单关键点：离层点）
    输入: roi_feat [M,C,H,W]  (H=W≈32/48)
    输出: heat [M,1,H,W]；可选 offset [M,2,H,W]；可选 jop [M,4,H,W]
    """
    def __init__(self, in_ch: int, mid_ch: int = 128,
                 out_offset: bool = True, out_jop: bool = True):
        super().__init__()
        self.out_offset, self.out_jop = out_offset, out_jop
        self.trunk = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, 1, 1), nn.ReLU(inplace=True),
        )
        self.head_heat = nn.Conv2d(mid_ch, 1, 1)
        if out_offset: self.head_off = nn.Conv2d(mid_ch, 2, 1)
        if out_jop:    self.head_jop = nn.Conv2d(mid_ch, 4, 1)
        nn.init.normal_(self.head_heat.weight, std=0.001)
        if out_offset:
            nn.init.zeros_(self.head_off.weight); nn.init.zeros_(self.head_off.bias)
        if out_jop:
            nn.init.zeros_(self.head_jop.weight); nn.init.zeros_(self.head_jop.bias)

    def forward(self, roi_feat):
        f = self.trunk(roi_feat)
        out = {"heat": self.head_heat(f)}
        if self.out_offset: out["offset"] = self.head_off(f)
        if self.out_jop:    out["jop"]    = self.head_jop(f)
        return out
