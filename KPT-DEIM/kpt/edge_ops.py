#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2025/10/16 11:07
# @Author : Oliver Zhu

# -*- coding: utf-8 -*-
import torch, torch.nn.functional as F

_SX = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).view(1,1,3,3)
_SY = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).view(1,1,3,3)

def sobel_xy(gray: torch.Tensor):
    dev = gray.device
    gx = F.conv2d(gray, _SX.to(dev), padding=1)
    gy = F.conv2d(gray, _SY.to(dev), padding=1)
    return gx, gy

def unit_vec(vx, vy, eps=1e-6):
    n = torch.sqrt(vx*vx + vy*vy + eps)
    return vx/n, vy/n

def principal_dir(gx: torch.Tensor, gy: torch.Tensor, win: int = 3):
    Ix2, Iy2, Ixy = gx*gx, gy*gy, gx*gy
    pad = win//2
    f = torch.ones(1,1,win,win, device=gx.device)/(win*win)
    Sxx = F.conv2d(Ix2, f, padding=pad)
    Syy = F.conv2d(Iy2, f, padding=pad)
    Sxy = F.conv2d(Ixy, f, padding=pad)
    theta = 0.5*torch.atan2(2*Sxy, (Sxx - Syy + 1e-6))
    return torch.cos(theta), torch.sin(theta)
