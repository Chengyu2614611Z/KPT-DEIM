#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2025/10/16 11:07
# @Author : Oliver Zhu


# -*- coding: utf-8 -*-
import torch, torch.nn as nn, torch.nn.functional as F
from .edge_ops import sobel_xy, unit_vec, principal_dir

def _mesh(H, W, dev):
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
    return yy.float(), xx.float()

def gaussian_2d(H,W,cx,cy,sigma):
    yy, xx = _mesh(H,W,cx.device); xx=xx[None,None,...]; yy=yy[None,None,...]
    dx2=(xx-cx[...,None,None])**2; dy2=(yy-cy[...,None,None])**2
    return torch.exp(-(dx2+dy2)/(2*(sigma[...,None,None]**2+1e-6)))

def relaxed_w(H,W,cx,cy,r_in,r_out):
    yy, xx = _mesh(H,W,cx.device); xx=xx[None,None,...]; yy=yy[None,None,...]
    dist = torch.sqrt((xx-cx[...,None,None])**2+(yy-cy[...,None,None])**2)
    return torch.where(dist<=r_in, torch.ones_like(dist),
           torch.where(dist>=r_out, 0.1*torch.ones_like(dist),
                       1.0 - (dist-r_in)/(r_out-r_in+1e-6)))

class FocalMSE_pix(nn.Module):
    def __init__(self, a_pos=1.0, a_neg=0.5, gamma=2.0):
        super().__init__(); self.a_pos=a_pos; self.a_neg=a_neg; self.g=gamma
    def forward(self, p_sig, tgt):
        diff2=(p_sig-tgt)**2
        w = self.a_pos*torch.pow(tgt.clamp(0,1), self.g) + self.a_neg*torch.pow(1-tgt.clamp(0,1), self.g)
        return w*diff2

class HeatmapWithRWL(nn.Module):
    def __init__(self, a_pos=1.0, a_neg=0.5, gamma=2.0):
        super().__init__(); self.focal=FocalMSE_pix(a_pos,a_neg,gamma)
    def forward(self, pred_heat, cx, cy, sigma, r_in, r_out, H, W):
        tgt = gaussian_2d(H,W,cx,cy,sigma).clamp(0,1)
        w_r = relaxed_w(H,W,cx,cy,r_in,r_out)
        loss = ( self.focal(pred_heat.sigmoid(), tgt) * w_r ).mean()
        return loss, tgt, w_r

class JOPLoss(nn.Module):
    def __init__(self, mag_thresh=0.05, ortho_w=0.2, win=3):
        super().__init__(); self.mt=mag_thresh; self.ow=ortho_w; self.win=win
    def forward(self, jop_pred, roi_rgb, focus_mask=None):
        if jop_pred is None: return roi_rgb.new_tensor(0.0)
        gray = 0.2989*roi_rgb[:,0:1]+0.5870*roi_rgb[:,1:2]+0.1140*roi_rgb[:,2:3]
        gx, gy = sobel_xy(gray); mag = torch.sqrt(gx*gx+gy*gy+1e-6)
        nx_tg, ny_tg = unit_vec(gx, gy)                          # 法向伪监督
        tx_tg, ty_tg = principal_dir(gx, gy, win=self.win)       # 切向伪监督
        tx,ty = unit_vec(jop_pred[:,0:1], jop_pred[:,1:2])
        nx,ny = unit_vec(jop_pred[:,2:3], jop_pred[:,3:4])
        L_t = 1.0 - (tx*tx_tg + ty*ty_tg).abs()
        L_n = 1.0 - (nx*nx_tg + ny*ny_tg).abs()
        L_ortho = (tx*nx + ty*ny).abs()
        Wg = (mag >= self.mt).float()
        W = Wg * focus_mask if focus_mask is not None else Wg
        denom = W.sum()+1e-6
        return (W*(L_t+L_n)).sum()/denom + self.ow*(W*L_ortho).sum()/denom
