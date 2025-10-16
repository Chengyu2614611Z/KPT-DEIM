# -*- coding: utf-8 -*-
import torch, torch.nn as nn
from torchvision.ops import roi_align
from .roi_kpt_head import KptHead

class RoiKptModule(nn.Module):
    """
    两种用法:
    A) 仅用RGB:  head_in='rgb'，把 ROI RGB 当作输入，KptHead 的 in_ch=3
    B) 用特征图: head_in='feat'，用某层特征 (如 p3 stride=8)，KptHead 的 in_ch=该层C
    """
    def __init__(self, in_ch, mid_ch=128, head_in='feat',
                 out_offset=True, out_jop=True,
                 roi_size=32, spatial_scale_feat=1/8.0):
        super().__init__()
        assert head_in in ['rgb','feat']
        self.head_in = head_in
        self.roi_size = roi_size
        self.spatial_scale_feat = spatial_scale_feat
        self.kpt_head = KptHead(in_ch, mid_ch, out_offset, out_jop)

    @staticmethod
    def build_rois(boxes_list):
        rois=[]
        for bi, b in enumerate(boxes_list):
            if b is None or b.numel()==0: continue
            rois.append(torch.cat([torch.full((b.size(0),1), float(bi), device=b.device), b], dim=1))
        return torch.cat(rois, dim=0) if len(rois) else None

    def forward(self, images, boxes, feat_map=None, topk=32):
        # 1) 截断 topk
        boxes = [(b[:topk] if (b is not None and b.numel()>0) else b) for b in boxes]
        rois = self.build_rois(boxes)
        if rois is None: return None, None, None

        # 2) ROI RGB (0~1)
        roi_rgb = roi_align(images, rois,
                            output_size=(self.roi_size, self.roi_size),
                            spatial_scale=1.0, aligned=True).clamp(0,1)  # [M,3,H,W]

        # 3) ROI 特征 or 直接用 RGB 当“特征”
        if self.head_in=='feat':
            assert feat_map is not None, "feat_map 不能为空 (head_in='feat')"
            roi_feat = roi_align(feat_map, rois,
                                 output_size=(self.roi_size, self.roi_size),
                                 spatial_scale=self.spatial_scale_feat, aligned=True)  # [M,C,H,W]
        else:
            roi_feat = roi_rgb  # in_ch=3

        # 4) 前向
        out = self.kpt_head(roi_feat)
        return out, rois, roi_rgb
