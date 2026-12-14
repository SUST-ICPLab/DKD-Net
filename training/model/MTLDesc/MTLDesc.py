# training/model/MTLDesc/MTLDesc.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from training.model.MTLDesc.vit.vit_seg_modeling import PatchTransfomer


class MTLDesc(nn.Module):
    """
    Backbone: 输入 3 通道整图，输出:
      - heatmap:   (B,1,h,w)    （和 c3 的空间尺寸一致）
      - descriptor:(B,128,h,w)  （密集描述子图）
      - attmap:    (B,1,h,w)
    其中 h,w ~= 输入的 1/4（因为下采样 2×2 三次后，用 c3 的尺寸为基准）
    """
    def __init__(self, patch_mode: bool = False):
        super(MTLDesc, self).__init__()
        self.patch_mode = patch_mode  # patch 模式会跳过 Transformer 以减负

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Shared Encoder
        self.conv1a = nn.Conv2d(3, 64,  kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        self.conv2a = nn.Conv2d(64, 64,  kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(64, 64,  kernel_size=3, stride=1, padding=1)

        self.conv3a = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(128, 128,kernel_size=3, stride=1, padding=1)

        self.conv4a = nn.Conv2d(128, 128,kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(128, 128,kernel_size=3, stride=1, padding=1)

        # Heatmaps
        self.heatmap1 = nn.Conv2d(64,  1, kernel_size=3, stride=1, padding=1)
        self.heatmap2 = nn.Conv2d(64,  1, kernel_size=3, stride=1, padding=1)
        self.heatmap3 = nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)
        self.heatmap4 = nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)

        # 融合权重
        self.fuse_weight_1 = nn.Parameter(torch.tensor([0.1], dtype=torch.float))
        self.fuse_weight_2 = nn.Parameter(torch.tensor([0.2], dtype=torch.float))
        self.fuse_weight_3 = nn.Parameter(torch.tensor([0.3], dtype=torch.float))
        self.fuse_weight_4 = nn.Parameter(torch.tensor([0.4], dtype=torch.float))

        self.scalemap = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1)
        self.active = F.softplus

        # 卷积分支（把 384ch 压到 128ch）
        self.conv_des   = nn.Conv2d(384, 128, kernel_size=1, stride=1, padding=0)
        self.conv_des_1 = nn.Conv2d(128, 32,  kernel_size=3, stride=1, padding=1, dilation=1)
        self.conv_des_2 = nn.Conv2d(128, 32,  kernel_size=3, stride=1, padding=6, dilation=6)
        self.conv_des_3 = nn.Conv2d(128, 32,  kernel_size=3, stride=1, padding=12, dilation=12)
        self.conv_des_4 = nn.Conv2d(128, 32,  kernel_size=3, stride=1, padding=18, dilation=18)

        # 仅非 patch 模式启用的全局上下文分支
        if not self.patch_mode:
            self.transfomer = PatchTransfomer(img_size=64, in_channels=128)
            self.adapool    = nn.AdaptiveAvgPool2d((64, 64))
            self.mask       = nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)

        # init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # Encoder
        x = self.relu(self.conv1a(x))
        c1 = self.relu(self.conv1b(x))  # 64
        c2 = self.pool(c1); c2 = self.relu(self.conv2a(c2)); c2 = self.relu(self.conv2b(c2))  # 64
        c3 = self.pool(c2); c3 = self.relu(self.conv3a(c3)); c3 = self.relu(self.conv3b(c3))  # 128
        c4 = self.pool(c3); c4 = self.relu(self.conv4a(c4)); c4 = self.relu(self.conv4b(c4))  # 128

        # Heatmap（与 c3 对齐）
        des_size = c3.shape[2:]
        heatmap1 = self.heatmap1(c1)
        heatmap1 = F.interpolate(heatmap1, des_size, mode='bilinear', align_corners=False)  # ← 新增
        heatmap2 = F.interpolate(self.heatmap2(c2), des_size, mode='bilinear', align_corners=False)
        heatmap3 = F.interpolate(self.heatmap3(c3), des_size, mode='bilinear', align_corners=False)
        heatmap4 = F.interpolate(self.heatmap4(c4), des_size, mode='bilinear', align_corners=False)
        heatmap = (self.fuse_weight_1 * heatmap1
                   + self.fuse_weight_2 * heatmap2
                   + self.fuse_weight_3 * heatmap3
                   + self.fuse_weight_4 * heatmap4)

        # 融合多层卷积特征到 384ch
        c1_up = F.interpolate(c1, des_size, mode='bilinear', align_corners=False)
        c2_up = F.interpolate(c2, des_size, mode='bilinear', align_corners=False)
        c4_up = F.interpolate(c4, des_size, mode='bilinear', align_corners=False)
        feat  = torch.cat((c1_up, c2_up, c3, c4_up), dim=1)  # (B,384,h,w)

        # attention map
        attmap = self.active(self.scalemap(torch.mean(feat, dim=1, keepdim=True)))

        # 描述子（128ch）
        if self.patch_mode:
            descriptor = self.conv_des(feat)
        else:
            top  = self.adapool(c4)               # (B,128,64,64)
            mask = self.relu(self.mask(top))      # (B,1,64,64)
            avg  = self.transfomer(top)           # (B,384,64,64)
            avg  = F.interpolate(avg, des_size, mode='bilinear', align_corners=False)
            mask = F.interpolate(mask, des_size, mode='bilinear', align_corners=False)
            descriptor = self.conv_des(feat) + avg * mask

        # ASPP-like refine
        d1 = self.conv_des_1(descriptor)
        d2 = self.conv_des_2(descriptor)
        d3 = self.conv_des_3(descriptor)
        d4 = self.conv_des_4(descriptor)
        descriptor = descriptor + torch.cat((d1, d2, d3, d4), dim=1)  # (B,128,h,w)

        return heatmap, descriptor, attmap


# ------------------ 接口 A：Per-Patch（备选） ------------------ #
class MTLDescPatchAdapter(nn.Module):
    """把 MTLDesc 封装为 patch 描述子接口: (B,1/3,32,32) -> (B,128)"""
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model.eval()
        for p in self.base.parameters():
            p.requires_grad = False
        self.is_dense = False  # 供上层判断接口类型

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"expected 4D tensor, got {tuple(x.shape)}")
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        _, desc_map, _ = self.base(x)  # (B,128,h,w)
        if desc_map.dim() == 4:
            desc = desc_map.mean(dim=(2, 3))  # GAP
        else:
            desc = desc_map
        return F.normalize(desc, p=2, dim=1)


# ------------------ 接口 B：Dense（本次使用） ------------------ #
class MTLDescDenseSampler(nn.Module):
    """
    整图一次前向，返回关键点处的描述子:
      forward(image, kpts_xy) -> (N,128)
      - image: (1,1,H,W) 或 (1,3,H,W)
      - kpts_xy: (N,2)，原图坐标 (x,y)
    内部：一次前向得到 desc_map(1,128,h,w)，按步长/尺寸把 (x,y) 映射到 desc_map 上双线性采样。
    """
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model.eval()
        for p in self.base.parameters():
            p.requires_grad = False
        self.is_dense = True   # 供上层判断接口类型

    @torch.no_grad()
    def forward(self, image: torch.Tensor, kpts_xy: torch.Tensor) -> torch.Tensor:
        """
        image: (1,1/3,H,W), kpts_xy: (N,2) in pixel coords of input image
        """
        if image.dim() != 4 or image.size(0) != 1:
            raise ValueError(f"expected image shape (1,C,H,W), got {tuple(image.shape)}")
        if image.size(1) == 1:
            image = image.repeat(1, 3, 1, 1)

        # Dense descriptor map
        _, desc_map, _ = self.base(image)   # (1,128,h,w)
        _, C, h, w = desc_map.shape

        # 将原图坐标映射到 desc_map 坐标
        H, W = image.shape[-2:]
        # 更稳妥的比例（不假设固定 1/4）：按实际尺寸换算
        scale_x = (w - 1) / (W - 1) if W > 1 else 1.0
        scale_y = (h - 1) / (H - 1) if H > 1 else 1.0
        xs = kpts_xy[:, 0].to(desc_map.device) * scale_x
        ys = kpts_xy[:, 1].to(desc_map.device) * scale_y

        # 归一化到 [-1,1] 坐标系（align_corners=True）
        grid_x = xs / (w - 1) * 2 - 1
        grid_y = ys / (h - 1) * 2 - 1
        grid   = torch.stack([grid_x, grid_y], dim=-1).view(1, -1, 1, 2)  # (1,N,1,2)

        # 双线性采样: 输出 (1,C,N,1) -> (N,C)
        sampled = F.grid_sample(desc_map, grid, mode='bilinear',
                                align_corners=True)  # (1, C, N, 1)
        desc = sampled.squeeze(0).squeeze(-1).transpose(0, 1)  # (N,128)
        return F.normalize(desc, p=2, dim=1)


# ------------------ 权重前缀清洗 & 工厂函数 ------------------ #
def _remap_state_dict(state_dict: dict) -> dict:
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module.corner_detector."):
            k = k.replace("module.corner_detector.", "")
        elif k.startswith("corner_detector."):
            k = k.replace("corner_detector.", "")
        elif k.startswith("module."):
            k = k.replace("module.", "")
        new_state_dict[k] = v
    return new_state_dict


def build_mtldesc_patch_descriptor(ckpt_path: str, device: torch.device,
                                   strict: bool = False, do_remap: bool = True) -> nn.Module:
    base = MTLDesc(patch_mode=True)  # patch 下跳过 Transformer
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"MTLDesc checkpoint not found: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    if do_remap:
        state = _remap_state_dict(state)
    base.load_state_dict(state, strict=strict)
    base.eval().to(device)
    return MTLDescPatchAdapter(base).eval().to(device)


def build_mtldesc_dense_descriptor(ckpt_path: str, device: torch.device,
                                   strict: bool = False, do_remap: bool = True) -> nn.Module:
    base = MTLDesc(patch_mode=False)  # 整图：启用 Transformer 分支
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"MTLDesc checkpoint not found: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    if do_remap:
        state = _remap_state_dict(state)
    base.load_state_dict(state, strict=strict)
    base.eval().to(device)
    return MTLDescDenseSampler(base).eval().to(device)


# ------------------ 本文件自检 ------------------ #
if __name__ == "__main__":
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    H, W = 480, 640
    # Dense 测试
    dense = build_mtldesc_dense_descriptor("dummy.pt", dev) if False else MTLDescDenseSampler(MTLDesc().to(dev))
    img = torch.randn(1, 1, H, W, device=dev)
    kpts = torch.tensor([[100.5, 120.5], [300.0, 200.0]], device=dev)
    with torch.no_grad():
        y = dense(img, kpts)
    print('dense:', y.shape)  # (N,128)
