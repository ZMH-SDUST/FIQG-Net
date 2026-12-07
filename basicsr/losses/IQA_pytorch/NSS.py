import torch
from torch import nn
from torch.nn import functional as F
from .utils import fspecial_gauss

def gaussian_filter(input, win):
    pad = win.shape[-1] // 2  # 对称padding
    out = F.conv2d(input, win, stride=1, padding=pad, groups=input.shape[1])
    return out


def compute_mscn(X, win, C=1e-2, min_sigma=1e-4):
    mu = gaussian_filter(X, win)
    mu_sq = mu.pow(2)
    sigma_sq = gaussian_filter(X * X, win) - mu_sq
    sigma_sq = torch.clamp(sigma_sq, min=min_sigma**2)
    sigma = torch.sqrt(sigma_sq)
    return (X - mu) / (sigma + C)


def nss_distance(X, Y, win):
    """
    计算两张特征图的 NSS 距离（L2 范数）
    X, Y: [B, C, H, W]
    """
    win = win.to(X.device)
    mscn_X = compute_mscn(X, win)
    mscn_Y = compute_mscn(Y, win)
    # 这里用 L2 作为距离
    dist_map = (mscn_X - mscn_Y).pow(2)
    dist_val = dist_map.mean([1, 2, 3])  # batch 内平均
    return dist_val

class NSSLoss(nn.Module):
    def __init__(self, channels=3, kernel_size=7, sigma=7/6):
        """
        channels: 特征通道数
        """
        super(NSSLoss, self).__init__()
        self.win = fspecial_gauss(kernel_size, sigma, channels)

    def forward(self, X, Y, as_loss=True):
        assert X.shape == Y.shape, "Input tensors must have the same shape"
        if as_loss:
            score = nss_distance(X, Y, win=self.win)
            return score.mean()  # 作为 loss 输出
        else:
            with torch.no_grad():
                score = nss_distance(X, Y, win=self.win)
            return score  # 返回 batch 内每张的 NSS 距离
