# coding = gbk
import torch
import torch.nn as nn
from torchvision.models import resnet34, resnet50
from pytorch_msssim import ms_ssim,ssim

def compute_fidelity(x, y):
    # x, y: [B,3,H,W], range [0,1]
    # 返回 [B,1]
    return ssim(x, y, data_range=1.0, size_average=False).unsqueeze(1)

# -----------------------------
# Model blocks
# -----------------------------
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, d=1, groups=1, act=True):
        super().__init__()
        if p is None:
            p = (k // 2) * d
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class SE(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(ch, ch // r, 1), nn.SiLU(inplace=True),
            nn.Conv2d(ch // r, ch, 1), nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(self.pool(x))
        return x * w

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch=None, se=True, dilation=1):
        super().__init__()
        out_ch = out_ch or in_ch
        self.conv1 = ConvBNAct(in_ch, out_ch, k=3, d=dilation)
        self.conv2 = ConvBNAct(out_ch, out_ch, k=3, d=dilation, act=False)
        self.se = SE(out_ch) if se else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.shortcut = ConvBNAct(in_ch, out_ch, k=1, act=False) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        y = self.conv2(self.conv1(x))
        y = self.se(y)
        return self.act(self.shortcut(x) + y)


# -----------------------------
# StructureBranch
# -----------------------------
class StructureBranch(nn.Module):
    def __init__(self, in_ch=3, width=256, depth=2, use_resnet=True, pretrained=True):
        super().__init__()
        self.use_resnet = use_resnet
        self.pretrained = pretrained
        if self.use_resnet:
            print('use pretrained resnet')
            backbone = resnet50(pretrained=True)
            for param in backbone.conv1.parameters():
               param.requires_grad = True
            for param in backbone.bn1.parameters():
               param.requires_grad = True
            for param in backbone.layer1.parameters():
               param.requires_grad = True
           # 不冻结 layer2（参与训练）
            for param in backbone.layer2.parameters():
               param.requires_grad = True
            for param in backbone.layer3.parameters():
               param.requires_grad = True
            for param in backbone.layer4.parameters():
               param.requires_grad = True
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3
            )
            self.out_ch = width
            # note: we treat final width as 'width' (not forcing 256)
        else:
            channels = [in_ch, 32, 64, 128, width]
            layers = []
            for i in range(len(channels)-1):
                layers.append(ResidualBlock(channels[i], channels[i+1], se=True))
            for _ in range(depth):
                layers.append(ResidualBlock(width, width, se=True))
            self.stem = nn.Sequential(*layers)
            self.out_ch = width
        self.se = SE(self.out_ch)
    def forward(self, x):
        x_in = x
        f = self.stem(x_in)
        #f = self.se(f)
        return f

# -----------------------------
# Texture branch (高频 inplace + SoftHist)
# -----------------------------

class TextureBranch(nn.Module):
    def __init__(self, bins=16, patch_size=32):
       super().__init__()
       self.lap = nn.Conv2d(3, 3, 3, padding=1, groups=3, bias=False)
       lap_kernel = torch.tensor(
            [[0, 1, 0],
             [1, -4, 1],
             [0, 1, 0]],
            dtype=torch.float32
        )
       with torch.no_grad():
            self.lap.weight.copy_(
                lap_kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
            )
       self.lap.weight.requires_grad_(False)
       self.bins = bins

    def forward(self, x):
        # x: [B,3,H,W] in [0,1]
        hf = self.lap(x).abs()
        hf = hf.mean(dim=1, keepdim=True)
        hf = hf / (hf.amax(dim=[2, 3], keepdim=True) + 1e-6)
        t = (hf > 0.1).float().mean(dim=[2, 3]).squeeze(1)# [B,bins]
        return t

# -----------------------------
# Blur estimator
# -----------------------------
class BlurEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.lap = nn.Conv2d(3, 3, 3, padding=1, bias=False, groups=3)
        lap_kernel = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32)
        self.lap.weight.data = lap_kernel.view(1,1,3,3).repeat(3,1,1,1)
        self.lap.weight.requires_grad_(False)
    def forward(self, x):
        hf = self.lap(x)
        return hf.abs().mean(dim=[1,2,3], keepdim=True)


class RunningNorm(nn.Module):
    def __init__(self, momentum=0.99, eps=1e-6):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('var', torch.ones(1))
        self.initialized = False

    def forward(self, x):
        if self.training:
            cur_mean = x.mean()
            cur_var  = x.var(unbiased=False)

            if not self.initialized:
                self.mean.copy_(cur_mean)
                self.var.copy_(cur_var)
                self.initialized = True
            else:
                self.mean.mul_(self.momentum).add_(cur_mean * (1 - self.momentum))
                self.var.mul_(self.momentum).add_(cur_var * (1 - self.momentum))

        x_norm = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.sigmoid(x_norm)  # 映射到 [0,1]

# -----------------------------
# Fidelity Gate
# -----------------------------
class FidelityGate(nn.Module):
    def __init__(self, w_t=1.0, w_tp=1.0, w_p=1.0, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.tex_norm = RunningNorm()
        self.blur_norm = RunningNorm()
        self.norm = RunningNorm()
        self.learnable_weight = nn.Parameter(torch.tensor(1.0))


    def forward(self, sr, hr, blur, tex): #ablation remove blur/tex
        # fidelity ∈ [0,1]
        p = compute_fidelity(sr, hr).squeeze(-1)

        with torch.no_grad():
            tex_n = self.tex_norm(tex).squeeze(-1)
            blur_n = self.blur_norm(blur).squeeze(-1)

        # 纹理显著性（已是 [0,1]）
        t = tex_n * blur_n
        t = self.learnable_weight * t

        # gate logits（不做符号对称）
        z = (
             t+              # 纹理本身（假纹理也可能加分）
             (t * p)
             -(1.0 - p)        # 低保真抑制
        )

        #gate = torch.sigmoid(z)  # ∈ [0,1]
        gate = z
        return gate




# -----------------------------
# Fidelity_gated FR model
# -----------------------------
class Fidelity_gated(nn.Module):
    def __init__(self, in_ch=3, width=1024, depth=2,
                 bins=16, hidden=128, use_resnet=True):
        super().__init__()
        self.struct_branch = StructureBranch(in_ch, width, depth, use_resnet)
        self.gap = nn.AdaptiveAvgPool2d((2,2))
        self.head_mos_struct = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width*4, width), nn.Dropout(0.3),
            nn.Linear(width, hidden), nn.Dropout(0.3),
            nn.Linear(hidden, hidden//4), nn.Linear(hidden//4, 1)
        )
        self.tex = TextureBranch(bins)
        self.blur = BlurEstimator()
        self.gate = FidelityGate()

    def forward(self, x, gt, as_loss = False):
        f_struct = self.struct_branch(x)            # [B, width, Hs, Ws]
        f_struct_pool = self.gap(f_struct)
        mos_struct = self.head_mos_struct(f_struct_pool).squeeze(-1).squeeze(-1)
        blur = self.blur(x).flatten(1)
        tex_score = self.tex(x)
        gate = self.gate(x, gt, blur, tex_score).squeeze()
        mos = 1+(mos_struct-1)*(0.8+0.2*gate)
        loss = torch.sigmoid(3 - mos).mean()

        return loss if as_loss else mos.detach()


if __name__ == "__main__":
    x1 = torch.randn(2, 3, 512, 512)
    x2 = torch.randn(2, 3, 512, 512)
    model = Fidelity_gated()
    out = model(x1, x2)
    print(out.size())  # 预期输出 [2]
