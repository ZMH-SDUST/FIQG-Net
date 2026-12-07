# coding = gbk
import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet34, resnet50
from torchvision import transforms
import torchvision.transforms.functional as TF
import random
from scipy.stats import spearmanr, pearsonr, kendalltau
import numpy as np
from tqdm import tqdm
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
            backbone = resnet50(pretrained=pretrained)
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
#class SoftHist(nn.Module):
#    def __init__(self, bins=16, min_val=0.0, max_val=1.0, patch_size=32):
#        super().__init__()
#        self.bins = bins
#        self.delta = (max_val - min_val) / bins
#        self.patch_size = patch_size
#        centers = torch.linspace(min_val + self.delta/2, max_val - self.delta/2, bins)
#        self.register_buffer('centers', centers.view(1,1,1,1,1,bins))
#    def forward(self, x):
#        B, C, H, W = x.shape
#        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
#       pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
#        if pad_h>0 or pad_w>0:
#            x = F.pad(x, (0,pad_w,0,pad_h))
#            H, W = x.shape[2], x.shape[3]
#        x_patches = x.unfold(2,self.patch_size,self.patch_size).unfold(3,self.patch_size,self.patch_size)
#        patch_mean = x_patches.mean(dim=(-2,-1), keepdim=True).unsqueeze(-1)
#        diff = 1.0 - torch.abs(patch_mean - self.centers)/ (self.delta + 1e-12)
#        diff = diff.clamp(0,1)
#        hist = diff.sum(dim=1).reshape(B,-1,self.bins).mean(dim=1)
#        denom = hist.sum(dim=1, keepdim=True) + 1e-8
#        hist = hist / denom
#        return hist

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
        t = (hf > 0.5).float().mean(dim=[2, 3]).squeeze(1)# threshold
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
        #self.w_t = w_t
        #self.w_tp = w_tp
        #self.w_p = w_p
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
        #t = tex_n # ablation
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
    def __init__(self, in_ch=3, width=256, depth=2,
                 bins=16, hidden=128, use_resnet=True, pretrained=True):
        super().__init__()
        self.struct_branch = StructureBranch(in_ch, width, depth, use_resnet, pretrained=pretrained)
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

    def forward(self, x, gt):
        f_struct = self.struct_branch(x)            # [B, width, Hs, Ws]
        f_struct_pool = self.gap(f_struct)
        mos_struct = self.head_mos_struct(f_struct_pool).squeeze(-1).squeeze(-1)

        blur = self.blur(x).flatten(1)
        tex_score = self.tex(x)
        gate = self.gate(x, gt, blur, tex_score).squeeze()
        #gate = self.gate(x, gt, tex_score).squeeze()
        mos = 1+(mos_struct-1)*(0.8+0.2*gate)
        #mos = mos_struct*(0.8+0.2*gate)
        #print(mos_struct)
        #print(gate)

        return mos

# -----------------------------
# Loss
# -----------------------------
@dataclass
class LossWeights:
    lambda_mos: float = 1.0

class NR_SRIQA_Loss(nn.Module):
    def __init__(self, weights: LossWeights):
        super().__init__()
        self.w = weights
    def forward(self, pred: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        # gt expected shapes: [B] for mos/sf/sn; pred likewise [B]
        l_mos  = F.mse_loss(pred,  gt)
        total = self.w.lambda_mos  * l_mos
        logs = {"L_total": total.item()}
        return total, logs

# -----------------------------
# Dataset
# -----------------------------
class IQADataset(Dataset):
    def __init__(self, csv_path: str, mos_scale: float = 1.0, transform=None):
        self.csv_path = csv_path
        self.df = pd.read_excel(csv_path, sheet_name='Sheet1')
        self.mos_scale = mos_scale
        self.transform = transform
        assert {'SR_Path','MOS','SF','SN','HR_Path'}.issubset(self.df.columns)
    def __len__(self):
        return len(self.df)
    def _image_path(self, stored_path, subdir):
        original = os.fspath(stored_path)
        if os.path.isfile(original):
            return original
        filename = original.replace('\\', '/').rsplit('/', 1)[-1]
        local = os.path.join(os.path.dirname(os.path.abspath(self.csv_path)), subdir, filename)
        if os.path.isfile(local):
            return local
        raise FileNotFoundError(f'Image not found: {original} (also tried {local})')
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self._image_path(row['SR_Path'], 'SR')).convert('RGB')
        ref = Image.open(self._image_path(row['HR_Path'], 'HR')).convert('RGB')
        if self.transform:
            img = self.transform(img)
            ref = self.transform(ref)
        # store labels as scalars (not [1]-shaped tensors)
        mos = float(row['MOS']) / self.mos_scale

        return {"img": img, "ref": ref, "mos": mos}

def getStat(train_data):
    '''
    Compute mean and variance for training data
    :param train_data: 自定义类Dataset(或ImageFolder即可)
    :return: (mean, std)
    '''
    print('Compute mean and variance for training data.')
    print(len(train_data))
    train_loader = DataLoader(
        train_data, batch_size=1, shuffle=False, collate_fn=collate ,num_workers=0,
        pin_memory=True)
    mean1 = torch.zeros(6)
    std1 = torch.zeros(6)
    mean2 = torch.zeros(6)
    std2 = torch.zeros(6)
    i=0
    for X1,X2, _ in train_loader:
        print(i)
        i+=1
        for d in range(3):
            mean1[d] += X1[:, d, :, :].mean()
            std1[d] += X1[:, d, :, :].std()
            mean2[d] += X2[:, d, :, :].mean()
            std2[d] += X2[:, d, :, :].std()
    mean1.div_(len(train_data))
    std1.div_(len(train_data))
    mean2.div_(len(train_data))
    std2.div_(len(train_data))
    return list(mean1.numpy()), list(std1.numpy()), list(mean2.numpy()), list(std2.numpy())


def collate(batch):
    imgs = torch.stack([b['img'] for b in batch], dim=0)
    refs = torch.stack([b['ref'] for b in batch], dim=0)
    mos  = torch.tensor([b['mos'] for b in batch], dtype=torch.float32)

    return imgs, refs, mos

# -----------------------------
# Evaluate
# -----------------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred = []
    all_gt = []
    for imgs, refs,labels in loader:
        imgs = imgs.to(device)
        refs = refs.to(device)
        labels = labels.to(device)
        out = model(imgs,refs)
        # ensure tensors are CPU numpy 1D arrays
        pred = out.detach().cpu().numpy().reshape(-1)
        gt = labels.detach().cpu().numpy().reshape(-1)
        all_pred.append(pred)
        all_gt.append(gt)
    if len(all_pred) == 0:
        return {"SRCC": float('nan'), "PLCC": float('nan'), "KRCC": float('nan'), "RMSE": float('nan')}
    mos_pred = np.concatenate(all_pred, axis=0).ravel()
    mos_gt = np.concatenate(all_gt, axis=0).ravel()
    # handle small sample cases or constant arrays
    try:
        srcc = float(spearmanr(mos_pred, mos_gt)[0])
    except Exception:
        srcc = float('nan')
    try:
        plcc = float(pearsonr(mos_pred, mos_gt)[0])
    except Exception:
        plcc = float('nan')
    try:
        krcc = float(kendalltau(mos_pred, mos_gt)[0])
    except Exception:
        krcc = float('nan')
    rmse = float(np.sqrt(((mos_pred - mos_gt)**2).mean()))
    return {"SRCC": srcc, "PLCC": plcc, "KRCC": krcc, "RMSE": rmse}

# -----------------------------
# Train
# -----------------------------
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)

    mean = [0.19626807, 0.1795438, 0.15205812]
    std  = [0.095049776, 0.08909995, 0.08472371]

    train_tf = transforms.Compose([
        transforms.Resize((768, 768)),
        #transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    val_tf = transforms.Compose([
        transforms.Resize((768, 768)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_ds = IQADataset(args.train_csv, mos_scale=args.mos_scale, transform=train_tf)
    val_ds   = IQADataset(args.val_csv,   mos_scale=args.mos_scale, transform=val_tf)
    test_ds  = IQADataset(args.test_csv,  mos_scale=args.mos_scale, transform=val_tf)
    #print(getStat(train_ds))
    #print(getStat(val_ds))
    #print(getStat(test_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate, pin_memory=True)

    model = Fidelity_gated(in_ch=3, width=args.width, depth=args.depth,
                     bins=16, hidden=args.hidden, use_resnet=True).to(device)

    criterion = NR_SRIQA_Loss(LossWeights(args.lambda_mos))
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=5, gamma=0.5)

    best_val = -1.0
    # main epoch loop with tqdm for ETA and progress
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        # progress bar for batches
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{args.epochs}", unit="it")
        for i, (imgs, refs,labels) in pbar:
            imgs = imgs.to(device)
            refs = refs.to(device)
            labels = labels.to(device)

            out = model(imgs,refs)
            loss,logs = criterion(out, labels)

            optim.zero_grad()
            loss.backward()
            optim.step()

            epoch_loss += loss.item() * imgs.size(0)
            # update tqdm
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        pbar.close()

        epoch_loss /= len(train_loader.dataset)
        # Validation
        val_metrics = evaluate(model, val_loader, device)
        # Test
        test_metrics = evaluate(model, test_loader, device)

        print(f"Epoch {epoch:03d} | Train Loss: {epoch_loss:.4f} | Val SRCC: {val_metrics['SRCC']:.4f}, PLCC: {val_metrics['PLCC']:.4f}, KRCC: {val_metrics['KRCC']:.4f}, RMSE: {val_metrics['RMSE']:.4f}")
        print(f"              Test SRCC: {test_metrics['SRCC']:.4f}, PLCC: {test_metrics['PLCC']:.4f}, KRCC: {test_metrics['KRCC']:.4f}, RMSE: {test_metrics['RMSE']:.4f}")

        # Save by val SRCC
        if val_metrics['SRCC'] > best_val:
            best_val = val_metrics['SRCC']
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best.pth'))
            print(f"  >>> New best model saved (Val SRCC {best_val:.4f})")

        sched.step()

# -----------------------------
# CLI
# -----------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, default='./ISRGen-QA/SRGen-QA_train.xlsx')
    parser.add_argument('--val_csv', type=str, default='./ISRGen-QA/SRGen-QA_val.xlsx')
    parser.add_argument('--test_csv', type=str, default='./ISRGen-QA/SRGen-QA_test.xlsx')
    parser.add_argument('--save_dir', type=str, default='./Fidelity_gated_02gatelatest')#checkpoint
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--mos_scale', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--lambda_mos', type=float, default=1.0)

    args = parser.parse_args()
    train(args)
