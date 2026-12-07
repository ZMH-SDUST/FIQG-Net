import torch
from torchvision import transforms
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio

# ===== 导入PBAN =====
from basicsr.losses.IQA_pytorch.SSIM import SSIM
from basicsr.losses.IQA_pytorch.DISTS import DISTS
from basicsr.losses.IQA_pytorch.FRmodelnew1 import Net as PBAN

# ===== 加载并预处理图片 =====
def load_image(img_path, device):
    transform = transforms.Compose([
        transforms.ToTensor()  # [0,255] -> [0,1]
    ])
    img = Image.open(img_path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)  # (1, C, H, W)
    return img

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 创建模型
    pban = PBAN().to(device)
    ssim = SSIM(channels=3).to(device)
    dists = DISTS().to(device)

    # 2. 加载预训练权重
    weight_path = r"C:/Users/18810/Desktop/PBAN/nriqa/results/FRnewdeHWres12_ISRGenQ.pth"
    checkpoint = torch.load(weight_path, map_location=device)
    pban.load_state_dict(checkpoint['model_state_dict'])
    pban.eval()
    for p in pban.parameters():
        p.requires_grad = False

    # 3. 加载两张图片
    ref_path = r"C:/D/ImageSR/data/LightSR/HR/Set14/x4/comic_HR_x4.png"
    sr_path  = r"C:\D\ImageSR\CAMixerSR-main\codes\results\CAMixerSR_0.50_x4_PBAN\visualization\Set14\comic_LRBI_x4_CAMixerSR_0.50_x4_PBAN.png"
    ref_img = load_image(ref_path, device)
    sr_img  = load_image(sr_path, device)

    # 4. 初始化 PSNR 计算器
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)

    # 5. 计算 PBAN、SSIM、DISTS、PSNR
    with torch.no_grad():
        ssim_score = ssim(sr_img, ref_img, as_loss=False)
        dists_score = dists(sr_img, ref_img, as_loss=False)
        pban_score = pban(sr_img, ref_img, as_loss=False)
        psnr_score = psnr_metric(sr_img, ref_img)

    # 6. 输出结果
    print(f"SSIM perceptual score: {ssim_score.item():.4f}")
    print(f"DISTS perceptual score: {dists_score.item():.4f}")
    print(f"PBAN perceptual score: {pban_score.item():.4f}")
    print(f"PSNR: {psnr_score.item():.4f} dB")

if __name__ == "__main__":
    main()
