import os
import numpy as np
from PIL import Image
import torch
#import lpips
from skimage.metrics import peak_signal_noise_ratio as psnr
from IQA_pytorch.SSIM import SSIM
from IQA_pytorch.DISTS import DISTS
from IQA_pytorch.PFIQA import PFIQA
from IQA_pytorch.FRmodelnew1 import Net as PBAN
from IQA_pytorch.FGSRQA import Fidelity_gated as FGSRQA
from tqdm import tqdm
from torchvision import transforms

def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img),img

def to_tensor(img, norm01=True):
    """ [H,W,C] -> [1,C,H,W], normalized tensor """
    t = torch.from_numpy(img).permute(2,0,1).float()
    if norm01:
        t = t / 255.0
    return t.unsqueeze(0).cuda()

def main(ref_dir, dist_dir, out_txt="results.txt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load models
    #lpips_model = lpips.LPIPS(net='vgg').to(device).eval()
    ssim = SSIM(channels=3).to(device).eval()
    dists = DISTS().to(device).eval()
    pfiqa = PFIQA().to(device).eval()
    pban = PBAN().to(device)
    fgsrqa = FGSRQA().to(device)
    weight_path = r"C:/Users/18810/Desktop/PBAN/nriqa/results/FRnewdeHWres12_ISRGenQ.pth"
    weight_path_fgsrqa = r"C:\Users\18810\Desktop\SR优化\MySFSN\Fidelity_gated_02gatelatest\best.pth"
    checkpoint = torch.load(weight_path, map_location=device)
    checkpoint_fgsrqa = torch.load(weight_path_fgsrqa, map_location=device)
    pban.load_state_dict(checkpoint['model_state_dict'])
    pban.eval().to(device)
    fgsrqa.load_state_dict(checkpoint_fgsrqa,strict=True)
    fgsrqa.eval().to(device)
    for p in pban.parameters():
        p.requires_grad = False
    for f in fgsrqa.parameters():
        f.requires_grad =  False

    ref_list = sorted(os.listdir(ref_dir), key=lambda x: int(x.split('_')[0]))
    #ref_list = sorted(os.listdir(ref_dir))
    dist_list = sorted(os.listdir(dist_dir))
    assert len(ref_list) == len(dist_list), "文件数量不一致"

    results = []
    for rname, dname in tqdm(list(zip(ref_list, dist_list)), desc="Evaluating", ncols=80):
        rimg,orimg = load_image(os.path.join(ref_dir, rname))
        dimg,odimg = load_image(os.path.join(dist_dir, dname))
        assert rimg.shape == dimg.shape, f"{rname} 和 {dname} 尺寸不一致"

        mean = [0.19626807, 0.1795438, 0.15205812]
        std = [0.095049776, 0.08909995, 0.08472371]
        val_tf = transforms.Compose([
            transforms.Resize((768, 768)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

        # ---- 转 tensor ----
        r_t01 = to_tensor(rimg, norm01=True)   # [0,1] -> SSIM/DISTS/PFIQA/PBAN
        d_t01 = to_tensor(dimg, norm01=True)
        r_t02 = val_tf(orimg).to(device).unsqueeze(0)    # [0,1] -> FG-SRQA
        d_t02 = val_tf(odimg).to(device).unsqueeze(0)
        #r_tlp = (r_t01*2 - 1).to(device)       # [-1,1] -> LPIPS
        #d_tlp = (d_t01*2 - 1).to(device)

        # PSNR (用numpy，float64输入)
        psnr_val = psnr(rimg, dimg, data_range=255)

        # 其它指标 (GPU)
        with torch.no_grad():
            ssim_val = ssim(d_t01, r_t01, as_loss=False).item()
            dists_val = dists(d_t01, r_t01, as_loss=False).item()
            pfiqa_val = pfiqa(d_t01, r_t01, as_loss=False).item()
            pban_val = pban(d_t02, r_t02, as_loss=False).item()
            #lpips_val = lpips_model(d_tlp, r_tlp).item()
            fgsrqa_val = fgsrqa(d_t02, r_t02, as_loss=False).item()

        results.append((rname, psnr_val, ssim_val, dists_val, pfiqa_val, pban_val, fgsrqa_val))

    # convert to array for stats
    psnr_vals = np.array([x[1] for x in results])
    ssim_vals = np.array([x[2] for x in results])
    dists_vals = np.array([x[3] for x in results])
    pfiqa_vals = np.array([x[4] for x in results])
    pban_vals = np.array([x[5] for x in results])
    fgsrqa_vals = np.array([x[6] for x in results])

    with open(out_txt, "w") as f:
        for rname, psnr_val, ssim_val, dists_val, pfiqa_val, pban_val, fgsrqa_val in results:
            f.write(f"{rname}\tPSNR: {psnr_val:.4f}\tSSIM: {ssim_val:.4f}\tDISTS: {dists_val:.4f}\tPFIQA: {pfiqa_val:.4f}\tPBAN: {pban_val:.4f}\tFG-SRQA: {fgsrqa_val:.4f}\n")

        f.write("\n=== Summary ===\n")
        f.write(f"PSNR mean={psnr_vals.mean():.4f}, std={psnr_vals.std():.4f}\n")
        f.write(f"SSIM mean={ssim_vals.mean():.4f}, std={ssim_vals.std():.4f}\n")
        #f.write(f"LPIPS mean={lpips_vals.mean():.4f}, std={lpips_vals.std():.4f}\n")
        f.write(f"DISTS mean={dists_vals.mean():.4f}, std={dists_vals.std():.4f}\n")
        f.write(f"PFIQA mean={pfiqa_vals.mean():.4f}, std={pfiqa_vals.std():.4f}\n")
        f.write(f"PBAN mean={pban_vals.mean():.4f}, std={pban_vals.std():.4f}\n")
        f.write(f"FG-SRQA mean={fgsrqa_vals.mean():.4f}, std={fgsrqa_vals.std():.4f}\n")

    print(f"完成！结果已保存到 {out_txt}")

if __name__ == "__main__":
    ref_dir = "C:/D/ImageSR/data/LightSR/HR/B100/x4"
    dist_dir = "C:\D\ImageSR\BFSR-main\LINF-LP\sample\Original-edsr-linf-LP-B100-4xSR"
    main(ref_dir, dist_dir, "C:/Users/18810\Desktop\SR优化\MySFSN\optimization_results/LINF_x4_Original_B100_metrics.txt")

#C:/D/ImageSR/data/LightSR/HR/B100/x4
#C:/D/ImageSR/data/DIV2K/DIV2K_valid_HR