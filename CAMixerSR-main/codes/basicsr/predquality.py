import os
import torch
from PIL import Image
from torchvision import transforms
from basicsr.losses.IQA_pytorch.DISTS import DISTS

# 文件夹路径（请根据实际情况修改）
results_dir = 'C:/D/ImageSR/CAMixerSR-main/codes/results/CAMixerSR_0.50_x4_orgtest/visualization/B100/'  # eg. contains: 3096_LRBI_x4_CAMixerSR_0.50_x4_DF2K.png
gt_dir = 'C:/D/ImageSR/data/LightSR/HR/B100/x4/'            # eg. contains: 3096_HR_x4.png

mean = [0.45175493, 0.45306018, 0.37391272]
std = [0.09589117, 0.08915779, 0.08248971]
# 图像预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean,std)# [0,255] -> [0,1] and [H, W, C] -> [C, H, W]
])

# 加载图像
def load_image(path):
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0).cuda()  # [1, C, H, W]

# 匹配预测图和 GT 图的前缀（如 '3096'）
def extract_prefix(filename):
    return filename.split('_')[0]

# 构建文件名映射
result_files = {extract_prefix(f): f for f in os.listdir(results_dir) if f.endswith(('.png', '.jpg'))}
gt_files = {extract_prefix(f): f for f in os.listdir(gt_dir) if f.endswith(('.png', '.jpg'))}

# 初始化 DISTS
dists_metric = DISTS().cuda()
dists_metric.eval()

# 遍历匹配的图像对
for prefix in sorted(set(result_files.keys()) & set(gt_files.keys())):
    result_path = os.path.join(results_dir, result_files[prefix])
    gt_path = os.path.join(gt_dir, gt_files[prefix])

    img_pred = load_image(result_path)
    img_gt = load_image(gt_path)

    with torch.no_grad():
        score = dists_metric(img_pred, img_gt).item()

    print(f"[{prefix}] {result_files[prefix]} vs {gt_files[prefix]} --> DISTS: {score:.6f}")
