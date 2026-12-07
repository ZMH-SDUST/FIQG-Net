import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.vision_transformer import Block
from timm.models.resnet import Bottleneck

from .utils1.process_image import five_point_crop
from .script.extract_feature import get_single_resnet_feature, get_vit_feature
from .model.quality_regressor import Pixel_Prediction
from .utils1.util import SaveOutput


class PFIQA(nn.Module):
    def __init__(self, patch_size=8, checkpoint_path="C:/Users/18810/Desktop/newwork/PFIQA-main/checkpoints/PFIQA-ISRGen-QA/best.pth", num_avg_val=5, device='cuda'):
        super(PFIQA, self).__init__()
        self.device = device
        self.patch_size = patch_size
        self.num_avg_val = num_avg_val

        # Load pretrained models
        self.resnet50 = timm.create_model('resnet50', pretrained=True).to(device).eval()
        vit_model = 'vit_base_patch8_224' if patch_size == 8 else 'vit_base_patch16_224'
        self.vit = timm.create_model(vit_model, pretrained=True).to(device).eval()
        self.regressor = Pixel_Prediction().to(device).eval()

        # Register hooks
        self.save_output = SaveOutput()
        for layer in self.resnet50.modules():
            if isinstance(layer, Bottleneck):
                layer.register_forward_hook(self.save_output)
        for layer in self.vit.modules():
            if isinstance(layer, Block):
                layer.register_forward_hook(self.save_output)

        # Load regressor weights
        if checkpoint_path:
            print("==> Loaded pre-trained weights from: ", checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location=device)
            self.regressor.load_state_dict(checkpoint['regressor_model_state_dict'])

    def forward(self, pred, gt, as_loss=True):
        assert pred.shape == gt.shape
        B = pred.shape[0]

        pred_scores = []
        for i in range(self.num_avg_val):
            d_img_crop, r_img_crop = five_point_crop(i, d_img=pred, r_img=gt)
            #d_img_crop = pred
            #r_img_crop = gt

            # ViT features
            _ = self.vit(d_img_crop)
            vit_dis = get_vit_feature(self.save_output)
            self.save_output.outputs.clear()

            _ = self.vit(r_img_crop)
            vit_ref = get_vit_feature(self.save_output)
            self.save_output.outputs.clear()

            N = vit_ref.shape[1]
            H = W = 28 if self.patch_size == 8 else 14
            C = vit_ref.shape[2]
            vit_ref = vit_ref.transpose(1, 2).view(-1, C, H, W)
            vit_dis = vit_dis.transpose(1, 2).view(-1, C, H, W)

            # CNN features
            _ = self.resnet50(d_img_crop)
            cnn_dis_1 = F.interpolate(get_single_resnet_feature(self.save_output, 0), size=(28, 28), mode='bilinear', align_corners=False)
            cnn_dis_2 = get_single_resnet_feature(self.save_output, 3)
            cnn_dis_3 = F.interpolate(get_single_resnet_feature(self.save_output, 7), size=(28, 28), mode='bilinear', align_corners=False)
            cnn_dis_4 = F.interpolate(get_single_resnet_feature(self.save_output, 13), size=(28, 28), mode='bilinear', align_corners=False)
            self.save_output.outputs.clear()

            _ = self.resnet50(r_img_crop)
            cnn_ref_1 = F.interpolate(get_single_resnet_feature(self.save_output, 0), size=(28, 28), mode='bilinear', align_corners=False)
            cnn_ref_2 = get_single_resnet_feature(self.save_output, 3)
            cnn_ref_3 = F.interpolate(get_single_resnet_feature(self.save_output, 7), size=(28, 28), mode='bilinear', align_corners=False)
            cnn_ref_4 = F.interpolate(get_single_resnet_feature(self.save_output, 13), size=(28, 28), mode='bilinear', align_corners=False)
            self.save_output.outputs.clear()

            # Predict score
            dummy_scale = torch.ones(vit_dis.shape[0]).to(self.device)  # Removed external scale
            score = self.regressor(dummy_scale, vit_dis, vit_ref,
                                       cnn_dis_1, cnn_dis_2, cnn_dis_3, cnn_dis_4,
                                       cnn_ref_1, cnn_ref_2, cnn_ref_3, cnn_ref_4).mean()
            pred_scores.append(score)

        final_score = torch.stack(pred_scores).mean()
        #print(final_score)
        # 限制 final_score 对 loss 的梯度贡献范围
        loss = 1 - torch.sigmoid(final_score - 3)  # final_score 1~5，3为中值

        return loss if as_loss else final_score.detach()


if __name__ == '__main__':
    from PIL import Image
    import argparse
    from utils import prepare_image

    parser = argparse.ArgumentParser()
    parser.add_argument('--ref', type=str, default='images/r0.png')
    parser.add_argument('--dist', type=str, default='images/r1.png')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ref = prepare_image(Image.open(args.ref).convert("RGB")).to(device)
    dist = prepare_image(Image.open(args.dist).convert("RGB")).to(device)

    model = PFIQA().to(device)
    # print_network(model)

    score = model(ref, dist, as_loss=False)
    print('score: %.4f' % score.item())