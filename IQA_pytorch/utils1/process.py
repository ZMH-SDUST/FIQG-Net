import torch
import numpy as np
from torchvision import transforms






def random_crop(d_img, config):
    b, c, h, w = d_img.shape
    top = np.random.randint(0, h - config.crop_size)
    left = np.random.randint(0, w - config.crop_size)
    d_img_org = crop_image(top, left, config.crop_size, img=d_img)
    return d_img_org


def crop_image(top, left, patch_size, img=None):
    tmp_img = img[:, :, top:top + patch_size, left:left + patch_size]
    return tmp_img


def five_point_crop(idx, d_img, r_img, config):
    new_h = config.crop_size
    new_w = config.crop_size
    b, c, h, w = d_img.shape
    b_lr, c_lr, h_lr, w_lr = r_img.shape
    if idx == 0:
        top = 0
        left = 0
        top_lr = 0
        left_lr = 0


    elif idx == 1:
        top = 0
        top_lr = 0
        left = w - new_w
        left_lr = w_lr - 224
    elif idx == 2:
        top = h - new_h
        # top_lr = 0
        top_lr = h_lr - 224

        left = 0
        left_lr = 0
    elif idx == 3:
        top = h - new_h
        top_lr = h_lr - 224
        left = w - new_w
        left_lr = w_lr - 224
    elif idx == 4:
        center_h = h // 2
        center_w = w // 2
        top = center_h - new_h // 2
        left = center_w - new_w // 2
        # -----------LR:
        center_h_lr = h_lr // 2
        center_w_lr = w_lr // 2
        top_lr = center_h_lr - 224 // 2
        left_lr = center_w_lr - 224 // 2

    d_img_org = crop_image(top, left, config.crop_size, img=d_img)
    r_img_org = crop_image(top_lr, left_lr, 224, img=r_img)
    return d_img_org, r_img_org

def five_random_crop(idx, d_img, r_img, config):
    new_h = config.crop_size
    new_w = config.crop_size
    b, c, h, w = d_img.shape
    b_lr, c_lr, h_lr, w_lr = r_img.shape
    if idx == 0:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left


    elif idx == 1:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 2:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 3:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 4:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left


    d_img_org = crop_image(top, left, config.crop_size, img=d_img)
    r_img_org = crop_image(top_lr, left_lr, 224, img=r_img)
    return d_img_org, r_img_org

def nine_random_crop(idx, d_img, r_img, config):
    new_h = config.crop_size
    new_w = config.crop_size
    b, c, h, w = d_img.shape
    b_lr, c_lr, h_lr, w_lr = r_img.shape
    if idx == 0:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left


    elif idx == 1:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 2:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 3:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 4:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 5:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 6:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx ==7:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left
    elif idx == 8:
        top = np.random.randint(0, h - config.crop_size)
        left = np.random.randint(0, w - config.crop_size)
        top_lr = top
        left_lr = left


    d_img_org = crop_image(top, left, config.crop_size, img=d_img)
    r_img_org = crop_image(top_lr, left_lr, 224, img=r_img)
    return d_img_org, r_img_org


# 自己加上去的。、
def imgCut_test(img, patch_size):
    b, c, imhigh, imwidth = img.shape
    range_y = np.arange(0, imhigh - patch_size, patch_size)
    range_x = np.arange(0, imwidth - patch_size, patch_size)
    if range_y[-1] != imhigh - patch_size:
        range_y = np.append(range_y, imhigh - patch_size)
    if range_x[-1] != imwidth - patch_size:
        range_x = np.append(range_x, imwidth - patch_size)

    sz = len(range_y) * len(range_x)

    res = torch.zeros(sz, 3, patch_size, patch_size)

    index = 0

    for y in range_y:
        for x in range_x:
            patch = img[..., y:y + patch_size, x:x + patch_size]
            res[index] = patch
            # res2.append(patch)
            index = index + 1
    return res, sz


class RandCrop(object):
    def __init__(self, patch_size):
        self.patch_size = patch_size

    def __call__(self, sample):
        # r_img : C x H x W (numpy)
        d_img = sample['d_img_org']
        score = sample['score']
        scale = sample['scale']
        r_img = sample['r_img_org']
        # scale = sample['scale']  #####
        d_img_name = sample['d_img_name']
        c, h, w = d_img.shape
        new_h = self.patch_size
        new_w = self.patch_size
        ret_r_img = np.zeros((c, self.patch_size, self.patch_size))
        ret_d_img = np.zeros((c, self.patch_size, self.patch_size))  # 创建两个用零填充的数组，表示处理后的图像结果
        top = np.random.randint(0, h - new_h - 1)
        left = np.random.randint(0, w - new_w - 1)
        tmp_r_img = r_img[:, top: top + new_h, left: left + new_w]
        tmp_d_img = d_img[:, top: top + new_h, left: left + new_w]
        # ret_r_img += tmp_r_img
        # ret_d_img += tmp_d_img
        # ret_d_img = d_img[:, top: top + new_h, left: left + new_w]
        # r_img = r_img[:, top:top + new_h, left: left + new_w] ######lxy加，为了配准
        if tmp_r_img.shape != (3, 224, 224):
            tmp_r_img[:, :tmp_r_img.shape[1], :tmp_r_img.shape[2]] = tmp_r_img

        sample = {
            'd_img_org': tmp_d_img,
            'score': score,
            'scale': scale,
            'r_img_org': tmp_r_img,
            'd_img_name': d_img_name
            # 'scale': scale  ####
        }
        return sample

import numpy as np

class CenterCrop(object):
    def __init__(self, patch_size):
        """
        Args:
            patch_size (int): 目标裁剪的大小，假设为正方形 (patch_size, patch_size)。
        """
        self.patch_size = patch_size

    def __call__(self, sample):
        """
        Args:
            sample (dict): 包含 'd_img_org' (失真图像) 和 'r_img_org' (参考图像) 等键的字典。

        Returns:
            dict: 经过 center crop 处理后的 sample
        """
        d_img = sample['d_img_org']  # C x H x W
        r_img = sample['r_img_org']  # C x H x W
        score = sample['score']
        scale = sample['scale']
        d_img_name = sample['d_img_name']

        c, h, w = d_img.shape
        new_h, new_w = self.patch_size, self.patch_size

        # 计算中心裁剪的起始位置
        top = (h - new_h) // 2
        left = (w - new_w) // 2

        # 进行中心裁剪
        tmp_r_img = r_img[:, top: top + new_h, left: left + new_w]
        tmp_d_img = d_img[:, top: top + new_h, left: left + new_w]

        # 确保裁剪后的大小一致
        if tmp_r_img.shape != (c, new_h, new_w):
            padded_r_img = np.zeros((c, new_h, new_w), dtype=r_img.dtype)
            padded_r_img[:, :tmp_r_img.shape[1], :tmp_r_img.shape[2]] = tmp_r_img
            tmp_r_img = padded_r_img

        if tmp_d_img.shape != (c, new_h, new_w):
            padded_d_img = np.zeros((c, new_h, new_w), dtype=d_img.dtype)
            padded_d_img[:, :tmp_d_img.shape[1], :tmp_d_img.shape[2]] = tmp_d_img
            tmp_d_img = padded_d_img

        sample = {
            'd_img_org': tmp_d_img,
            'score': score,
            'scale': scale,
            'r_img_org': tmp_r_img,
            'd_img_name': d_img_name
        }
        return sample


import numpy as np
import cv2
import torch.nn.functional as F
import torch

class ResizeImage(object):
    def __init__(self, resize_size):
        """
        Args:
            resize_size (int or tuple): 目标尺寸，如果是 int，则按比例缩放到 (resize_size, resize_size)；
                                        如果是 tuple，则为 (height, width)。
        """
        self.resize_size = (resize_size, resize_size) if isinstance(resize_size, int) else resize_size

    def __call__(self, sample):
        """
        Args:
            sample (dict): 包含 'd_img_org' (失真图像) 和 'r_img_org' (参考图像) 等键的字典。

        Returns:
            dict: 经过 resize 处理后的 sample
        """
        d_img = sample['d_img_org']  # C x H x W
        r_img = sample['r_img_org']  # C x H x W
        score = sample['score']
        scale = sample['scale']
        d_img_name = sample['d_img_name']

        # 处理 NumPy 图像
        if isinstance(d_img, np.ndarray):
            c, h, w = d_img.shape
            resized_d_img = np.zeros((c, *self.resize_size), dtype=d_img.dtype)
            resized_r_img = np.zeros((c, *self.resize_size), dtype=r_img.dtype)
            for i in range(c):  # 分通道 resize
                resized_d_img[i] = cv2.resize(d_img[i], (self.resize_size[1], self.resize_size[0]), interpolation=cv2.INTER_LINEAR)
                resized_r_img[i] = cv2.resize(r_img[i], (self.resize_size[1], self.resize_size[0]), interpolation=cv2.INTER_LINEAR)

        # 处理 PyTorch Tensor
        elif isinstance(d_img, torch.Tensor):
            resized_d_img = F.interpolate(d_img.unsqueeze(0), size=self.resize_size, mode='bilinear', align_corners=False).squeeze(0)
            resized_r_img = F.interpolate(r_img.unsqueeze(0), size=self.resize_size, mode='bilinear', align_corners=False).squeeze(0)

        else:
            raise TypeError(f"Unsupported data type: {type(d_img)}")

        sample = {
            'd_img_org': resized_d_img,
            'score': score,
            'scale': scale,
            'r_img_org': resized_r_img,
            'd_img_name': d_img_name
        }
        return sample


class RandCrop_LR(object):
    def __init__(self, patch_size):
        self.patch_size = patch_size

    def __call__(self, sample):
        # r_img : C x H x W (numpy)
        r_img = sample['r_img_org']
        score = sample['score']
        scale = sample['scale']
        d_img = sample['d_img_org']
        d_img_name = sample['d_img_name']

        c, h, w = r_img.shape
        new_h = self.patch_size
        new_w = self.patch_size

        top = np.random.randint(0, h - new_h)
        left = np.random.randint(0, w - new_w)
        ret_r_img = r_img[:, top: top + new_h, left: left + new_w]

        sample = {
            'd_img_org': d_img,
            'score': score,
            'scale': scale,
            'r_img_org': ret_r_img,
            'd_img_name': d_img_name
        }
        return sample


class Normalize(object):
    def __init__(self, mean, var):
        self.mean = mean
        self.var = var

    def __call__(self, sample):
        # r_img: C x H x W (numpy)
        r_img, d_img = sample['r_img_org'], sample['d_img_org']
        d_img_name = sample['d_img_name']
        score = sample['score']
        scale = sample['scale']
        # r_img = (r_img - self.mean) / self.var
        d_img = (d_img - self.mean) / self.var

        sample = {'d_img_org': d_img, 'score': score,'scale': scale, 'r_img_org': r_img, 'd_img_name': d_img_name}
        return sample


class RandHorizontalFlip(object):
    def __init__(self):
        pass

    def __call__(self, sample):
        r_img, d_img = sample['r_img_org'], sample['d_img_org']
        d_img_name = sample['d_img_name']
        score = sample['score']
        scale = sample['scale']
        prob_lr = np.random.random()
        # np.fliplr needs HxWxC
        if prob_lr > 0.5:
            d_img = np.fliplr(d_img).copy()
            r_img = np.fliplr(r_img).copy()
        sample = {
            'd_img_org': d_img,
            'score': score,
            'scale': scale,
            'r_img_org': r_img,
            'd_img_name': d_img_name
        }
        return sample


class ToTensor(object):
    def __init__(self):
        pass

    def __call__(self, sample):
        r_img, d_img = sample['r_img_org'], sample['d_img_org']
        score = sample['score']
        scale = sample['scale']
        d_img_name = sample['d_img_name']
        d_img = torch.from_numpy(d_img).type(torch.FloatTensor)
        r_img = torch.from_numpy(r_img).type(torch.FloatTensor)
        score = torch.from_numpy(score).type(torch.FloatTensor)
        sample = {
            'd_img_org': d_img,
            'score': score,
            'scale': scale,
            'r_img_org': r_img,
            'd_img_name': d_img_name
        }
        return sample

# if __name__ == '__main__':
#     x = torch.randn(1,3,500,500)
#
#     y,_ = imgCut_test(x,224)
#     print(y.shape)