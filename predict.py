import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.data_loading import BasicDataset
from unet import UNet
from utils.utils import plot_img_and_mask


def preprocess(img, target_size=(512, 512)):
    # 1. 调整图像尺寸为目标大小（保持比例，边缘补0）
    w, h = img.size
    scale = min(target_size[0] / w, target_size[1] / h)
    newW, newH = int(scale * w), int(scale * h)
    img = img.resize((newW, newH))

    # 2. 创建目标尺寸的空白画布，把缩放后的图像放中间
    canvas = Image.new('L', target_size, 0)  # 'L'表示灰度图，0是黑色背景
    canvas.paste(img, ((target_size[0] - newW) // 2, (target_size[1] - newH) // 2))

    # 3. 归一化（将像素值从0-255缩放到0-1）
    img_np = np.array(canvas) / 255.0

    # 4. 转张量并加批次维度
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).float()
    return img_tensor, (newW, newH, (target_size[0] - newW) // 2, (target_size[1] - newH) // 2)


def postprocess(mask, original_size, pad_info):
    # 1. 裁剪掉填充的边缘
    newW, newH, pad_w, pad_h = pad_info
    mask_cropped = mask[pad_h:pad_h + newH, pad_w:pad_w + newW]

    # 关键修复：将掩码数据类型转换为uint8（PIL支持的类型）
    mask_cropped = mask_cropped.astype(np.uint8)

    # 2. 缩放到原始尺寸
    mask_resized = Image.fromarray(mask_cropped).resize(original_size, Image.Resampling.NEAREST)
    return mask_resized


def predict_img(net,
                full_img,
                device,
                target_size=(512, 512),
                out_threshold=0.5):
    net.eval()
    # 使用新的预处理函数
    img_tensor, pad_info = preprocess(full_img, target_size)
    img = img_tensor.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold

    # 返回掩码和预处理信息（用于后处理）
    return mask[0].long().squeeze().numpy(), pad_info


def get_args():
    parser = argparse.ArgumentParser(description='Predict masks from input images')
    parser.add_argument('--model', '-m', default='MODEL.pth', metavar='FILE',
                        help='Specify the file in which the model is stored')
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Filenames of input images', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+', help='Filenames of output images')
    parser.add_argument('--viz', '-v', action='store_true',
                        help='Visualize the images as they are processed')
    parser.add_argument('--no-save', '-n', action='store_true', help='Do not save the output masks')
    parser.add_argument('--mask-threshold', '-t', type=float, default=0.5,
                        help='Minimum probability value to consider a mask pixel white')
    parser.add_argument('--target-size', '-ts', type=int, nargs=2, default=(512, 512),
                        help='Target size for input images (width height), same as training size')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')

    return parser.parse_args()


def get_output_filenames(args):
    def _generate_name(fn):
        return f'{os.path.splitext(fn)[0]}_OUT.png'

    return args.output or list(map(_generate_name, args.input))


def mask_to_image(mask: np.ndarray, mask_values):
    if isinstance(mask_values[0], list):
        out = np.zeros((mask.shape[-2], mask.shape[-1], len(mask_values[0])), dtype=np.uint8)
    elif mask_values == [0, 1]:
        out = np.zeros((mask.shape[-2], mask.shape[-1]), dtype=bool)
    else:
        out = np.zeros((mask.shape[-2], mask.shape[-1]), dtype=np.uint8)

    if mask.ndim == 3:
        mask = np.argmax(mask, axis=0)

    # 确保掩码数据类型为uint8
    mask = mask.astype(np.uint8)

    for i, v in enumerate(mask_values):
        out[mask == i] = v

    return Image.fromarray(out)


if __name__ == '__main__':
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    in_files = args.input
    out_files = get_output_filenames(args)

    net = UNet(n_channels=1, n_classes=args.classes, bilinear=args.bilinear)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Loading model {args.model}')
    logging.info(f'Using device {device}')

    net.to(device=device)
    state_dict = torch.load(args.model, map_location=device)
    mask_values = state_dict.pop('mask_values', [0, 1])
    net.load_state_dict(state_dict)

    logging.info('Model loaded!')

    for i, filename in enumerate(in_files):
        logging.info(f'Predicting image {filename} ...')
        img = Image.open(filename).convert('L')  # 转为灰度图
        original_size = img.size  # 记录原始尺寸

        # 预测获取掩码和预处理信息
        mask, pad_info = predict_img(
            net=net,
            full_img=img,
            target_size=args.target_size,
            out_threshold=args.mask_threshold,
            device=device
        )

        # 后处理恢复原始尺寸
        mask_final = postprocess(mask, original_size, pad_info)

        if not args.no_save:
            out_filename = out_files[i]
            # 转换为图像格式保存
            result = mask_to_image(np.array(mask_final), mask_values)
            result.save(out_filename)
            logging.info(f'Mask saved to {out_filename}')

        if args.viz:
            logging.info(f'Visualizing results for image {filename}, close to continue...')
            plot_img_and_mask(img, np.array(mask_final))