"""Inference / evaluation script.

Enhance a folder (or a single image) of capsule endoscopy frames with a released model and,
optionally, report PSNR/SSIM against ground-truth images with matching file names.

Examples:
    # enhance images only
    python test.py --dataset RLE --input_dir path/to/low --output_dir results/RLE

    # enhance and evaluate against ground truth
    python test.py --dataset RLE --input_dir data/RLE/test/low --gt_dir data/RLE/test/high
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metrics import calculate_psnr, calculate_ssim
from model import EC_MSSCADF

IMG_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
ROOT = os.path.dirname(os.path.abspath(__file__))


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f'Could not read image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def list_images(path):
    if os.path.isfile(path):
        return [path]
    files = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.lower().endswith(IMG_EXTENSIONS)]
    if not files:
        raise FileNotFoundError(f'No images found in {path}')
    return files


def find_gt(gt_dir, stem):
    for ext in IMG_EXTENSIONS + tuple(e.upper() for e in IMG_EXTENSIONS):
        p = os.path.join(gt_dir, stem + ext)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f'No ground-truth image named "{stem}.*" in {gt_dir}')


def load_model(weights, device):
    model = EC_MSSCADF()
    state = torch.load(weights, map_location='cpu')
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def enhance(model, img_rgb, device):
    # The model operates on RGB values in [0, 255] (no normalization).
    x = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float().unsqueeze(0).to(device)
    y = model(x).clamp_(0, 255)
    return y


def main():
    parser = argparse.ArgumentParser(description='WCE illumination correction - inference')
    parser.add_argument('--dataset', choices=('CEC', 'Endo4IE', 'KC', 'RLE'),
                        help='Use pretrained_models/<dataset>.pth')
    parser.add_argument('--weights', help='Path to a checkpoint (overrides --dataset)')
    parser.add_argument('--input_dir', required=True, help='Folder of input images or a single image')
    parser.add_argument('--gt_dir', default=None, help='Optional ground-truth folder for PSNR/SSIM')
    parser.add_argument('--output_dir', default=None, help='Where to save results (default: results/<name>)')
    parser.add_argument('--no_save', action='store_true', help='Do not save enhanced images')
    parser.add_argument('--cpu', action='store_true', help='Force CPU inference')
    args = parser.parse_args()

    if args.weights is None:
        if args.dataset is None:
            parser.error('Provide either --dataset or --weights')
        args.weights = os.path.join(ROOT, 'pretrained_models', f'{args.dataset}.pth')
    name = args.dataset or os.path.splitext(os.path.basename(args.weights))[0]
    output_dir = args.output_dir or os.path.join('results', name)
    if not args.no_save:
        os.makedirs(output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    model = load_model(args.weights, device)
    print(f'Loaded {args.weights} on {device} '
          f'({sum(p.numel() for p in model.parameters()) / 1e6:.3f}M parameters)')

    files = list_images(args.input_dir)
    psnrs, ssims = [], []
    start = time.time()
    for i, path in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        out = enhance(model, read_rgb(path), device)
        out_uint8 = out.round().squeeze(0).permute(1, 2, 0).byte().cpu().numpy()

        if not args.no_save:
            cv2.imwrite(os.path.join(output_dir, f'{stem}.png'), cv2.cvtColor(out_uint8, cv2.COLOR_RGB2BGR))

        msg = f'[{i}/{len(files)}] {stem}'
        if args.gt_dir:
            gt = read_rgb(find_gt(args.gt_dir, stem))
            pred = out_uint8.astype(np.float32)
            if pred.shape != gt.shape:
                # Follows the paper's evaluation: bilinearly resize the prediction to the GT size.
                t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0)
                t = F.interpolate(t, size=gt.shape[:2], mode='bilinear', align_corners=False)
                pred = t.squeeze(0).permute(1, 2, 0).numpy()
            psnrs.append(calculate_psnr(gt, pred))
            ssims.append(calculate_ssim(gt, pred))
            msg += f'  PSNR {psnrs[-1]:.2f}  SSIM {ssims[-1]:.4f}'
        print(msg)

    print(f'Processed {len(files)} image(s) in {time.time() - start:.1f}s'
          + ('' if args.no_save else f'; results saved to {output_dir}'))
    if psnrs:
        print(f'Average PSNR: {np.mean(psnrs):.2f} dB  |  Average SSIM: {np.mean(ssims):.4f}')


if __name__ == '__main__':
    main()
