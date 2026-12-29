# Capsule Endoscopy Sensing via AI-Enabled Illumination Correction with Lightweight Feature Aggregation and Structure-Aware Weighting

**IEEE Sensors Letters, 2026** &nbsp;|&nbsp; [Paper (DOI: 10.1109/LSENS.2026.3764354)](https://doi.org/10.1109/LSENS.2026.3764354)

Shaunak Mandal¹, Aupendu Kar², Anusha Vupputuri³, and Sobhan Kanti Dhara⁴*

1. Texas Instruments India, Bengaluru, Karnataka, 560093, India
2. Dolby Laboratories, Bengaluru, Karnataka, India
3. Department of Electronics and Communication Engineering, Birla Institute of Technology Mesra, Ranchi, Jharkhand, India
4. Department of Electronics and Communication Engineering, National Institute of Technology, Rourkela, Odisha, India
*Member, IEEE

## Overview

A lightweight (**0.797M parameters, 3.67 GFLOPs @ 256×256**) four-stage encoder–decoder for
illumination correction (low-light enhancement and exposure correction) of Wireless Capsule
Endoscopy (WCE) images. It has two main components:

- **Global–Local Feature Aggregation (GLFA)** combines spatial and channel attention with a
  Multi-Directional Feature Aggregation Block (MDFAB) that uses 3×1 and 1×3 convolutions.
- **Structure-aware Weighting (SW)** applies pixel-wise tanh-gated feature weighting on skip connections.

This repository provides **inference code and the trained models** for all four benchmarks.

## Installation

```bash
git clone https://github.com/aupendu/Capsule-Endoscopy-Illumination-Correction.git
cd Capsule-Endoscopy-Illumination-Correction
pip install -r requirements.txt   # torch, numpy, opencv-python
```

## Pretrained models

The trained weights are in [pretrained_models/](pretrained_models), one per training set:

| File | Trained on |
|---|---|
| `pretrained_models/KC.pth` | Kvasir-Capsule (low-light) |
| `pretrained_models/RLE.pth` | Red Lesion Endoscopy (low-light) |
| `pretrained_models/CEC.pth` | Capsule Endoscopy Exposure Correction |
| `pretrained_models/Endo4IE.pth` | Endo4IE (exposure correction) |

## Datasets

We use the same splits as [WTNet](https://github.com/charonf/WTNet):

- [Kvasir-Capsule](https://osf.io/dv2ag/) and [Red Lesion Endoscopy](https://rdm.inesctec.pt/dataset/nis-2018-003).
  [LLCaps](https://github.com/longbai1006/LLCaps) released the low-light and ground-truth pairs.
- [Endo4IE](https://data.mendeley.com/datasets/3j3tmghw33/1)
- [CEC](https://drive.google.com/file/d/1h1mqugWx7PfmU_H7uGK-AIMcMhf1C2n6/view?usp=sharing) (released by [EndoUIC](https://github.com/longbai1006/EndoUIC))

To use `test_all.sh` without changes, arrange the data as:

```
data/
├── KC/test/{low,high}/
├── RLE/test/{low,high}/
├── CEC/test/{low,high}/
└── Endo4IE/test/{low,high}/
```

Low-quality inputs and ground truths are paired by file name. File extensions may differ.

## Usage

**Enhance your own images** (a folder or a single file). Pick the model that best matches your
degradation: `KC`/`RLE` for low-light frames, `CEC`/`Endo4IE` for under- or over-exposed frames.

```bash
python test.py --dataset KC --input_dir path/to/images --output_dir results/my_images
python test.py --dataset CEC --input_dir path/to/frame.png
```

**Evaluate on a test set** (PSNR/SSIM):

```bash
python test.py --dataset RLE --input_dir data/RLE/test/low --gt_dir data/RLE/test/high
```

**Evaluate all four benchmarks:**

```bash
sh test_all.sh            # or: sh test_all.sh /path/to/data_root
```

Other options:

- `--weights <path.pth>` loads a custom checkpoint instead of `--dataset`.
- `--cpu` forces CPU inference.
- `--no_save` computes metrics without writing images.

Inputs of any resolution are supported. Images are padded internally to a multiple of 8.
Enhanced images are saved as PNG with the same file name as the input.

## Repository structure

```
model.py              # network definition (GLFA = LFRM, MDFAB = MDFSA, SW = HFE)
test.py               # inference + optional PSNR/SSIM evaluation
metrics.py            # PSNR / SSIM (BasicSR-compatible)
test_all.sh           # evaluates all four benchmarks
pretrained_models/    # trained weights for KC, RLE, CEC, Endo4IE
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{mandal2026capsule,
  title   = {Capsule Endoscopy Sensing via AI-Enabled Illumination Correction with Lightweight Feature Aggregation and Structure-Aware Weighting},
  author  = {Mandal, Shaunak and Kar, Aupendu and Vupputuri, Anusha and Dhara, Sobhan Kanti},
  journal = {IEEE Sensors Letters},
  year    = {2026},
  doi     = {10.1109/LSENS.2026.3764354}
}
```

## Acknowledgements

The dataset preparation and evaluation protocol follow [WTNet](https://github.com/charonf/WTNet),
[LLCaps](https://github.com/longbai1006/LLCaps), and [EndoUIC](https://github.com/longbai1006/EndoUIC).
