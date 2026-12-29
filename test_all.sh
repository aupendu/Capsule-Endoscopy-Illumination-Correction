#!/bin/sh
# Reproduce Table 1 (PSNR/SSIM) on all four test sets.
# Usage: sh test_all.sh [DATA_ROOT]   (DATA_ROOT/<dataset>/test/{low,high}, default: ./data)
set -eu
DATA_ROOT=${1:-data}
for d in KC RLE CEC Endo4IE; do
    echo "===== $d ====="
    python test.py --dataset "$d" \
        --input_dir "$DATA_ROOT/$d/test/low" \
        --gt_dir "$DATA_ROOT/$d/test/high" \
        --output_dir "results/$d" | tail -n 2
done
