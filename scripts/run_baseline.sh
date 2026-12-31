#!/usr/bin/env bash
set -e

PROJECT="$HOME/SAFE-MedSAM"
MEDSAM="$HOME/projects/MedSAM-TTA/MedSAM"
CHECKPOINT="$MEDSAM/work_dir/MedSAM/medsam_vit_b.pth"

source "$HOME/projects/MedSAM-TTA/medsam_env/bin/activate"

EXPECTED_SIZE=375049145
ACTUAL_SIZE=$(stat -c%s "$CHECKPOINT")

if [ "$ACTUAL_SIZE" -ne "$EXPECTED_SIZE" ]; then
    echo "Checkpoint incomplete or unexpected size."
    echo "Current: $ACTUAL_SIZE bytes"
    echo "Expected: $EXPECTED_SIZE bytes"
    exit 1
fi

mkdir -p "$PROJECT/results/demo"

cd "$MEDSAM"

python MedSAM_Inference.py \
    -i "$PROJECT/data/demo/img_demo.png" \
    -o "$PROJECT/results/demo" \
    --box "[95, 255, 190, 350]" \
    --device cuda:0 \
    -chk "$CHECKPOINT"

echo "Baseline inference completed."
