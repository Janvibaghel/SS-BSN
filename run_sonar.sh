#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# SS-BSN Sonar  —  one-stop train & test script
#
# Usage:
#   ./run_sonar.sh setup          # create dataset symlinks (run first)
#   ./run_sonar.sh train          # train from scratch
#   ./run_sonar.sh resume         # resume an interrupted training run
#   ./run_sonar.sh test <epoch>   # test with checkpoint from <epoch>
#   ./run_sonar.sh test_dir <dir> # run denoiser on a folder of images
# ─────────────────────────────────────────────────────────────────────────────

# ── config ────────────────────────────────────────────────────────────────────
PYTHON=python3                # replace with venv python if needed, e.g. .venv/bin/python3
GPU=1                         # CUDA device (TITAN Xp is device 1)
CONFIG=SSBSN_sonar
SESSION=SSBSN_sonar
# ─────────────────────────────────────────────────────────────────────────────

set -e
cd "$(dirname "$0")"

case "$1" in

  setup)
    echo ">>> Setting up dataset symlinks ..."
    $PYTHON setup_sonar_dataset.py
    ;;

  train)
    echo ">>> Training SS-BSN on sonar data (GPU $GPU) ..."
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON train.py \
        --config  "$CONFIG" \
        --session_name "$SESSION" \
        --gpu "$GPU" \
        --thread 4
    ;;

  resume)
    echo ">>> Resuming training ..."
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON train.py \
        --config  "$CONFIG" \
        --session_name "$SESSION" \
        --gpu "$GPU" \
        --thread 4 \
        --resume
    ;;

  test)
    EPOCH="${2:-0}"
    echo ">>> Testing at epoch $EPOCH ..."
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON test.py \
        --config   "$CONFIG" \
        --session_name "${SESSION}_test_e${EPOCH}" \
        --ckpt_epoch "$EPOCH" \
        --gpu "$GPU" \
        --thread 0
    ;;

  test_dir)
    DIR="$2"
    [ -z "$DIR" ] && { echo "Usage: $0 test_dir <path/to/images>"; exit 1; }
    EPOCH="${3:-0}"
    echo ">>> Running denoiser on directory: $DIR ..."
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON test.py \
        --config   "$CONFIG" \
        --session_name "${SESSION}_dir_e${EPOCH}" \
        --ckpt_epoch "$EPOCH" \
        --test_dir "$DIR" \
        --gpu "$GPU" \
        --thread 0
    ;;

  *)
    echo "Usage: $0 {setup|train|resume|test [epoch]|test_dir <dir> [epoch]}"
    exit 1
    ;;

esac
