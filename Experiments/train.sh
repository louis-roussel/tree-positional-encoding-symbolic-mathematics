#!/bin/bash
# Trains one model.
#
#   ./train.sh <model> <small|large> <fwd|bwd|fwd_bwd> <50|100> <run>
#   ./train.sh tree_transformer_enc_dec_np4 small fwd_bwd 100 1
#
# <model>: see models.sh. <run>: only names the output folder. All runs start from the same
# initial weights (torch.manual_seed(0) in src/model_trainer.py) and differ by the order of the
# training data (shuffled with a time-based seed).
#
# Output: $RESULTS_DIR/train_<dataset>/<model>_<size>_<epochs>ep/run_<run>/
#         best_model.pt (lowest validation loss), last_epoch_model.pt, train.log

source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
source "$EXPERIMENTS_DIR/models.sh"

if [ $# -ne 5 ]; then
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 1
fi
MODEL=$1 SIZE=$2 TRAIN_DATASET=$3 EPOCHS=$4 RUN=$5

model_args "$MODEL" "$SIZE" || exit 1
DATA_FOLDER=$DATASETS_DIR/$TRAIN_DATASET
OUT_FOLDER=$RESULTS_DIR/train_$TRAIN_DATASET/${MODEL}_${SIZE}_${EPOCHS}ep/run_$RUN

if [ "${DRY_RUN:-0}" != 1 ] && [ ! -f "$DATA_FOLDER/data.train" ]; then
    echo "no training data: $DATA_FOLDER/data.train (see data_generation/)" >&2
    exit 1
fi
run mkdir -p "$OUT_FOLDER"

run "$PYTHON" "$MAIN" \
    --task train_model \
    --env_name "$ENV_NAME" \
    --exper_path "$DATA_FOLDER" \
    --model_export_folder "$OUT_FOLDER" \
    --num_epochs "$EPOCHS" \
    --epoch_size 100000 \
    --batch_size 32 \
    "${MODEL_ARGS[@]}"
