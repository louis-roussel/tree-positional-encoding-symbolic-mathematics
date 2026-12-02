#!/bin/bash
# Evaluates one trained model (see train.sh) on one test set.
#
#   ./eval.sh <model> <small|large> <train dataset> <50|100> <run> <test set>
#   ./eval.sh tree_transformer_enc_dec_np4 small fwd_bwd 100 1 fwd_bwd
#   ./eval.sh tree_transformer_enc_dec_np4 small fwd_bwd 100 1 comp_k2
#
# <test set>: fwd | bwd | fwd_bwd (test split, Section 4.1)
#             comp_k1 | comp_k2 | comp_k3 | comp_k4 (additive compositionality, k = 1..4)
# Runs the token-level evaluation (Eval_Syntax, "eval") then the greedy decoding checked with
# SymPy (Eval_SymPy, "greedy_eval", the accuracy reported in the paper).
# CPU=1: evaluate on CPU.
#
# Output: $RESULTS_DIR/train_<train dataset>/<model>_<size>_<epochs>ep/run_<run>/eval_on_<test set>/

source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
source "$EXPERIMENTS_DIR/models.sh"

if [ $# -ne 6 ]; then
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 1
fi
MODEL=$1 SIZE=$2 TRAIN_DATASET=$3 EPOCHS=$4 RUN=$5 TEST_SET=$6

model_args "$MODEL" "$SIZE" || exit 1
MODEL_FOLDER=$RESULTS_DIR/train_$TRAIN_DATASET/${MODEL}_${SIZE}_${EPOCHS}ep/run_$RUN
EXPORT_FOLDER=$MODEL_FOLDER/eval_on_$TEST_SET

case $TEST_SET in
    fwd|bwd|fwd_bwd)
        DATA_ARGS=(--exper_path "$DATASETS_DIR/$TEST_SET") ;;
    comp_k1|comp_k2|comp_k3|comp_k4)
        DATA_ARGS=(--exper_path "$DATASETS_DIR/compositionality" --file_to_eval "data.compositionality_k_${TEST_SET#comp_k}") ;;
    *)
        echo "unknown test set '$TEST_SET'" >&2; exit 1 ;;
esac

DEVICE_ARGS=()
[ "${CPU:-0}" = 1 ] && DEVICE_ARGS=(--use_cpu_device True)

if [ "${DRY_RUN:-0}" != 1 ]; then
    if [ ! -f "$MODEL_FOLDER/best_model.pt" ]; then
        echo "no trained model: $MODEL_FOLDER/best_model.pt" >&2
        exit 1
    fi
    # src/main.py appends to the result files: never evaluate twice into the same folder
    if [ -n "$(ls -A "$EXPORT_FOLDER" 2>/dev/null)" ]; then
        echo "$EXPORT_FOLDER already holds results: delete it to evaluate again" >&2
        exit 1
    fi
fi
run mkdir -p "$EXPORT_FOLDER"

for EVAL_NAME in eval greedy_eval; do
    run "$PYTHON" "$MAIN" \
        --task eval_model \
        --env_name "$ENV_NAME" \
        "${DATA_ARGS[@]}" \
        --dataset_type test \
        --reload_model_path "$MODEL_FOLDER/best_model.pt" \
        --hyp_verifier_name "$HYP_VERIFIER" \
        --eval_name "$EVAL_NAME" \
        --eval_export_folder "$EXPORT_FOLDER" \
        "${MODEL_ARGS[@]}" "${DEVICE_ARGS[@]}" || exit 1
done
