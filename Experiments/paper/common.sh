#!/bin/bash
# Sourced by the scripts of this folder.
#
#   ./paper/<script>.sh [train|eval|all]     (default: all)
#
# Runs the trainings (train) and/or the evaluations (eval) of one section of the paper, one after
# the other. LIST=1 only prints the train.sh / eval.sh commands, one per line, e.g. to send each of
# them as a separate job to a cluster:
#   LIST=1 ./paper/5_1_model_scale.sh train > jobs.txt

source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

PHASE=${1:-all}
case $PHASE in
    train|eval|all) ;;
    *) sed -n '2,9p' "$EXPERIMENTS_DIR/paper/common.sh" | sed 's/^# \{0,1\}//' >&2; exit 1 ;;
esac

RUNS="1 2 3 4 5"
DECAY_MODELS="tree_transformer_enc_dec_np1 tree_transformer_enc_dec_np2 tree_transformer_enc_dec_np4 tree_transformer_enc_dec_np8 tree_transformer_enc_dec_np16"

# train <model> <size> <train dataset> <epochs> <run>
train() {
    [ "$PHASE" = eval ] && return 0
    if [ "${LIST:-0}" = 1 ]; then
        echo "$EXPERIMENTS_DIR/train.sh $*"
    else
        "$EXPERIMENTS_DIR/train.sh" "$@" || exit 1
    fi
}

# evaluate <model> <size> <train dataset> <epochs> <run> <test set>
evaluate() {
    [ "$PHASE" = train ] && return 0
    if [ "${LIST:-0}" = 1 ]; then
        echo "$EXPERIMENTS_DIR/eval.sh $*"
    else
        "$EXPERIMENTS_DIR/eval.sh" "$@" || exit 1
    fi
}
