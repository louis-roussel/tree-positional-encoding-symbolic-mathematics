#!/bin/bash
# Step 1: generates (f', f) pairs (Section 4.1).
#
#   ./generate.sh <fwd|bwd> [nb_workers]
#
# fwd: random f', integrated with SymPy into f.   bwd: random f, differentiated with SymPy into f'.
# Each worker appends pairs to $DATASETS_DIR/<fwd|bwd>/generation/<host>_<pid>/data until it is
# stopped (the paper ran the generator for several hours, on several machines). The script can be
# launched several times, on several machines: every launch writes to its own folder.
# nb_workers defaults to the number of CPU cores.
# DATASET_SIZE=<n>: each worker stops after n pairs (quick tests).
#
# Linux only: the SymPy timeouts rely on signal.SIGALRM.

source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

DATASET=$1
NB_WORKERS=${2:-0}
case $DATASET in
    fwd) GENERATOR=prim_fwd ;;
    bwd) GENERATOR=prim_bwd ;;
    *) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1 ;;
esac

OUT_FOLDER=$DATASETS_DIR/$DATASET/generation/$(hostname)_$$

# operators and leaves with their (unnormalised) probabilities, x is written t internally
run "$PYTHON" "$MAIN" \
    --task data_gen \
    --env_name "$ENV_NAME" \
    --generator_name "$GENERATOR" \
    --exper_path "$OUT_FOLDER" \
    --num_workers "$NB_WORKERS" \
    --dataset_size "${DATASET_SIZE:-1000000000000000000000}" \
    --ops_probas Add:10,Sub:6,Mul:10,Div:5,sqrt:4,Pow:4,log:4,exp:4,sin:4,cos:4,tan:4,asin:1,acos:1,atan:1,sinh:1,cosh:1,tanh:1,asinh:1,acosh:1,atanh:1 \
    --leaves_probas t:75,INT:25 \
    --min_INT -5 \
    --max_INT 5 \
    --min_ops 1 \
    --max_ops 20 \
    --max_len 500
