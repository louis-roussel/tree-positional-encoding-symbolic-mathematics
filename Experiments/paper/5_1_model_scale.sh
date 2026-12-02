#!/bin/bash
# Section 5.1 / Appendix A.1: Transformer, Tree-Transformer-Enc and Tree-Transformer-Enc-Dec,
# small and large, trained on FWD, BWD and FWD-BWD, evaluated on the three test sets.
#   100 epochs, 5 runs: Tables 5 and 6, Figure 2
#   50 epochs, 1 run:   Tables 12 and 13
#
#   ./paper/5_1_model_scale.sh [train|eval|all]   (see paper/common.sh)
# Needs the datasets fwd, bwd and fwd_bwd (see data_generation/).

source "$(dirname "${BASH_SOURCE[0]}")/common.sh" "$@"

MODELS="transformer tree_transformer_enc tree_transformer_enc_dec"

for SIZE in small large; do
    for MODEL in $MODELS; do
        for TRAIN_DATASET in fwd bwd fwd_bwd; do
            for EPOCHS in 100 50; do
                [ "$EPOCHS" = 100 ] && RUN_LIST=$RUNS || RUN_LIST=1
                for RUN in $RUN_LIST; do
                    train "$MODEL" "$SIZE" "$TRAIN_DATASET" "$EPOCHS" "$RUN"
                    for TEST_SET in fwd bwd fwd_bwd; do
                        evaluate "$MODEL" "$SIZE" "$TRAIN_DATASET" "$EPOCHS" "$RUN" "$TEST_SET"
                    done
                done
            done
        done
    done
done
