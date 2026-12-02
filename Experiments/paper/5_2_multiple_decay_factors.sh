#!/bin/bash
# Section 5.2 / Appendix A.2: Tree-Transformer-Enc-Dec with np in {1, 2, 4, 8, 16} decay factors,
# trained on FWD-BWD and evaluated on its test set, against the Transformer.
#   small, 100 epochs, 5 runs: Table 7, Figure 3 (and Figures 4 and 5, see analysis/)
#   large 50 and 100 epochs, small 50 epochs, 1 run: Tables 14, 15 and 16 (and Figures 6 and 7)
#
#   ./paper/5_2_multiple_decay_factors.sh [train|eval|all]   (see paper/common.sh)
# Needs the dataset fwd_bwd (see data_generation/). The Transformer models are the ones of
# 5_1_model_scale.sh (same configurations): they are trained there, not here.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh" "$@"

for SIZE in small large; do
    for EPOCHS in 100 50; do
        [ "$SIZE" = small ] && [ "$EPOCHS" = 100 ] && RUN_LIST=$RUNS || RUN_LIST=1
        for RUN in $RUN_LIST; do
            for MODEL in $DECAY_MODELS; do
                train "$MODEL" "$SIZE" fwd_bwd "$EPOCHS" "$RUN"
                evaluate "$MODEL" "$SIZE" fwd_bwd "$EPOCHS" "$RUN" fwd_bwd
            done
        done
    done
done
