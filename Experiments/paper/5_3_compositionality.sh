#!/bin/bash
# Section 5.3 / Appendix A.3: additive compositionality, k in {1, 2, 3, 4}.
# Transformer and Tree-Transformer-Enc-Dec_{np=1,2,4,8,16}, trained on FWD-BWD:
#   small, 100 epochs, 5 runs: Table 8
#   large 50 epochs, large 100 epochs, small 50 epochs, 1 run: Tables 17, 18 and 19
#
#   ./paper/5_3_compositionality.sh [eval|all]   (see paper/common.sh; nothing to train here)
# Needs the models of 5_1_model_scale.sh and 5_2_multiple_decay_factors.sh. The datasets are built
# (data_generation/compositionality.py) from the evaluations on the test set of FWD-BWD of the first run of
# the 32 models trained on FWD-BWD, if they do not exist yet.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh" "$@"

[ "$PHASE" = train ] && exit 0

if [ ! -d "$DATASETS_DIR/compositionality" ]; then
    if [ "${LIST:-0}" = 1 ]; then
        echo "$PYTHON $EXPERIMENTS_DIR/data_generation/compositionality.py"
    else
        "$PYTHON" "$EXPERIMENTS_DIR/data_generation/compositionality.py" || exit 1
    fi
fi

for SIZE in small large; do
    for EPOCHS in 100 50; do
        [ "$SIZE" = small ] && [ "$EPOCHS" = 100 ] && RUN_LIST=$RUNS || RUN_LIST=1
        for RUN in $RUN_LIST; do
            for MODEL in transformer $DECAY_MODELS; do
                for K in 1 2 3 4; do
                    evaluate "$MODEL" "$SIZE" fwd_bwd "$EPOCHS" "$RUN" "comp_k$K"
                done
            done
        done
    done
done
