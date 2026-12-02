#!/bin/bash
# Section 6.2: parameter-matched baselines (Tables 9 and 10). The feedforward dimension d_ff of
# the small Transformer and of the small Tree-Transformer-Enc-Dec_{np=1} is enlarged to match the
# number of parameters of Tree-Transformer-Enc-Dec_{np=2,4,8,16}:
#   transformer_ff592                    matches np=16
#   tree_transformer_enc_dec_np1_ff517   matches np=2
#   tree_transformer_enc_dec_np1_ff527   matches np=4
#   tree_transformer_enc_dec_np1_ff547   matches np=8
#   tree_transformer_enc_dec_np1_ff587   matches np=16
# Small configuration, trained on FWD-BWD for 100 epochs, 5 runs, evaluated on its test set.
# The models they are compared with come from 5_2_multiple_decay_factors.sh.
#
#   ./paper/6_2_parameter_matched.sh [train|eval|all]   (see paper/common.sh)

source "$(dirname "${BASH_SOURCE[0]}")/common.sh" "$@"

MODELS="transformer_ff592 tree_transformer_enc_dec_np1_ff517 tree_transformer_enc_dec_np1_ff527 tree_transformer_enc_dec_np1_ff547 tree_transformer_enc_dec_np1_ff587"

for RUN in $RUNS; do
    for MODEL in $MODELS; do
        train "$MODEL" small fwd_bwd 100 "$RUN"
        evaluate "$MODEL" small fwd_bwd 100 "$RUN" fwd_bwd
    done
done
