#!/bin/bash
# Model definitions, with the names of the paper.
#
#   model                          paper
#   transformer                    Transformer
#   tree_transformer_enc           Tree-Transformer-Enc
#   tree_transformer_enc_dec       Tree-Transformer-Enc-Dec
#   tree_transformer_enc_dec_np<N> Tree-Transformer-Enc-Dec_{np=N}, N in {1,2,4,8,16}
#
# Any model name can end with _ff<D> to set the feedforward dimension d_ff to D
# (parameter-matched baselines, Section 6.2): transformer_ff592,
# tree_transformer_enc_dec_np1_ff517, _ff527, _ff547, _ff587.
#
#   size   d (emb_dim)  d_ff  heads  encoder/decoder layers   (Table 3 of the paper)
#   small  128          512   4      4
#   large  512          2048  8      6

# model_args <model> <small|large>: fills the MODEL_ARGS array with the arguments of src/main.py
model_args() {
    local model=$1 size=$2 ff=""

    case $size in
        small) MODEL_ARGS=(--emb_dim 128 --dim_feedforward 512  --nhead 4 --num_encoder_layers 4 --num_decoder_layers 4) ;;
        large) MODEL_ARGS=(--emb_dim 512 --dim_feedforward 2048 --nhead 8 --num_encoder_layers 6 --num_decoder_layers 6) ;;
        *) echo "unknown size '$size' (small|large)" >&2; return 1 ;;
    esac

    if [[ $model =~ ^(.*)_ff([0-9]+)$ ]]; then
        model=${BASH_REMATCH[1]}
        ff=${BASH_REMATCH[2]}
    fi

    # tree positional encoding: branching factor n=2, depth D=25 (Section 4.2)
    local tree=(--branching_factor 2 --max_depth_tree 25)

    case $model in
        transformer)              MODEL_ARGS+=(--model_name Transformer) ;;
        tree_transformer_enc)     MODEL_ARGS+=(--model_name TreeTransformerEnc "${tree[@]}") ;;
        tree_transformer_enc_dec) MODEL_ARGS+=(--model_name TreeTransformerEncDec "${tree[@]}") ;;
        tree_transformer_enc_dec_np1|tree_transformer_enc_dec_np2|tree_transformer_enc_dec_np4|tree_transformer_enc_dec_np8|tree_transformer_enc_dec_np16)
                                  MODEL_ARGS+=(--model_name TreeTransformerMultipleP --num_p "${model##*_np}" "${tree[@]}") ;;
        *) echo "unknown model '$model' (see models.sh)" >&2; return 1 ;;
    esac

    # the last --dim_feedforward wins in argparse
    [ -n "$ff" ] && MODEL_ARGS+=(--dim_feedforward "$ff")
    return 0
}
