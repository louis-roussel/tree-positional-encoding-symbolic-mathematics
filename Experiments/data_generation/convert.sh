#!/bin/bash
# Step 3: tokenises the integers and filters the pairs, giving the datasets used for training.
#
#   ./convert.sh <fwd|bwd|fwd_bwd>
#
# 1. num_to_INT: integers in signed positional notation (13 -> INT+ 1 3, Section 4.1)
# 2. prefix_INT_clean_and_remove_to_deep_to_long: removes the pairs whose input or output tree is
#    deeper than 25 or longer than 500 tokens, or cannot be parsed (e.g. AccumulationBounds)
#
# Input:  $DATASETS_DIR/<dataset>/split/data.{train,valid,test}
# Output: $DATASETS_DIR/<dataset>/data.{train,valid,test}   (read by train.sh and eval.sh)

source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

DATASET=$1
case $DATASET in
    fwd|bwd|fwd_bwd) ;;
    *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1 ;;
esac

FOLDER=$DATASETS_DIR/$DATASET
if [ "${DRY_RUN:-0}" != 1 ] && [ -e "$FOLDER/data.train" ]; then
    echo "$FOLDER/data.train already exists: delete $FOLDER/data.* to convert again" >&2
    exit 1
fi

# convert_dataset reads <exper_path>/data.{train,valid,test}, writes data.{...}.<convert_name>
convert() {
    run "$PYTHON" "$MAIN" \
        --task convert_dataset \
        --env_name "$ENV_NAME" \
        --exper_path "$1" \
        --convert_name "$2" || exit 1
}

convert "$FOLDER/split" num_to_INT
run mkdir -p "$FOLDER/converted"
for SPLIT in train valid test; do
    run mv "$FOLDER/split/data.$SPLIT.num_to_INT" "$FOLDER/converted/data.$SPLIT"
done

convert "$FOLDER/converted" prefix_INT_clean_and_remove_to_deep_to_long
for SPLIT in train valid test; do
    run mv "$FOLDER/converted/data.$SPLIT.prefix_INT_clean_and_remove_to_deep_to_long" "$FOLDER/data.$SPLIT"
done
