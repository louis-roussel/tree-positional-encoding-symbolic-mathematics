#!/bin/bash
# Step 2: merges every generated file, removes duplicates and splits into train / valid / test.
#
#   ./split.sh <fwd|bwd>
#
# Input:  $DATASETS_DIR/<fwd|bwd>/generation/*/data   (see generate.sh)
# Output: $DATASETS_DIR/<fwd|bwd>/split/data.{train,valid,test}   (5,000 pairs for valid and test,
#         before the filtering of convert.sh)
# TEST_VALID_SIZE=<n>: n pairs for valid and test instead of 5,000 (quick tests).

source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

DATASET=$1
case $DATASET in
    fwd|bwd) ;;
    *) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1 ;;
esac

FOLDER=$DATASETS_DIR/$DATASET
if [ "${DRY_RUN:-0}" != 1 ] && [ -e "$FOLDER/split" ]; then
    echo "$FOLDER/split already exists: delete it to split again" >&2
    exit 1
fi

run mkdir -p "$FOLDER/split"
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "cat $FOLDER/generation/*/data > $FOLDER/split/data"
else
    cat "$FOLDER"/generation/*/data > "$FOLDER/split/data" || exit 1
fi

# writes data.counts (unique pairs, "count|pair"), then data.train, data.valid and data.test
run "$PYTHON" "$MAIN" \
    --task split_dataset \
    --exper_path "$FOLDER/split" \
    --test_valid_size "${TEST_VALID_SIZE:-5000}"
