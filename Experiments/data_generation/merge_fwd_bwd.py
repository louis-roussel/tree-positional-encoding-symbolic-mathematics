"""
Step 2 bis: builds the FWD-BWD dataset from the FWD and BWD splits (Section 4.1).

    python merge_fwd_bwd.py [datasets_dir]

For each split (train, valid, test), the FWD and BWD pairs are concatenated. Then:
  - pairs present in both valid and test are removed from both,
  - pairs of valid or test are removed from train,
  - duplicates are aggregated within each split ("count|pair" lines, as written by split.sh).

Input:  <datasets_dir>/fwd/split/data.{train,valid,test}, <datasets_dir>/bwd/split/data.{...}
Output: <datasets_dir>/fwd_bwd/split/data.{train,valid,test}
datasets_dir defaults to $DATASETS_DIR, or to ../datasets.
"""
import os
import sys
from collections import Counter
from pathlib import Path

SPLITS = ["train", "valid", "test"]


def revlex(s):
    return tuple(-ord(c) for c in s)


def read_pairs(path):
    """Lines "count|pair" -> list of "pair" (the count is dropped, as `cut -d'|' -f2-`)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("|", 1)[1] for line in f]


def write_counts(path, pairs):
    counts = Counter(pairs)
    sorted_counts = sorted(counts.items(), key=lambda x: (-x[1], revlex(x[0])))
    with open(path, "w", encoding="utf-8") as f:
        for pair, count in sorted_counts:
            f.write(f"{count}|{pair}\n")


def main(datasets_dir):
    out_folder = datasets_dir / "fwd_bwd" / "split"
    if out_folder.exists():
        sys.exit(f"{out_folder} already exists: delete it to merge again")

    pairs = {
        split: read_pairs(datasets_dir / "fwd" / "split" / f"data.{split}")
             + read_pairs(datasets_dir / "bwd" / "split" / f"data.{split}")
        for split in SPLITS
    }

    test, valid = set(pairs["test"]), set(pairs["valid"])
    shared = test & valid
    test, valid = test - shared, valid - shared
    train = [pair for pair in pairs["train"] if pair not in test and pair not in valid]

    out_folder.mkdir(parents=True)
    write_counts(out_folder / "data.train", train)
    write_counts(out_folder / "data.valid", valid)
    write_counts(out_folder / "data.test", test)
    for split in SPLITS:
        with open(out_folder / f"data.{split}", encoding="utf-8") as f:
            print(f"data.{split}: {sum(1 for _ in f)} unique pairs")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        datasets_dir = Path(sys.argv[1])
    else:
        default = Path(__file__).resolve().parent.parent / "datasets"
        datasets_dir = Path(os.environ.get("DATASETS_DIR", default))
    main(datasets_dir)
