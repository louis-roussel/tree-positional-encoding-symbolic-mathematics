"""
Step 4: builds the additive compositionality datasets (Sections 3.2 and 4.1).

    python compositionality.py [--seed 0] [--pool_size 1000] [--dataset_size 1000]

1. Pool: the test pairs of FWD-BWD correctly solved (greedy decoding checked with SymPy,
   Eval_SymPy) by each of the 32 models trained on FWD-BWD, in the first run: Transformer,
   Tree-Transformer-Enc, Tree-Transformer-Enc-Dec and Tree-Transformer-Enc-Dec_{np=1,2,4,8,16},
   small and large, 50 and 100 epochs.
2. k = 1: 1,000 distinct pairs of this intersection, whose input has at most 200 characters.
3. k = 2, 3, 4: sets of k pairs of the k = 1 pool, turned into sums with the prefix operator Add,
   Add src_1 (Add src_2 ... (Add src_k-1 src_k) ...), the same for the outputs. Sums whose input has
   more than 200 characters are discarded, until 1,000 distinct sums are kept.

Input:  $RESULTS_DIR/train_fwd_bwd/<model>_<size>_<epochs>ep/run_1/eval_on_fwd_bwd/
        eval_test_check_integration.greedy_eval   (see eval.sh and paper/5_3_compositionality.sh)
Output: $DATASETS_DIR/compositionality/data.compositionality_k_{1,2,3,4}   (read by eval.sh)
        data.compositionality_k_{1,2,3,4}.detailed: the summands of each sum
        intersection: the pool of step 1
The length limit is in characters of the input in prefix notation (at most 58 tokens in practice).
"""
import argparse
import ast
import os
import random
import sys
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
# the 32 models trained on FWD-BWD (paper/5_1_model_scale.sh and paper/5_2_multiple_decay_factors.sh)
MODELS = [f"{model}_{size}_{epochs}ep"
          for model in ["transformer", "tree_transformer_enc", "tree_transformer_enc_dec",
                        "tree_transformer_enc_dec_np1", "tree_transformer_enc_dec_np2", "tree_transformer_enc_dec_np4",
                        "tree_transformer_enc_dec_np8", "tree_transformer_enc_dec_np16"]
          for size in ["small", "large"]
          for epochs in [100, 50]]
POOL_SIZE = 1000
DATASET_SIZE = 1000
MAX_CHARS = 200
K_VALUES = [2, 3, 4]
MAX_TRIES = 10_000_000


def solved_pairs(greedy_eval_file):
    """(src, tgt) pairs, as space-separated tokens, verified as correct in a greedy_eval file."""
    pairs = set()
    src = tgt = None
    with open(greedy_eval_file, encoding="utf-8") as f:
        for line in f:
            if line.startswith("src:"):
                src = " ".join(ast.literal_eval(line[len("src:"):].strip()))
            elif line.startswith("tgt:"):
                tgt = " ".join(ast.literal_eval(line[len("tgt:"):].strip()))
            elif line.startswith("verify:"):
                # verify: (<SymPy expression>, True|False)
                if line.rstrip().endswith(", True)"):
                    pairs.add((src, tgt))
                src = tgt = None
    return pairs


def nested_sum(terms):
    """[a, b, c] -> "Add a Add b c", i.e. Add a (Add b c), as in the paper."""
    expr = terms[-1]
    for term in reversed(terms[:-1]):
        expr = f"Add {term} {expr}"
    return expr


def write_dataset(out_folder, k, examples):
    """examples: list of lists of (src, tgt) summands."""
    with open(out_folder / f"data.compositionality_k_{k}", "w", encoding="utf-8") as f, \
         open(out_folder / f"data.compositionality_k_{k}.detailed", "w", encoding="utf-8") as f_detailed:
        for i, summands in enumerate(examples, start=1):
            src = nested_sum([s for s, _ in summands])
            tgt = nested_sum([t for _, t in summands])
            f.write(f"k{k}d{i}|{src}\t{tgt}\n")
            for j, (s, t) in enumerate(summands, start=1):
                f_detailed.write(f"f{j}d{i}|{s}\t{t}\n")
            f_detailed.write("====================\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pool_size", type=int, default=POOL_SIZE, help="size of the k = 1 dataset (paper: 1000)")
    parser.add_argument("--dataset_size", type=int, default=DATASET_SIZE, help="size of the k > 1 datasets (paper: 1000)")
    args = parser.parse_args()
    random.seed(args.seed)

    results_dir = Path(os.environ.get("RESULTS_DIR", EXPERIMENTS_DIR / "results"))
    datasets_dir = Path(os.environ.get("DATASETS_DIR", EXPERIMENTS_DIR / "datasets"))
    out_folder = datasets_dir / "compositionality"
    if out_folder.exists():
        sys.exit(f"{out_folder} already exists: delete it to build the datasets again")

    # 1. intersection of the pairs solved by every model
    solved = []
    for model in MODELS:
        eval_file = (results_dir / "train_fwd_bwd" / model / "run_1" / "eval_on_fwd_bwd"
                     / "eval_test_check_integration.greedy_eval")
        if not eval_file.is_file():
            sys.exit(f"missing evaluation: {eval_file}")
        solved.append(solved_pairs(eval_file))
        print(f"{model}: {len(solved[-1])} solved pairs")
    intersection = sorted(set.intersection(*solved))
    print(f"intersection: {len(intersection)} pairs")

    # 2. k = 1
    short = [pair for pair in intersection if len(pair[0]) <= MAX_CHARS]
    if len(short) < args.pool_size:
        sys.exit(f"only {len(short)} pairs of at most {MAX_CHARS} characters, {args.pool_size} needed")
    pool = random.sample(short, args.pool_size)

    out_folder.mkdir(parents=True)
    with open(out_folder / "intersection", "w", encoding="utf-8") as f:
        for src, tgt in intersection:
            f.write(f"|{src}\t{tgt}\n")
    write_dataset(out_folder, 1, [[pair] for pair in pool])

    # 3. k = 2, 3, 4
    for k in K_VALUES:
        seen, examples = set(), []
        for _ in range(MAX_TRIES):
            summands = random.sample(pool, k)
            src = nested_sum([s for s, _ in summands])
            if len(src) > MAX_CHARS or src in seen:
                continue
            seen.add(src)
            examples.append(summands)
            if len(examples) == args.dataset_size:
                break
        else:
            sys.exit(f"k={k}: only {len(examples)} sums found")
        write_dataset(out_folder, k, examples)
        print(f"k={k}: {len(examples)} sums")


if __name__ == "__main__":
    main()
