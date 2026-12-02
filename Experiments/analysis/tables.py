"""
Prints the tables of the paper from the evaluations of results/ (see results.py).

    python analysis/tables.py              # every table
    python analysis/tables.py 5 6 8        # some of them
    python analysis/tables.py parameters   # Tables 4 and 9: numbers of parameters (built models, no results needed)

Accuracies: greedy decoding checked with SymPy (Eval_SymPy), in %. With 5 runs: mean ± std over the runs
(np.std); "(n runs)" when only n evaluations are finished; "-" when none is.
"""
import sys

from results import (DECAY_MODELS, PAPER_NAMES, RUNS, SRC_DIR, accuracies, mean_std)

DATASETS = ["fwd", "bwd", "fwd_bwd"]
COMP = ["comp_k1", "comp_k2", "comp_k3", "comp_k4"]


def print_table(title, header, rows):
    print(f"\n{title}")
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    for r in [header] + rows:
        print("  " + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def model_scale(size, epochs, runs):
    """Tables 5, 6, 12, 13: trained on FWD / BWD / FWD-BWD, evaluated on the three test sets."""
    rows = []
    for model in ["transformer", "tree_transformer_enc", "tree_transformer_enc_dec"]:
        for train in DATASETS:
            rows.append([PAPER_NAMES[model], f"Train_{train}"]
                        + [mean_std(accuracies(model, size, train, epochs, test, runs), nb_runs=len(runs))
                           for test in DATASETS])
    return ["Model", "Trained on"] + [f"Test_{d}" for d in DATASETS], rows


def multiple_decay(size, epochs, runs):
    """Tables 7, 14, 15, 16: trained and evaluated on FWD-BWD."""
    rows = [[PAPER_NAMES[m], mean_std(accuracies(m, size, "fwd_bwd", epochs, "fwd_bwd", runs), nb_runs=len(runs))]
            for m in ["transformer"] + DECAY_MODELS]
    return ["Model", "Test_fwd_bwd"], rows


def compositionality(size, epochs, runs):
    """Tables 8, 17, 18, 19: trained on FWD-BWD, evaluated on the additive compositionality datasets."""
    rows = [[PAPER_NAMES[m]] + [mean_std(accuracies(m, size, "fwd_bwd", epochs, k, runs), nb_runs=len(runs))
                                for k in COMP]
            for m in ["transformer"] + DECAY_MODELS]
    return ["Model", "k=1", "k=2", "k=3", "k=4"], rows


def parameter_matched():
    """Table 10: small, trained on FWD-BWD for 100 epochs, evaluated on its test set."""
    def acc(model):
        return accuracies(model, "small", "fwd_bwd", 100, "fwd_bwd")

    import numpy as np
    rows_a = [["Transformer (original)", 512, mean_std(acc("transformer"))],
              ["Transformer (matched)", 592, mean_std(acc("transformer_ff592"))],
              [PAPER_NAMES["tree_transformer_enc_dec_np16"], 512, mean_std(acc("tree_transformer_enc_dec_np16"))]]
    print_table("Table 10 (A): tree encoding versus a regular Transformer", ["Model", "d_ff", "Accuracy"], rows_a)

    rows_b = [["1", mean_std(acc("tree_transformer_enc_dec_np1")), "-", "-"]]
    for n_p, ff in [(2, 517), (4, 527), (8, 547), (16, 587)]:
        a, b = acc(f"tree_transformer_enc_dec_np{n_p}"), acc(f"tree_transformer_enc_dec_np1_ff{ff}")
        delta = f"{np.mean(a) - np.mean(b):+.2f}" if a and b else "-"
        rows_b.append([str(n_p), mean_std(a), mean_std(b), delta])
    print_table("Table 10 (B): multiple versus a single decay factor",
                ["n_p", "Enc-Dec_np", "Enc-Dec_np=1 (matched)", "Delta (pp)"], rows_b)


def parameters():
    """Tables 4 and 9: numbers of trainable parameters of the models, built as train.sh builds them."""
    import shlex
    import subprocess
    sys.path.insert(0, str(SRC_DIR))
    import torch
    from envs.get_env import get_env
    from main import create_parser
    from models.get_model import get_model

    models_sh = SRC_DIR.parent / "Experiments" / "models.sh"

    def count(model, size):
        out = subprocess.run(["bash", "-c", f'source "{models_sh.as_posix()}" && model_args {model} {size} '
                                            f'&& echo "${{MODEL_ARGS[@]}}"'],
                             capture_output=True, text=True, check=True).stdout
        params = create_parser().parse_args(["--task", "train_model", "--env_name", "SymbolicIntegration"]
                                            + shlex.split(out))
        net = get_model(get_env(params), params, torch.device("cpu"))
        return sum(p.numel() for p in net.parameters() if p.requires_grad)

    rows, base = [], {}
    for model in ["transformer", "tree_transformer_enc"] + DECAY_MODELS:
        row = [PAPER_NAMES[model]]
        for size in ["large", "small"]:
            n = count(model, size)
            base.setdefault(size, n)
            row += [f"{n:,}", f"{n - base[size]:+,} ({100 * (n - base[size]) / base[size]:+.2f}%)" if n != base[size] else ""]
        rows.append(row)
    print_table("Table 4: number of parameters", ["Model", "Large", "Δ", "Small", "Δ"], rows)

    rows = []
    for ref, matched in [(2, "tree_transformer_enc_dec_np1_ff517"), (4, "tree_transformer_enc_dec_np1_ff527"),
                         (8, "tree_transformer_enc_dec_np1_ff547"), (16, "tree_transformer_enc_dec_np1_ff587"),
                         (16, "transformer_ff592")]:
        n_ref, n = count(f"tree_transformer_enc_dec_np{ref}", "small"), count(matched, "small")
        rows.append([f"Enc-Dec_np={ref}", f"{n_ref:,}", matched, f"{n:,} ({100 * (n - n_ref) / n_ref:+.3f}%)"])
    print_table("Table 9 (and Table 10 (A)): parameter matching, small configuration",
                ["Reference", "Params", "Matched model", "Params (gap)"], rows)


TABLES = {
    "5":  lambda: print_table("Table 5: large, 100 epochs, 5 runs", *model_scale("large", 100, RUNS)),
    "6":  lambda: print_table("Table 6: small, 100 epochs, 5 runs", *model_scale("small", 100, RUNS)),
    "7":  lambda: print_table("Table 7: small, 100 epochs, 5 runs", *multiple_decay("small", 100, RUNS)),
    "8":  lambda: print_table("Table 8: small, 100 epochs, 5 runs", *compositionality("small", 100, RUNS)),
    "10": parameter_matched,
    "12": lambda: print_table("Table 12: large, 50 epochs, run 1", *model_scale("large", 50, [1])),
    "13": lambda: print_table("Table 13: small, 50 epochs, run 1", *model_scale("small", 50, [1])),
    "14": lambda: print_table("Table 14: large, 50 epochs, run 1", *multiple_decay("large", 50, [1])),
    "15": lambda: print_table("Table 15: large, 100 epochs, run 1", *multiple_decay("large", 100, [1])),
    "16": lambda: print_table("Table 16: small, 50 epochs, run 1", *multiple_decay("small", 50, [1])),
    "17": lambda: print_table("Table 17: large, 50 epochs, run 1", *compositionality("large", 50, [1])),
    "18": lambda: print_table("Table 18: large, 100 epochs, run 1", *compositionality("large", 100, [1])),
    "19": lambda: print_table("Table 19: small, 50 epochs, run 1", *compositionality("small", 50, [1])),
    "parameters": parameters,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or [t for t in TABLES if t != "parameters"]:
        if name not in TABLES:
            sys.exit(f"unknown table '{name}', one of: {', '.join(TABLES)}")
        TABLES[name]()
