"""
Figures 2 and 3: training curves, i.e. accuracy on the validation set of FWD-BWD (token-level evaluation,
Eval_Syntax) after each epoch, mean ± std over the 5 runs, for the models trained on FWD-BWD for 100 epochs.

    python analysis/training_curves.py [output folder]     (default: analysis/figures)

The curves are read from the train.log files (results.training_curve). The plots are plain matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from results import DECAY_MODELS, PAPER_NAMES, RUNS, training_curve  # noqa: E402


def mean_curve(model, size):
    """Mean and std over the runs of the accuracy per epoch (epochs present in every run)."""
    curves = [c["accuracy"] for c in (training_curve(model, size, "fwd_bwd", 100, run) for run in RUNS) if c]
    if not curves:
        return None
    length = min(len(c) for c in curves)
    values = np.array([c[:length] for c in curves])
    return np.arange(1, length + 1), values.mean(axis=0), values.std(axis=0), len(curves)


def plot(models, title, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for model, size in models:
        curve = mean_curve(model, size)
        if curve is None:
            continue
        epochs, mean, std, nb_runs = curve
        line, = ax.plot(epochs, mean, label=f"{PAPER_NAMES[model]} ({size}, {nb_runs} runs)")
        ax.fill_between(epochs, mean - std, mean + std, color=line.get_color(), alpha=0.2, linewidth=0)
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"written: {path}")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot([(m, s) for s in ["small", "large"] for m in ["transformer", "tree_transformer_enc", "tree_transformer_enc_dec"]],
         "Figure 2", out / "figure_2_training_curves.png")
    plot([(m, "small") for m in DECAY_MODELS + ["transformer"]],
         "Figure 3", out / "figure_3_training_curves_decay_factors.png")
