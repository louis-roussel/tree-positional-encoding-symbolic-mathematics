"""
Figures 4 to 7: what the models learn in the tree positional encoding (Section 6.2), for
Tree-Transformer-Enc-Dec_{np=1,2,4,8,16} trained on FWD-BWD for 100 epochs
(small: 5 runs, Figures 4 and 5; large: run 1, Figures 6 and 7).

    python analysis/decay_factors.py [output folder]     (default: analysis/figures)

- Figures 4 and 6: the learned decay factors rho_j = tanh(p_j) of the encoder and of the decoder, against
  their initial values.
- Figures 5 and 7: relative weight of the ancestor at distance delta of a node v in its positional code,
  before (norm of z) and after (norm of W_tree z) the learned projection (see analyse()).
The plots are plain matplotlib.
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from results import RUNS, model_folder  # noqa: E402

NUM_PS = [1, 2, 4, 8, 16]
CONFIGS = {"small": RUNS, "large": [1]}
# branching factor n and depth D of the tree positional encoding (models.sh)
N, D = 2, 25


def g(p):
    """Depth-scaling vectors g(rho_j) = alpha_j (1_n || rho_j 1_n || ... || rho_j^(D-1) 1_n), rho_j = tanh(p_j),
    alpha_j = sqrt(nD/2) sqrt(1 - rho_j^2): [n_p, n*D]."""
    rho = torch.tanh(p.double())
    depth = torch.arange(D, dtype=torch.float64).repeat_interleave(N)
    return rho[:, None] ** depth[None, :] * torch.sqrt(1 - rho ** 2)[:, None] * math.sqrt(N * D / 2)


def analyse(state_dict, part):
    """For the tree positional encoding of the encoder or of the decoder.
    For each coordinate of the tree-position code c_v, take the code c with only that branching decision,
    build its decay-weighted codes z^(j) = c * g(rho_j), concatenate them into z = z^(1) || ... || z^(n_p),
    and project it: W_tree z is what this branching decision adds to the token embedding (h_v = e_v + W_tree z_v).
    Returns:
    - rho: the learned decay factors rho_j = tanh(p_j)
    - by_rho: for each block delta of c_v (the branching decision delta levels above v, left and right child
      together), the norm of z, relative to delta = 0 (before the projection)
    - real: the same with the norm of W_tree z (after the projection)"""
    p = state_dict[f"{part}.tree_positional_embedding.p"]
    W = state_dict[f"{part}.tree_positional_embedding.project_linear.weight"].double()  # W_tree: [d, n_p*n*D]
    G = g(p)                                                                              # [n_p, n*D]
    codes = torch.eye(N * D, dtype=torch.float64)                                         # one code per row
    z = torch.cat([codes * G[j][None, :] for j in range(G.shape[0])], dim=1)              # [n*D, n_p*n*D]
    projected = z @ W.T                                                                   # [n*D, d]
    by_rho = torch.stack([z[N * k:N * (k + 1)].norm() for k in range(D)])
    real = torch.stack([projected[N * k:N * (k + 1)].norm() for k in range(D)])
    return {"rho": torch.tanh(p).numpy(),
            "by_rho": (by_rho / by_rho[0]).numpy(),
            "real": (real / real[0]).numpy()}


def load(config):
    """results[part][num_p] = list of analyses, one per run with a trained model."""
    results = {part: {num_p: [] for num_p in NUM_PS} for part in ["encoder", "decoder"]}
    for num_p in NUM_PS:
        for run in CONFIGS[config]:
            path = model_folder(f"tree_transformer_enc_dec_np{num_p}", config, "fwd_bwd", 100, run) / "best_model.pt"
            if not path.is_file():
                continue
            state_dict = torch.load(path, map_location="cpu")
            for part in results:
                results[part][num_p].append(analyse(state_dict, part))
    return results


def plot_rho(results, config, path):
    # initial values, the same in every run: p = linspace(0.65, 0.99, n_p)
    fig, axes = plt.subplots(2, len(NUM_PS), figsize=(16, 6), sharey=True)
    for i, part in enumerate(["encoder", "decoder"]):
        for col, num_p in enumerate(NUM_PS):
            ax, js = axes[i, col], np.arange(1, num_p + 1)
            ax.scatter(js, np.tanh(np.linspace(0.65, 0.99, num_p)), marker="_", color="gray", label="initial value")
            runs = results[part][num_p]
            if runs:
                values = np.array([r["rho"] for r in runs])
                ax.errorbar(js, values.mean(axis=0), yerr=values.std(axis=0) if len(runs) > 1 else None,
                            fmt="_", label=f"learned value ({len(runs)} run{'s' if len(runs) > 1 else ''})")
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{part}, n_p = {num_p}")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"written: {path}")


def plot_depth_profiles(results, config, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for i, part in enumerate(["encoder", "decoder"]):
        for j, (key, when) in enumerate([("by_rho", "before"), ("real", "after")]):
            ax = axes[i, j]
            for num_p in NUM_PS:
                runs = results[part][num_p]
                if not runs:
                    continue
                values = np.array([r[key] for r in runs])
                mean, std = values.mean(axis=0), values.std(axis=0)
                line, = ax.plot(np.arange(D), mean, label=f"n_p = {num_p}")
                ax.fill_between(np.arange(D), mean - std, mean + std, color=line.get_color(), alpha=0.2, linewidth=0)
            ax.set_title(f"{part}, {when} the projection by W_tree")
            if i == 1:
                ax.set_xlabel("distance (in levels) from v to the ancestor")
            if j == 0:
                ax.set_ylabel("relative weight of the ancestor")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"written: {path}")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for config, (fig_rho, fig_depth) in {"small": (4, 5), "large": (6, 7)}.items():
        results = load(config)
        plot_rho(results, config, out / f"figure_{fig_rho}_decay_factors_{config}.png")
        plot_depth_profiles(results, config, out / f"figure_{fig_depth}_depth_profiles_{config}.png")
