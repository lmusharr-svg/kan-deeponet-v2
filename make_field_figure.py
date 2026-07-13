"""
make_field_figure.py — FEDONet-style field comparison figure.

For a representative test sample of each PDE, shows a row:
    input function | ground truth | KAN prediction | MLP prediction | error
as colormaps (1D PDEs as line/heatmap, 2D Darcy as 2D fields). This is the
qualitative companion to the quantitative bar chart — it SHOWS why one trunk
wins by displaying where each prediction deviates from truth.

Run on ISAAC (needs trained checkpoints in runs/ and the data generators):
    python make_field_figure.py --pde ks
    python make_field_figure.py --pde darcy
"""
import os, sys, json, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, ".")
from configs.config import (ExperimentConfig, DataConfig, ModelConfig,
                            SpectralConfig, TrainConfig)
from data.PDE_generators import generate_dataset
from models.deeponet import build_model

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 10,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def cfg_from_json(d):
    return ExperimentConfig(data=DataConfig(**d["data"]), model=ModelConfig(**d["model"]),
                            spectral=SpectralConfig(**d["spectral"]), train=TrainConfig(**d["train"]))


def load_model(tag, device="cpu"):
    run = f"runs/{tag}"
    cfg = cfg_from_json(json.load(open(f"{run}/config.json")))
    model = build_model(cfg).to(device)
    gpath = f"{run}/best_grid.txt"
    ckpt = torch.load(f"{run}/best.pt", map_location=device)
    if cfg.model.trunk_type == "kan" and os.path.exists(gpath):
        g = int(open(gpath).read().strip())
        if g > cfg.model.kan_grid_size:
            model.trunk_net.extend_grid(g)
    model.load_state_dict(ckpt); model.eval()
    return model, cfg


def predict(model, u_sample, y_trunk, device="cpu"):
    with torch.no_grad():
        u = torch.tensor(u_sample[None, :], dtype=torch.float32, device=device)
        y = torch.tensor(y_trunk, dtype=torch.float32, device=device)
        return model(u, y)[0].cpu().numpy()


def figure_1d(pde, seed=0, emb="fourier", device="cpu"):
    """Row of line plots for a 1D PDE: truth vs KAN vs MLP, plus error."""
    kan, cfg = load_model(f"{pde}_kan_{emb}_s{seed}", device)
    mlp, _   = load_model(f"{pde}_mlp_{emb}_s{seed}", device)
    gk = dict(n_samples=64, resolution=cfg.data.resolution,
              n_sensors=cfg.data.n_sensors_branch, n_eval=cfg.data.n_eval,
              seed=cfg.train.seed + 777)   # fresh sample, not from training
    if cfg.data.chaotic: gk["n_skip"] = cfg.data.n_skip
    out = generate_dataset(pde, **gk)
    u, y, s = out[0], out[1], out[2]
    idx = 0
    x = y[:, 0]
    truth = s[idx]
    pk = predict(kan, u[idx], y, device)
    pm = predict(mlp, u[idx], y, device)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    axs[0].plot(x, truth, "k-", lw=2, label="ground truth")
    axs[0].plot(x, pk, color="#DD8452", lw=1.6, ls="--", label="KAN")
    axs[0].plot(x, pm, color="#4C72B0", lw=1.6, ls=":", label="MLP")
    axs[0].set_title(f"{pde.upper()} — prediction"); axs[0].set_xlabel("$x$")
    axs[0].set_ylabel("$u$"); axs[0].legend(frameon=False)
    axs[1].plot(x, np.abs(pk - truth), color="#DD8452", label="KAN error")
    axs[1].plot(x, np.abs(pm - truth), color="#4C72B0", label="MLP error")
    axs[1].set_title("pointwise |error|"); axs[1].set_xlabel("$x$")
    axs[1].legend(frameon=False)
    os.makedirs("figs", exist_ok=True)
    fig.savefig(f"figs/field_{pde}.pdf"); fig.savefig(f"figs/field_{pde}.png")
    print(f"[fig] wrote figs/field_{pde}.pdf/.png")


def figure_2d(seed=0, emb="chebyshev", device="cpu"):
    """FEDONet-style 2D field row for Darcy: truth | KAN | MLP | errors."""
    kan, cfg = load_model(f"darcy_kan_{emb}_s{seed}", device)
    mlp, _   = load_model(f"darcy_mlp_{emb}_s{seed}", device)
    res = cfg.data.resolution
    out = generate_dataset("darcy", n_samples=8, resolution=res,
                           n_sensors=cfg.data.n_sensors_branch,
                           n_eval=res, seed=cfg.train.seed + 777)
    u, y, s = out[0], out[1], out[2]
    idx = 0
    n = int(np.sqrt(s.shape[1]))
    truth = s[idx].reshape(n, n)
    pk = predict(kan, u[idx], y, device).reshape(n, n)
    pm = predict(mlp, u[idx], y, device).reshape(n, n)
    ek, em = np.abs(pk - truth), np.abs(pm - truth)
    vmax = truth.max(); emax = max(ek.max(), em.max())

    fig = plt.figure(figsize=(15, 3.2))
    gs = GridSpec(1, 5, figure=fig, wspace=0.3)
    fields = [(truth, "ground truth", "viridis", 0, vmax),
              (pk, "KAN prediction", "viridis", 0, vmax),
              (pm, "MLP prediction", "viridis", 0, vmax),
              (ek, "KAN |error|", "magma", 0, emax),
              (em, "MLP |error|", "magma", 0, emax)]
    for i, (F, t, cm, lo, hi) in enumerate(fields):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(F, cmap=cm, vmin=lo, vmax=hi, origin="lower")
        ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    os.makedirs("figs", exist_ok=True)
    fig.savefig("figs/field_darcy.pdf"); fig.savefig("figs/field_darcy.png")
    print("[fig] wrote figs/field_darcy.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emb", default="fourier")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.pde == "darcy":
        figure_2d(a.seed, a.emb if a.emb != "fourier" else "chebyshev", a.device)
    else:
        figure_1d(a.pde, a.seed, a.emb, a.device)
