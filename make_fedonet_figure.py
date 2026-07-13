"""
make_fedonet_figure.py — the FEDONet-style space-time comparison figure.

Layout (matches the FEDONet paper's Figure 2):

    [ IC line ] [ Exact u(x,t) ] [ KAN u(x,t) ] [ KAN error ]
                [ Exact u(x,t) ] [ MLP u(x,t) ] [ MLP error ]

x-axis = t, y-axis = x, color = u. One representative test sample.
Requires trained KAN and MLP runs for the same pde/embedding/seed.

  python make_fedonet_figure.py --pde burgers --emb fourier --seed 0
"""
import os, sys, json, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, ".")
from data.st_generators import generate_dataset as _gen_smooth
from data.chaotic_st_generators import generate_dataset as _gen_chaotic
def generate_dataset(pde, **kw):
    if pde in ('ks','l96'):
        kw.pop('nu', None)  # chaotic gens don't take nu
        return _gen_chaotic(pde, **kw)
    return _gen_smooth(pde, **kw)
from models.deeponet import DeepONet

plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.titlesize": 10, "figure.dpi": 200,
                     "savefig.bbox": "tight"})


def load(tag, n_sensors, device="cpu"):
    run = f"runs_st/{tag}"
    cfg = json.load(open(f"{run}/config.json"))
    model = DeepONet(
        n_sensors=n_sensors, trunk_input_dim=2, latent_dim=cfg["latent_dim"],
        branch_hidden=[256,256,256], trunk_hidden=[128,128,128],
        trunk_type=cfg["trunk"], embedding_type=cfg["embedding"],
        n_frequencies=cfg["n_freq"], sigma=cfg["sigma"],
        kan_grid_size=cfg["kan_grid"], domain_ranges=[(0.0,1.0),(0.0,1.0)]).to(device)
    gp = f"{run}/best_grid.txt"
    if cfg["trunk"] == "kan" and os.path.exists(gp):
        g = int(open(gp).read().strip())
        if g > cfg["kan_grid"]:
            model.trunk_net.extend_grid(g)
    model.load_state_dict(torch.load(f"{run}/best.pt", map_location=device))
    model.eval()
    return model, cfg


def predict_field(model, u_ic, y_norm, n_x, n_t, device="cpu"):
    with torch.no_grad():
        u = torch.tensor(u_ic[None, :], dtype=torch.float32, device=device)
        y = torch.tensor(y_norm, dtype=torch.float32, device=device)
        p = model(u, y)[0].cpu().numpy()
    return p.reshape(n_x, n_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", default="burgers")
    ap.add_argument("--emb", default="fourier")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nu", type=float, default=0.008)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    # need a config to know n_x, n_t; read from the KAN run's meta
    meta = np.load(f"runs_st/{a.pde}_kan_{a.emb}_s{a.seed}/meta.npz")
    n_x, n_t = int(meta["n_x"]), int(meta["n_t"])
    L, T = float(meta["L"]), float(meta["T"])

    kan, _ = load(f"{a.pde}_kan_{a.emb}_s{a.seed}", n_x, a.device)
    mlp, _ = load(f"{a.pde}_mlp_{a.emb}_s{a.seed}", n_x, a.device)

    # fresh unseen test sample
    u, y, s, m2 = generate_dataset(a.pde, n_samples=4, n_x=n_x, n_t=n_t,
                                   n_sensors=n_x, nu=a.nu, seed=a.seed + 9999)
    y_norm = y.copy(); y_norm[:, 0] /= L; y_norm[:, 1] /= T
    idx = 0
    ic = u[idx]
    exact = s[idx].reshape(n_x, n_t)
    pk = predict_field(kan, ic, y_norm, n_x, n_t, a.device)
    pm = predict_field(mlp, ic, y_norm, n_x, n_t, a.device)
    ek, em = pk - exact, pm - exact

    x = meta["x"]; t = meta["t"]
    ext = [0, T, 0, L]
    vmin, vmax = exact.min(), exact.max()
    emax = max(np.abs(ek).max(), np.abs(em).max())

    fig = plt.figure(figsize=(15, 6))
    gs = GridSpec(2, 4, figure=fig, wspace=0.35, hspace=0.35)

    # IC line plot (spans left column, top)
    axic = fig.add_subplot(gs[0, 0])
    axic.plot(x, ic, "k-", lw=1.6)
    axic.set_title("Initial Condition $u(x,0)$")
    axic.set_xlabel("$x$"); axic.set_ylabel("$u$")

    def field(ax, F, title, cmap, lo, hi):
        im = ax.imshow(F, aspect="auto", origin="lower", cmap=cmap,
                       extent=ext, vmin=lo, vmax=hi)
        ax.set_title(title); ax.set_xlabel("$t$"); ax.set_ylabel("$x$")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # top row: exact | KAN | KAN error
    field(fig.add_subplot(gs[0, 1]), exact, "Exact $u(x,t)$", "jet", vmin, vmax)
    field(fig.add_subplot(gs[0, 2]), pk, "KAN-DeepONet", "jet", vmin, vmax)
    field(fig.add_subplot(gs[0, 3]), ek, "KAN Error", "seismic", -emax, emax)
    # bottom row: exact | MLP | MLP error
    field(fig.add_subplot(gs[1, 1]), exact, "Exact $u(x,t)$", "jet", vmin, vmax)
    field(fig.add_subplot(gs[1, 2]), pm, "MLP-DeepONet", "jet", vmin, vmax)
    field(fig.add_subplot(gs[1, 3]), em, "MLP Error", "seismic", -emax, emax)

    rk = np.linalg.norm(pk - exact) / np.linalg.norm(exact)
    rm = np.linalg.norm(pm - exact) / np.linalg.norm(exact)
    fig.suptitle(f"{a.pde.capitalize()} IC$\\to$trajectory: "
                 f"KAN rel-$L_2$ {rk:.1%}   MLP rel-$L_2$ {rm:.1%}",
                 fontsize=12, y=0.98)
    os.makedirs("figs", exist_ok=True)
    fig.savefig(f"figs/fedonet_{a.pde}.pdf")
    fig.savefig(f"figs/fedonet_{a.pde}.png", dpi=150)
    print(f"[fig] wrote figs/fedonet_{a.pde}.pdf/.png  "
          f"(KAN {rk:.1%}, MLP {rm:.1%})")


if __name__ == "__main__":
    main()
