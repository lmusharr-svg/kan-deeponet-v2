"""
train.py — single training entry point for kan-deeponet-v2.

  python train.py --pde ks --trunk kan --embedding none --n_skip 10 --seed 0

Writes everything for one run under runs/<tag>/:
  config.json   the full resolved ExperimentConfig
  best.pt       best-val checkpoint (model state_dict)
  metrics.csv   per-epoch train/val loss (+ grid size if extension on)
  log.txt       stdout mirror

Batch-mode DeepONet: each item is (branch (S,), trunk (P,d), target (P,)).
Loss is relative L2 over the field (standard operator-learning metric), not
raw MSE — comparable across PDEs of different magnitudes.
"""

import argparse, os, csv, sys, time
import numpy as np
import torch
import torch.nn as nn

from configs.config import ExperimentConfig
from data.PDE_generators import generate_dataset
from data.dataset import create_dataloaders
from models.deeponet import build_model


def relative_l2(pred, target, eps=1e-8):
    """Mean over batch of ||pred-target||_2 / ||target||_2 (per-sample)."""
    num = torch.linalg.norm(pred - target, dim=-1)
    den = torch.linalg.norm(target, dim=-1) + eps
    return (num / den).mean()


class Tee:
    def __init__(self, path):
        self.f = open(path, "w"); self.stdout = sys.stdout
    def write(self, m): self.stdout.write(m); self.f.write(m); self.f.flush()
    def flush(self): self.stdout.flush(); self.f.flush()


def evaluate_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for u, y, s in loader:
            u, y, s = u.to(device), y.to(device), s.to(device)
            pred = model(u, y[0] if y.dim() == 3 else y)
            tot += relative_l2(pred, s).item() * u.shape[0]; n += u.shape[0]
    return tot / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", required=True)
    p.add_argument("--trunk", choices=["mlp", "kan"], default="kan")
    p.add_argument("--embedding", choices=["none", "fourier", "chebyshev", "hybrid"],
                   default="none")
    p.add_argument("--n_samples", type=int, default=2000)
    p.add_argument("--n_skip", type=int, default=10)
    p.add_argument("--resolution", type=int, default=0, help="0 = PDE default")
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--kan_grid", type=int, default=5)
    p.add_argument("--kan_layernorm", action="store_true")
    p.add_argument("--grid_ext", nargs="*", default=[],
                   help='schedule as "epoch:newgrid", e.g. --grid_ext 60:10 120:20')
    p.add_argument("--n_freq", type=int, default=64)
    p.add_argument("--sigma", type=float, default=10.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--mu1", type=float, default=0.0)
    p.add_argument("--mu2", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--suffix", default="", help="appended to run tag, e.g. v2 -> runs/<tag>_v2")
    a = p.parse_args()

    cfg = ExperimentConfig.from_args(a)
    tag = cfg.tag + (f"_{a.suffix}" if a.suffix else "")
    run = f"runs/{tag}"; os.makedirs(run, exist_ok=True)
    sys.stdout = Tee(f"{run}/log.txt")
    device = a.device if torch.cuda.is_available() and a.device == "cuda" else "cpu"
    print(f"[train] tag={cfg.tag} device={device}")

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg.to_json(f"{run}/config.json")

    # ── data ──
    gen_kwargs = dict(n_samples=a.n_samples, resolution=cfg.data.resolution,
                      n_sensors=cfg.data.n_sensors_branch,
                      n_eval=cfg.data.n_eval, seed=a.seed)
    if cfg.data.chaotic:
        gen_kwargs["n_skip"] = a.n_skip     # only KS/L96 accept n_skip
    out = generate_dataset(a.pde, **gen_kwargs)
    if len(out) == 4:
        u, y, s, groups = out
    else:
        (u, y, s), groups = out, None
    train_loader, val_loader = create_dataloaders(
        u, y, s, batch_size=a.batch_size, train_ratio=cfg.data.train_ratio,
        seed=a.seed, batch_mode=True, groups=groups)

    # ── model ──
    model = build_model(cfg).to(device)
    npar = model.count_parameters()
    print(f"[train] params: {npar['total']:,} "
          f"(branch {npar['branch']:,} / trunk {npar['trunk']:,} / "
          f"embed {npar['embedding']:,})")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr,
                           weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    ext_sched = dict(cfg.model.grid_extension_schedule)  # {epoch: newgrid}

    best, best_ep, since = np.inf, -1, 0
    with open(f"{run}/metrics.csv", "w", newline="") as fcsv:
        w = csv.writer(fcsv); w.writerow(["epoch", "train_rl2", "val_rl2", "grid"])
        t0 = time.time()
        for ep in range(a.epochs):
            # grid extension (KAN only), at scheduled epochs
            if a.trunk == "kan" and ep in ext_sched:
                model.trunk_net.extend_grid(ext_sched[ep])
                opt = torch.optim.Adam(model.parameters(), lr=a.lr)  # reset moments

            model.train(); run_loss, n = 0.0, 0
            for u_b, y_b, s_b in train_loader:
                u_b, y_b, s_b = u_b.to(device), y_b.to(device), s_b.to(device)
                yy = y_b[0] if y_b.dim() == 3 else y_b
                pred = model(u_b, yy)
                loss = relative_l2(pred, s_b)
                if a.trunk == "kan" and (a.mu1 > 0 or a.mu2 > 0):
                    loss = loss + model.trunk_net.sparsification_loss(a.mu1, a.mu2)
                opt.zero_grad(); loss.backward(); opt.step()
                run_loss += loss.item() * u_b.shape[0]; n += u_b.shape[0]
            sched.step()

            tr = run_loss / n
            val = evaluate_loss(model, val_loader, device)
            gsize = model.trunk_net.current_grid_size if a.trunk == "kan" else 0
            w.writerow([ep, f"{tr:.6f}", f"{val:.6f}", gsize]); fcsv.flush()

            mark = ""
            if val < best:
                best, best_ep, since = val, ep, 0
                torch.save(model.state_dict(), f"{run}/best.pt")
                # record the grid size AT THE MOMENT OF SAVING so evaluate can
                # rebuild the matching architecture (grid extension may not
                # have fired yet, or a pre-extension checkpoint may be best)
                _gs = model.trunk_net.current_grid_size if a.trunk == "kan" else 0
                with open(f"{run}/best_grid.txt", "w") as _gf:
                    _gf.write(str(_gs))
                mark = "  <- saved"
            else:
                since += 1
            if ep % 10 == 0 or mark:
                print(f"[train] ep {ep:4d}  train {tr:.5f}  val {val:.5f}  "
                      f"grid={gsize}{mark}")
            if since >= cfg.train.patience:
                print(f"[train] early stop at {ep} (no val improvement "
                      f"in {cfg.train.patience})"); break

    print(f"[train] best val {best:.5f} @ epoch {best_ep}; "
          f"wall {time.time()-t0:.0f}s; -> {run}/best.pt")


if __name__ == "__main__":
    main()
