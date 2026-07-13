"""
train_st.py — train an IC -> trajectory DeepONet (spatiotemporal).

Operator:  G : u(x,0) -> u(x,t)  over [0,L] x [0,T].
Branch: MLP over the IC at n_sensors points.
Trunk:  KAN or MLP over (x, t) — a 2D space-time coordinate.
One forward pass predicts the ENTIRE field (no rollout).

  python train_st.py --pde burgers --trunk kan --embedding fourier --seed 0

Writes runs_st/<pde>_<trunk>_<emb>_s<seed>/{config.json,best.pt,metrics.csv,
best_grid.txt,meta.npz}. meta.npz holds n_x,n_t,x,t for plotting.
"""
import argparse, os, csv, json, sys
import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "..")   # to reuse models/ from the sibling project if present
from data.st_generators import generate_dataset as _gen_smooth
from data.chaotic_st_generators import generate_dataset as _gen_chaotic
def generate_dataset(pde, **kw):
    if pde in ('ks','l96'):
        kw.pop('nu', None)  # chaotic gens don't take nu
        return _gen_chaotic(pde, **kw)
    return _gen_smooth(pde, **kw)
from models.deeponet import DeepONet


def relative_l2(pred, target, eps=1e-8):
    num = torch.linalg.norm(pred - target, dim=-1)
    den = torch.linalg.norm(target, dim=-1) + eps
    return (num / den).mean()


def build(pde, n_sensors, trunk, emb, latent, branch_h, trunk_h, kan_grid,
          n_freq, sigma):
    # trunk is 2D: (x, t). Domain normalized to [-1,1] in the model via
    # domain_ranges. Burgers: x in [0,L], t in [0,T]; both mapped to [-1,1].
    return DeepONet(
        n_sensors=n_sensors, trunk_input_dim=2, latent_dim=latent,
        branch_hidden=branch_h, trunk_hidden=trunk_h, trunk_type=trunk,
        embedding_type=emb, n_frequencies=n_freq, sigma=sigma,
        kan_grid_size=kan_grid, domain_ranges=[(0.0, 1.0), (0.0, 1.0)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", default="burgers")
    p.add_argument("--trunk", choices=["mlp", "kan"], default="kan")
    p.add_argument("--embedding", choices=["none","fourier","chebyshev"], default="fourier")
    p.add_argument("--n_samples", type=int, default=800)
    p.add_argument("--n_x", type=int, default=64)
    p.add_argument("--n_t", type=int, default=50)
    p.add_argument("--nu", type=float, default=0.008)
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--kan_grid", type=int, default=6)
    p.add_argument("--grid_ext", nargs="*", default=[])
    p.add_argument("--n_freq", type=int, default=32)
    p.add_argument("--sigma", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    device = a.device if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tag = f"{a.pde}_{a.trunk}_{a.embedding}_s{a.seed}"
    run = f"runs_st/{tag}"; os.makedirs(run, exist_ok=True)
    json.dump(vars(a), open(f"{run}/config.json", "w"), indent=2)
    print(f"[st] tag={tag} device={device}")

    # data
    u, y, s, meta = generate_dataset(
        a.pde, n_samples=a.n_samples, n_x=a.n_x, n_t=a.n_t,
        n_sensors=a.n_x, nu=a.nu, seed=a.seed)
    np.savez(f"{run}/meta.npz", **{k: v for k, v in meta.items()
                                   if k in ("n_x","n_t","L","T","x","t")})
    # normalize trunk coords into the model's [0,1] domain_ranges
    y_norm = y.copy()
    y_norm[:, 0] /= meta["L"]; y_norm[:, 1] /= meta["T"]

    # train/test split over SAMPLES (each sample is an independent IC)
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(u)); ntr = int(0.85 * len(u))
    tr, te = idx[:ntr], idx[ntr:]
    ub_tr = torch.tensor(u[tr], device=device)
    ub_te = torch.tensor(u[te], device=device)
    s_tr = torch.tensor(s[tr], device=device)
    s_te = torch.tensor(s[te], device=device)
    yT = torch.tensor(y_norm, device=device)   # (n_x*n_t, 2) shared query grid

    model = build(a.pde, a.n_x, a.trunk, a.embedding, a.latent_dim,
                  [256,256,256], [128,128,128], a.kan_grid, a.n_freq, a.sigma).to(device)
    np_ = model.count_parameters()
    print(f"[st] params total={np_['total']:,} (branch {np_['branch']:,} "
          f"trunk {np_['trunk']:,} embed {np_['embedding']:,})")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    ext = dict(tuple(map(int, e.split(":"))) for e in a.grid_ext) if a.grid_ext else {}

    best = np.inf; since = 0
    with open(f"{run}/metrics.csv", "w", newline="") as fc:
        w = csv.writer(fc); w.writerow(["epoch","train","val","grid"])
        for ep in range(a.epochs):
            if a.trunk == "kan" and ep in ext:
                model.trunk_net.extend_grid(ext[ep])
                opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
            model.train()
            perm = torch.randperm(len(tr), device=device)
            tot = 0.0
            for b in range(0, len(tr), a.batch_size):
                bi = perm[b:b+a.batch_size]
                pred = model(ub_tr[bi], yT)          # (B, n_x*n_t)
                loss = relative_l2(pred, s_tr[bi])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(bi)
            sched.step()
            model.eval()
            with torch.no_grad():
                val = relative_l2(model(ub_te, yT), s_te).item()
            trn = tot / len(tr)
            g = model.trunk_net.current_grid_size if a.trunk == "kan" else 0
            w.writerow([ep, f"{trn:.6f}", f"{val:.6f}", g]); fc.flush()
            mark = ""
            if val < best:
                best = val; since = 0
                torch.save(model.state_dict(), f"{run}/best.pt")
                open(f"{run}/best_grid.txt","w").write(str(g))
                mark = "  <-"
            else:
                since += 1
            if ep % 20 == 0 or mark:
                print(f"[st] ep {ep:4d} train {trn:.4f} val {val:.4f} grid={g}{mark}")
            if since >= a.patience:
                print(f"[st] early stop at ep {ep} (no val gain in {a.patience})"); break
    print(f"[st] best val {best:.4f} -> {run}/best.pt")


if __name__ == "__main__":
    main()
