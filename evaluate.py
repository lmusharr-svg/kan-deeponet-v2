"""
evaluate.py — score a trained run and (for chaotic PDEs) produce rollout
metrics + figures. Reads runs/<tag>/{config.json,best.pt}; writes
runs/<tag>/eval.json and figs/*_<tag>.*.

  python evaluate.py --tag ks_kan_none_s0
  python evaluate.py --tag ks_kan_none_s0 --rollout_steps 400

Separated from train.py so checkpoints can be re-scored without retraining.
"""

import argparse, json, os
import numpy as np
import torch

from configs.config import ExperimentConfig, DataConfig, ModelConfig, \
    SpectralConfig, TrainConfig
from data.PDE_generators import generate_dataset
from data.dataset import create_dataloaders
from models.deeponet import build_model
import figures_spacetime as FS


def _cfg_from_json(d) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(**d["data"]), model=ModelConfig(**d["model"]),
        spectral=SpectralConfig(**d["spectral"]), train=TrainConfig(**d["train"]))


def relative_l2_np(pred, target, eps=1e-8):
    return np.mean(np.linalg.norm(pred - target, axis=-1)
                   / (np.linalg.norm(target, axis=-1) + eps))


def load_model(tag, device):
    run = f"runs/{tag}"
    cfg = _cfg_from_json(json.load(open(f"{run}/config.json")))
    model = build_model(cfg).to(device)
    # The best checkpoint may have been saved at ANY grid size (grid extension
    # fires at scheduled epochs, but the best-val epoch can precede them). We
    # recorded the exact grid size at save time in best_grid.txt — replay to
    # THAT size so shapes match. (Falls back to schedule max for old runs.)
    ckpt = torch.load(f"{run}/best.pt", map_location=device)
    if cfg.model.trunk_type == "kan":
        gpath = f"{run}/best_grid.txt"
        if os.path.exists(gpath):
            # new runs: exact grid size was recorded at save time
            g = int(open(gpath).read().strip())
            if g > cfg.model.kan_grid_size:
                model.trunk_net.extend_grid(g)
            model.load_state_dict(ckpt)
        else:
            # OLD runs (no sidecar): the best checkpoint could be at the
            # initial grid OR any scheduled size. Try each candidate until
            # the state_dict loads without a shape mismatch.
            candidates = [cfg.model.kan_grid_size] + \
                sorted(g for _, g in cfg.model.grid_extension_schedule)
            loaded = False
            for g in candidates:
                try:
                    m = build_model(cfg).to(device)
                    if g > cfg.model.kan_grid_size:
                        m.trunk_net.extend_grid(g)
                    m.load_state_dict(ckpt)
                    model = m; loaded = True
                    print(f"[eval] reloaded at grid={g}")
                    break
                except RuntimeError:
                    continue
            if not loaded:
                raise RuntimeError(f"could not match checkpoint grid for {tag}")
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model, cfg


def onestep_test_error(model, cfg, device):
    """Relative-L2 on a held-out split regenerated with the run's seed."""
    gen_kwargs = dict(n_samples=cfg.data.n_samples,
                      resolution=cfg.data.resolution,
                      n_sensors=cfg.data.n_sensors_branch,
                      n_eval=cfg.data.n_eval, seed=cfg.train.seed)
    if cfg.data.chaotic:
        gen_kwargs["n_skip"] = cfg.data.n_skip
    out = generate_dataset(cfg.data.pde_type, **gen_kwargs)
    if len(out) == 4:
        u, y, s, groups = out
    else:
        (u, y, s), groups = out, None
    _, val_loader = create_dataloaders(
        u, y, s, batch_size=64, train_ratio=cfg.data.train_ratio,
        seed=cfg.train.seed, batch_mode=True, groups=groups)
    preds, tgts = [], []
    with torch.no_grad():
        for ub, yb, sb in val_loader:
            ub, yb = ub.to(device), yb.to(device)
            yy = yb[0] if yb.dim() == 3 else yb
            preds.append(model(ub, yy).cpu().numpy()); tgts.append(sb.numpy())
    return relative_l2_np(np.concatenate(preds), np.concatenate(tgts))


def chaotic_rollout_eval(model, cfg, device, rollout_steps, name):
    """Generate ONE long held-out trajectory, roll the model out on it, and
    emit space-time, rollout-error, and spectrum figures. Returns metrics."""
    from data.chaotic_generators import (_generate_ks_trajectories,
                                          _generate_l96_trajectories)
    gen = _generate_ks_trajectories if cfg.data.pde_type == "ks" \
        else _generate_l96_trajectories
    # a seed disjoint from training data
    traj = gen(1, N=cfg.data.resolution, T=rollout_steps + 2,
               seed=987654)[0].astype(np.float32)          # (T, N)
    N = cfg.data.resolution
    L = 50.0 if cfg.data.pde_type == "ks" else float(N)
    y_trunk = np.linspace(0, 2*np.pi, N, endpoint=False)[:, None].astype(np.float32)

    truth = traj[:rollout_steps + 1]
    pred = FS.rollout(model, truth[0], n_steps=rollout_steps,
                      y_trunk=y_trunk, device=device)
    dt = 0.01
    vpt = FS.valid_prediction_time(truth, pred, dt, n_skip=cfg.data.n_skip)

    FS.fig_spacetime(truth, pred, dt=dt, L=L, name=name,
                     n_skip=cfg.data.n_skip, model_label=f"{cfg.model.trunk_type} trunk")
    FS.fig_rollout_error(truth, {cfg.model.trunk_type: pred}, dt=dt,
                         name=name, n_skip=cfg.data.n_skip)
    FS.fig_energy_spectrum(truth, {cfg.model.trunk_type: pred}, L=L, name=name)
    return {"valid_prediction_time": float(vpt),
            "rollout_steps": int(rollout_steps)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--rollout_steps", type=int, default=400)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    device = a.device if torch.cuda.is_available() and a.device == "cuda" else "cpu"

    model, cfg = load_model(a.tag, device)
    metrics = {"tag": a.tag,
               "onestep_rel_l2": float(onestep_test_error(model, cfg, device))}
    print(f"[eval] {a.tag}  one-step rel-L2 = {metrics['onestep_rel_l2']:.4f}")

    if cfg.data.chaotic:
        metrics.update(chaotic_rollout_eval(model, cfg, device,
                                            a.rollout_steps, a.tag))
        print(f"[eval] {a.tag}  VPT = {metrics['valid_prediction_time']:.3f} "
              f"(time units)")

    json.dump(metrics, open(f"runs/{a.tag}/eval.json", "w"), indent=2)
    print(f"[eval] wrote runs/{a.tag}/eval.json")


if __name__ == "__main__":
    main()
