"""Lorenz-96 dataset generator for OSSE / DA studies.

Generates train/val/test trajectory splits and saves them as a single .npz file.

Output arrays are shaped (S, T, N) where:
  S = number of trajectories in the split
  T = number of saved timesteps during the *evaluation* window (spin-up excluded)
  N = state dimension

Example:
  python l96_osse_datagen.py \
    --out l96_N40_F8_T1000_traj140.npz \
    --N 40 --F 8 --dt 0.01 --T 1000 --spinup 500 \
    --n_train 100 --n_val 20 --n_test 20 --seed 0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# =============================================================================
# 1) Core dynamics
# =============================================================================
def lorenz96_rhs(u: np.ndarray, F: float = 8.0) -> np.ndarray:
    """Lorenz-96 RHS with cyclic indexing."""
    return (np.roll(u, -1) - np.roll(u, 2)) * np.roll(u, 1) - u + F


def rk4_step(u: np.ndarray, dt: float, F: float) -> np.ndarray:
    """Classic RK4 time step."""
    k1 = lorenz96_rhs(u, F)
    k2 = lorenz96_rhs(u + 0.5 * dt * k1, F)
    k3 = lorenz96_rhs(u + 0.5 * dt * k2, F)
    k4 = lorenz96_rhs(u + dt * k3, F)
    return u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate_l96(u0: np.ndarray, *, dt: float, F: float, steps: int) -> np.ndarray:
    """Integrate Lorenz-96 for `steps` steps (returns steps+1 states)."""
    u = np.asarray(u0, dtype=np.float64)
    out = np.empty((steps + 1, u.size), dtype=np.float64)
    out[0] = u
    for k in range(steps):
        u = rk4_step(u, dt, F)
        out[k + 1] = u
    return out


@dataclass
class L96Config:
    N: int = 40
    F: float = 8.0
    dt: float = 0.01
    T: int = 1000               # number of saved timesteps (spin-up excluded)
    spinup: int = 500           # spin-up steps
    sigma_ic: float = 0.1       # IC noise around the constant-F state
    dtype: str = "float32"
    seed: int = 0
    n_train: int = 100
    n_val: int = 20
    n_test: int = 20


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def sample_initial_condition(cfg: L96Config, rng: np.random.Generator) -> np.ndarray:
    """Sample an initial condition, then rely on spin-up to reach attractor."""
    u0 = cfg.F * np.ones(cfg.N, dtype=np.float64)
    u0 = u0 + cfg.sigma_ic * rng.standard_normal(cfg.N)
    return u0


def generate_split(cfg: L96Config, S: int, seed: int) -> np.ndarray:
    """Generate S trajectories of shape (S, T, N)."""
    rng = _rng(seed)
    data = np.empty((S, cfg.T, cfg.N), dtype=np.float64)

    for s in range(S):
        u0 = sample_initial_condition(cfg, rng)
        # Spin-up
        u_spin = integrate_l96(u0, dt=cfg.dt, F=cfg.F, steps=cfg.spinup)
        u_start = u_spin[-1]
        # Evaluation window: save exactly T points (including the initial state)
        traj = integrate_l96(u_start, dt=cfg.dt, F=cfg.F, steps=cfg.T - 1)
        data[s] = traj

    # Cast for storage
    if cfg.dtype == "float32":
        data = data.astype(np.float32)
    return data


def generate_dataset(cfg: L96Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (train, val, test) splits."""
    # Use deterministic, non-overlapping seeds per split
    train = generate_split(cfg, cfg.n_train, seed=cfg.seed + 0)
    val = generate_split(cfg, cfg.n_val, seed=cfg.seed + 10_000)
    test = generate_split(cfg, cfg.n_test, seed=cfg.seed + 20_000)
    return train, val, test


def save_npz(out_path: str, cfg: L96Config, train: np.ndarray, val: np.ndarray, test: np.ndarray) -> None:
    meta = dict(
        system="lorenz96",
        N=int(cfg.N),
        F=float(cfg.F),
        dt=float(cfg.dt),
        T=int(cfg.T),
        spinup=int(cfg.spinup),
        sigma_ic=float(cfg.sigma_ic),
        seed=int(cfg.seed),
        dtype=str(cfg.dtype),
    )
    np.savez_compressed(out_path, train=train, val=val, test=test, **meta)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Lorenz-96 trajectories (S,T,N) and save to .npz")
    p.add_argument("--out", type=str, required=True, help="Output .npz path")
    p.add_argument("--N", type=int, default=40)
    p.add_argument("--F", type=float, default=8.0)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--T", type=int, default=1000, help="Number of saved timesteps (spin-up excluded)")
    p.add_argument("--spinup", type=int, default=500, help="Spin-up steps")
    p.add_argument("--sigma_ic", type=float, default=0.1)
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_train", type=int, default=100)
    p.add_argument("--n_val", type=int, default=20)
    p.add_argument("--n_test", type=int, default=20)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = L96Config(
        N=args.N,
        F=args.F,
        dt=args.dt,
        T=args.T,
        spinup=args.spinup,
        sigma_ic=args.sigma_ic,
        dtype=args.dtype,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
    )
    train, val, test = generate_dataset(cfg)
    save_npz(args.out, cfg, train, val, test)
    print(f"Saved: {args.out}")
    print(f"train {train.shape}  val {val.shape}  test {test.shape}")


if __name__ == "__main__":
    main()
