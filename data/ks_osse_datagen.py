"""Kuramoto–Sivashinsky (KS) dataset generator for OSSE / DA studies.

This implementation uses a periodic finite-difference RHS with an explicit RK4
integrator (based on your provided solver). Because KS is stiff (4th derivative),
the timestep dt must be kept reasonably small.

Generates train/val/test trajectory splits and saves them as a single .npz file.

Output arrays are shaped (S, T, N) where:
  S = number of trajectories in the split
  T = number of saved timesteps during the *evaluation* window (spin-up excluded)
  N = number of spatial grid points

Example:
  python ks_osse_datagen.py \
    --out ks_N128_L50_v0.1667_T2000_traj140.npz \
    --N 128 --L 50 --v 0.1666667 --dt 0.01 --T 2000 --spinup 1000 \
    --n_train 100 --n_val 20 --n_test 20 --seed 0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# =============================================================================
# 1) Core dynamics (periodic finite differences)
# =============================================================================
def ks_rhs(u: np.ndarray, v: float = 1.0 / 6.0, L: float = 50.0) -> np.ndarray:
    """Periodic KS RHS using finite differences and np.roll.

    Equation form (one common convention):
      u_t = - u u_x - u_xx - v u_xxxx
    where the combination (-u_xx - v u_xxxx) yields growth at small k and damping
    at large k.
    """
    n = u.shape[0]
    dx = L / n

    u_p1, u_m1 = np.roll(u, -1), np.roll(u, 1)
    u_p2, u_m2 = np.roll(u, -2), np.roll(u, 2)

    # -u*u_x = -(1/2) (u^2)_x
    nonlin = -(u_p1 ** 2 - u_m1 ** 2) / (4.0 * dx)
    # -u_xx
    diff = -(u_p1 - 2.0 * u + u_m1) / (dx ** 2)
    # -v u_xxxx
    h_diff = -v * (u_p2 - 4.0 * u_p1 + 6.0 * u - 4.0 * u_m1 + u_m2) / (dx ** 4)

    return nonlin + diff + h_diff


def rk4_step(u: np.ndarray, dt: float, v: float, L: float) -> np.ndarray:
    k1 = ks_rhs(u, v, L)
    k2 = ks_rhs(u + 0.5 * dt * k1, v, L)
    k3 = ks_rhs(u + 0.5 * dt * k2, v, L)
    k4 = ks_rhs(u + dt * k3, v, L)
    return u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate_ks(u0: np.ndarray, *, dt: float, v: float, L: float, steps: int) -> np.ndarray:
    """Integrate KS for `steps` steps (returns steps+1 states)."""
    u = np.asarray(u0, dtype=np.float64)
    out = np.empty((steps + 1, u.size), dtype=np.float64)
    out[0] = u
    for k in range(steps):
        u = rk4_step(u, dt, v, L)
        out[k + 1] = u
    return out


@dataclass
class KSConfig:
    N: int = 128
    L: float = 50.0
    v: float = 1.0 / 6.0
    dt: float = 0.01
    T: int = 2000              # number of saved timesteps (spin-up excluded)
    spinup: int = 1000
    sigma_ic: float = 0.01
    mean_ic: float = 0.1
    dtype: str = "float32"
    seed: int = 0
    n_train: int = 100
    n_val: int = 20
    n_test: int = 20


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def sample_initial_condition(cfg: KSConfig, rng: np.random.Generator) -> np.ndarray:
    """Cold-start IC; spin-up moves it onto the attractor."""
    u0 = cfg.mean_ic * np.ones(cfg.N, dtype=np.float64)
    u0 = u0 + cfg.sigma_ic * rng.standard_normal(cfg.N)
    return u0


def generate_split(cfg: KSConfig, S: int, seed: int) -> np.ndarray:
    """Generate S trajectories of shape (S, T, N)."""
    rng = _rng(seed)
    data = np.empty((S, cfg.T, cfg.N), dtype=np.float64)

    for s in range(S):
        u0 = sample_initial_condition(cfg, rng)
        u_spin = integrate_ks(u0, dt=cfg.dt, v=cfg.v, L=cfg.L, steps=cfg.spinup)
        u_start = u_spin[-1]
        # Evaluation window: save exactly T points (including the initial state)
        traj = integrate_ks(u_start, dt=cfg.dt, v=cfg.v, L=cfg.L, steps=cfg.T - 1)
        data[s] = traj

    if cfg.dtype == "float32":
        data = data.astype(np.float32)
    return data


def generate_dataset(cfg: KSConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = generate_split(cfg, cfg.n_train, seed=cfg.seed + 0)
    val = generate_split(cfg, cfg.n_val, seed=cfg.seed + 10_000)
    test = generate_split(cfg, cfg.n_test, seed=cfg.seed + 20_000)
    return train, val, test


def save_npz(out_path: str, cfg: KSConfig, train: np.ndarray, val: np.ndarray, test: np.ndarray) -> None:
    meta = dict(
        system="ks",
        N=int(cfg.N),
        L=float(cfg.L),
        v=float(cfg.v),
        dt=float(cfg.dt),
        T=int(cfg.T),
        spinup=int(cfg.spinup),
        mean_ic=float(cfg.mean_ic),
        sigma_ic=float(cfg.sigma_ic),
        seed=int(cfg.seed),
        dtype=str(cfg.dtype),
    )
    np.savez_compressed(out_path, train=train, val=val, test=test, **meta)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate KS trajectories (S,T,N) and save to .npz")
    p.add_argument("--out", type=str, required=True, help="Output .npz path")
    p.add_argument("--N", type=int, default=128)
    p.add_argument("--L", type=float, default=50.0)
    p.add_argument("--v", type=float, default=1.0 / 6.0)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--T", type=int, default=2000, help="Number of saved timesteps (spin-up excluded)")
    p.add_argument("--spinup", type=int, default=1000, help="Spin-up steps")
    p.add_argument("--mean_ic", type=float, default=0.1)
    p.add_argument("--sigma_ic", type=float, default=0.01)
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_train", type=int, default=100)
    p.add_argument("--n_val", type=int, default=20)
    p.add_argument("--n_test", type=int, default=20)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = KSConfig(
        N=args.N,
        L=args.L,
        v=args.v,
        dt=args.dt,
        T=args.T,
        spinup=args.spinup,
        mean_ic=args.mean_ic,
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
