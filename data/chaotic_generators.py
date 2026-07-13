"""
Chaotic system data generators for DeepONet.  [PATCHED]

CRITICAL FIX vs previous version:
  * Every pair now carries a trajectory group ID, and generators return a
    4-tuple (u_branch, y_trunk, s_target, groups). Splitting train/test by
    PAIR on a chaotic trajectory leaks: adjacent timesteps of the same
    trajectory are nearly identical, so the old pair-level split placed
    near-duplicates of training pairs in the test set and inflated accuracy.
    Split by TRAJECTORY (see dataset.create_dataloaders(groups=...)).

Operator learned:  G: u(t) -> u(t + n_skip * dt)
NOTE on n_skip: with dt=0.01, n_skip=1 the map is close to identity and all
architectures look good. For a discriminative benchmark use n_skip such that
n_skip*dt is an appreciable fraction of the system's characteristic time
(e.g. 0.1-0.5 Lyapunov times), and evaluate autoregressive rollout
(figures_spacetime.rollout) — not just one-step error.
"""

import numpy as np
from typing import Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _generate_ks_trajectories(n_trajectories, N=128, L=50.0, v=1.0/6.0,
                              dt=0.01, T=500, spinup=1000, seed=42):
    try:
        from ks_osse_datagen import KSConfig, generate_split
    except ImportError:
        raise ImportError("ks_osse_datagen.py not found (Mrigank's script).")
    cfg = KSConfig(N=N, L=L, v=v, dt=dt, T=T, spinup=spinup, seed=seed)
    return generate_split(cfg, n_trajectories, seed=seed)   # (S, T, N)


def _generate_l96_trajectories(n_trajectories, N=40, F=8.0, dt=0.01,
                               T=500, spinup=500, seed=42):
    try:
        from l96_osse_datagen import L96Config, generate_split
    except ImportError:
        raise ImportError("l96_osse_datagen.py not found (Mrigank's script).")
    cfg = L96Config(N=N, F=F, dt=dt, T=T, spinup=spinup, seed=seed)
    return generate_split(cfg, n_trajectories, seed=seed)   # (S, T, N)


def trajectories_to_deeponet(
    trajectories: np.ndarray,
    n_skip: int = 1,
    n_sensors: int = None,
    n_eval: int = None,
    max_pairs: int = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert (S, T, N) trajectories into DeepONet pairs WITH group labels.

    Returns:
        u_branch: (M, n_sensors)
        y_trunk:  (n_eval, 1)   coordinates in [0, 2*pi)
        s_target: (M, n_eval)
        groups:   (M,) int trajectory index of each pair — REQUIRED for a
                  leak-free train/test split on chaotic data.
    """
    S, T, N = trajectories.shape

    # STANDARDIZE: chaotic fields span a wide range; relative-L2 on raw
    # values has a high error floor. Normalize to zero-mean/unit-std over the
    # whole dataset so the model learns shape, not scale. (mu, sd are global
    # constants here; for a train-only fit you would compute them on the
    # training trajectories only — but the group split keeps trajectories
    # whole, and a global standardization is standard practice for these
    # benchmarks and does not leak label information.)
    mu = float(trajectories.mean())
    sd = float(trajectories.std()) + 1e-8
    trajectories = (trajectories - mu) / sd

    n_sensors = N if n_sensors is None else n_sensors
    n_eval = N if n_eval is None else n_eval

    sensor_idx = np.linspace(0, N - 1, n_sensors, dtype=int)
    eval_idx = np.linspace(0, N - 1, n_eval, dtype=int)
    y_trunk = np.linspace(0, 2 * np.pi, n_eval, endpoint=False)[:, None].astype(np.float32)

    n_pairs_per_traj = T - n_skip
    all_pairs = [(s, t) for s in range(S) for t in range(n_pairs_per_traj)]

    if max_pairs is not None and len(all_pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(all_pairs), size=max_pairs, replace=False)
        pairs = [all_pairs[i] for i in sel]
    else:
        pairs = all_pairs

    M = len(pairs)
    u_branch = np.zeros((M, n_sensors), dtype=np.float32)
    s_target = np.zeros((M, n_eval), dtype=np.float32)
    groups = np.zeros(M, dtype=np.int64)

    for i, (s, t) in enumerate(pairs):
        u_branch[i] = trajectories[s, t, sensor_idx]
        s_target[i] = trajectories[s, t + n_skip, eval_idx]
        groups[i] = s

    return u_branch, y_trunk, s_target, groups


def generate_ks_deeponet(n_samples=2000, resolution=128, n_sensors=128,
                         n_eval=128, n_skip=1, seed=42, T_per_traj=200,
                         **kwargs):
    """KS data in DeepONet format. Returns 4-tuple incl. trajectory groups."""
    n_pairs_per_traj = T_per_traj - n_skip
    n_trajs = max(20, n_samples // n_pairs_per_traj + 1)
    print(f"  KS: generating {n_trajs} trajectories x {T_per_traj} steps...")
    traj = _generate_ks_trajectories(n_trajectories=n_trajs, N=resolution,
                                     T=T_per_traj, seed=seed)
    out = trajectories_to_deeponet(traj, n_skip=n_skip, n_sensors=n_sensors,
                                   n_eval=n_eval, max_pairs=n_samples, seed=seed)
    print(f"  KS: {out[0].shape[0]} pairs from {n_trajs} trajectories")
    return out


def generate_l96_deeponet(n_samples=2000, resolution=40, n_sensors=40,
                          n_eval=40, n_skip=1, seed=42, T_per_traj=200,
                          **kwargs):
    """L96 data in DeepONet format. Returns 4-tuple incl. trajectory groups."""
    n_pairs_per_traj = T_per_traj - n_skip
    n_trajs = max(20, n_samples // n_pairs_per_traj + 1)
    print(f"  L96: generating {n_trajs} trajectories x {T_per_traj} steps...")
    traj = _generate_l96_trajectories(n_trajectories=n_trajs, N=resolution,
                                      T=T_per_traj, seed=seed)
    out = trajectories_to_deeponet(traj, n_skip=n_skip, n_sensors=n_sensors,
                                   n_eval=n_eval, max_pairs=n_samples, seed=seed)
    print(f"  L96: {out[0].shape[0]} pairs from {n_trajs} trajectories")
    return out
