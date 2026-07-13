"""
figures_spacetime.py — Space-time evaluation figures for chaotic operators.

The one-step test error on KS/L96 with small n_skip is nearly meaningless
(the map is close to identity); the discriminative evaluation is the
AUTOREGRESSIVE ROLLOUT. This module provides:

  rollout(model, u0, n_steps, y_trunk)      autoregressive prediction (T, N)
  fig_spacetime(truth, pred, ...)           3-panel truth / prediction / error
                                            space-time contour (the classic
                                            KS figure in the literature)
  fig_rollout_error(truth, preds, dt, ...)  error growth curves + valid
                                            prediction time (VPT)
  fig_energy_spectrum(truth, preds, ...)    time-averaged spatial spectrum —
                                            the spectral-bias evidence plot

Usage sketch:
    traj = _generate_ks_trajectories(1, N=128, T=600, seed=999)[0]  # (T, N)
    pred = rollout(model, traj[0], n_steps=len(traj)-1, y_trunk=y, n_skip=1)
    fig_spacetime(traj, pred, dt=0.01, L=50.0, name="ks_kan")
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.labelsize": 12,
    "axes.titlesize": 12, "legend.fontsize": 9, "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig, name):
    os.makedirs("figs", exist_ok=True)
    fig.savefig(f"figs/{name}.pdf")
    fig.savefig(f"figs/{name}.png")
    print(f"[fig] wrote figs/{name}.pdf/.png")
    plt.close(fig)


# ── autoregressive rollout ──────────────────────────────────────────────

@torch.no_grad()
def rollout(model, u0: np.ndarray, n_steps: int, y_trunk: np.ndarray,
            device: str = "cpu") -> np.ndarray:
    """Feed the model its own output: u_{k+1} = G(u_k).
    u0: (N,) initial state at sensor locations (n_sensors == n_eval assumed,
    which is the chaotic-generator default). Returns (n_steps+1, N) with
    u0 in row 0. Each rollout step advances n_skip*dt of physical time —
    account for that in the time axis."""
    model.eval()
    y = torch.tensor(y_trunk, dtype=torch.float32, device=device)
    u = torch.tensor(u0[None, :], dtype=torch.float32, device=device)
    states = [u0.astype(np.float32)]
    for _ in range(n_steps):
        u = model(u, y)                      # (1, N)
        states.append(u[0].cpu().numpy())
    return np.stack(states)                  # (n_steps+1, N)


# ── space-time contour: truth / prediction / error ──────────────────────

def fig_spacetime(truth: np.ndarray, pred: np.ndarray, dt: float,
                  L: float, name: str, n_skip: int = 1,
                  cmap: str = "RdBu_r", model_label: str = "prediction"):
    """truth, pred: (T, N) space-time fields on the same time grid.
    The canonical operator-learning figure: three vertically stacked
    contour panels sharing the color scale, plus a diverging error panel."""
    T, N = truth.shape
    t = np.arange(T) * dt * n_skip
    x = np.linspace(0, L, N, endpoint=False)
    vmax = np.percentile(np.abs(truth), 99)
    err = pred - truth
    emax = np.percentile(np.abs(err), 99) + 1e-12

    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True)
    im0 = axs[0].pcolormesh(t, x, truth.T, cmap=cmap, vmin=-vmax, vmax=vmax,
                            shading="auto")
    axs[0].set_title("truth"); axs[0].set_ylabel("$x$")
    im1 = axs[1].pcolormesh(t, x, pred.T, cmap=cmap, vmin=-vmax, vmax=vmax,
                            shading="auto")
    axs[1].set_title(model_label); axs[1].set_ylabel("$x$")
    im2 = axs[2].pcolormesh(t, x, err.T, cmap="PiYG", vmin=-emax, vmax=emax,
                            shading="auto")
    axs[2].set_title("error (prediction $-$ truth)")
    axs[2].set_ylabel("$x$"); axs[2].set_xlabel("$t$")
    fig.colorbar(im0, ax=axs[:2], fraction=0.03, pad=0.02, label="$u$")
    fig.colorbar(im2, ax=axs[2], fraction=0.03, pad=0.02, label="error")
    _save(fig, f"spacetime_{name}")


# ── rollout error growth + valid prediction time ────────────────────────

def valid_prediction_time(truth: np.ndarray, pred: np.ndarray, dt: float,
                          n_skip: int = 1, threshold: float = 0.5) -> float:
    """First time the normalized error e(t) = ||pred-truth|| / ||truth||_rms
    exceeds `threshold`. Report in the same units as dt (multiply by the
    Lyapunov time yourself if you want Lyapunov units)."""
    rms = np.sqrt(np.mean(truth ** 2))
    e = np.sqrt(np.mean((pred - truth) ** 2, axis=1)) / (rms + 1e-12)
    over = np.nonzero(e > threshold)[0]
    return (over[0] if len(over) else len(e)) * dt * n_skip


def fig_rollout_error(truth: np.ndarray, preds: dict, dt: float,
                      name: str, n_skip: int = 1, threshold: float = 0.5):
    """preds: {label: (T, N) rollout}. Plots normalized error vs time with
    the VPT of each model marked."""
    rms = np.sqrt(np.mean(truth ** 2))
    t = np.arange(truth.shape[0]) * dt * n_skip
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for label, p in preds.items():
        e = np.sqrt(np.mean((p - truth) ** 2, axis=1)) / (rms + 1e-12)
        line, = ax.semilogy(t, e, label=label, lw=1.6)
        vpt = valid_prediction_time(truth, p, dt, n_skip, threshold)
        ax.axvline(vpt, color=line.get_color(), ls=":", lw=1)
    ax.axhline(threshold, color="k", ls="--", lw=0.8,
               label=f"VPT threshold ({threshold})")
    ax.set_xlabel("$t$"); ax.set_ylabel("normalized rollout error")
    ax.legend(frameon=False)
    _save(fig, f"rollout_error_{name}")


# ── energy spectrum: the spectral-bias evidence plot ────────────────────

def fig_energy_spectrum(truth: np.ndarray, preds: dict, L: float, name: str,
                        t_slice: slice = slice(None)):
    """Time-averaged spatial energy spectrum E(k) of truth vs each rollout.
    A model with spectral bias underpredicts high-k energy — this plot IS
    the evidence for/against the 'KAN mitigates spectral bias' claim."""
    def spectrum(field):
        u_hat = np.fft.rfft(field[t_slice], axis=1)
        return np.mean(np.abs(u_hat) ** 2, axis=0)

    N = truth.shape[1]
    k = np.fft.rfftfreq(N, d=L / N) * 2 * np.pi
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.loglog(k[1:], spectrum(truth)[1:], "k", lw=2.2, label="truth")
    for label, p in preds.items():
        ax.loglog(k[1:], spectrum(p)[1:], lw=1.5, label=label)
    ax.set_xlabel("wavenumber $k$"); ax.set_ylabel("$E(k)$ (time-averaged)")
    ax.legend(frameon=False)
    _save(fig, f"spectrum_{name}")


# ── one-step reconstruction (sanity, per test sample) ───────────────────

def fig_onestep(u_in: np.ndarray, target: np.ndarray, pred: np.ndarray,
                L: float, name: str):
    """Input state, true next state, predicted next state — one panel."""
    N = len(u_in)
    x = np.linspace(0, L, N, endpoint=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot(x, u_in, color="#888888", lw=1.2, label="$u(t)$ (input)")
    ax.plot(x, target, "k", lw=1.8, label="$u(t+\\Delta)$ (truth)")
    ax.plot(x, pred, "#d94801", lw=1.6, ls="--", label="prediction")
    ax.set_xlabel("$x$"); ax.set_ylabel("$u$")
    ax.legend(frameon=False, ncol=3)
    _save(fig, f"onestep_{name}")
