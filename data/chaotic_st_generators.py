"""
Chaotic spatiotemporal generators (KS, L96) for IC -> trajectory learning,
on a SHORT time horizon so the full field u(x,t) stays learnable.

Why short horizon: chaotic systems diverge exponentially, so over long T the
full-field target becomes effectively unlearnable (the same wall that makes
autoregressive rollout fail). Restricting T to a fraction of a Lyapunov time
keeps the trajectory in the predictable window, where IC -> field is a
well-posed operator and the FEDONet-style figure is honest AND good-looking.

Horizons (from Lyapunov-time analysis):
    KS  (L=22): T=8,   ~0.35 Lyapunov times
    L96 (F=8):  T=0.5, ~0.83 Lyapunov times

Self-contained solvers (full trajectories), independent of the one-step
OSSE scripts. Returns (u_branch, y_trunk, s_target, meta) exactly like the
Burgers ST generator, so train_st.py and make_fedonet_figure.py work unchanged.
"""

import numpy as np
from scipy.fft import fft, ifft, fftfreq
from scipy.integrate import solve_ivp


# ─────────────────────────── KS ────────────────────────────────────────

def _ks_trajectory(u0, L, T, n_t, N):
    """Kuramoto-Sivashinsky u_t = -u u_x - u_xx - u_xxxx on [0,L] periodic,
    via ETDRK4 (Kassam-Trefethen) — the standard fast, stable KS integrator.
    RK45 is far too slow here because the u_xxxx term makes the system stiff.
    Returns field (N, n_t) sampled at n_t evenly spaced snapshots."""
    k = fftfreq(N, d=L / N) * 2 * np.pi
    Lop = k**2 - k**4                          # linear operator in Fourier space
    h = 0.05                                    # ETDRK4 timestep (stable for KS)
    nsteps = max(1, int(np.ceil(T / h)))
    h = T / nsteps
    E = np.exp(h * Lop); E2 = np.exp(h * Lop / 2)
    # complex contour integral for ETDRK4 coefficients
    M = 16
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = h * Lop[:, None] + r[None, :]
    Q  = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
    f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=1))
    f3 = h * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))
    g = -0.5j * k                               # nonlinear -(1/2)(u^2)_x in hat space

    v = fft(u0)
    save_idx = np.linspace(0, nsteps, n_t).round().astype(int)
    field = np.zeros((N, n_t)); saved = 0
    snaps = {int(s): j for j, s in enumerate(save_idx)}
    if 0 in snaps:
        field[:, snaps[0]] = np.real(ifft(v))
    for n in range(1, nsteps + 1):
        Nv = g * fft(np.real(ifft(v))**2)
        a = E2 * v + Q * Nv
        Na = g * fft(np.real(ifft(a))**2)
        b = E2 * v + Q * Na
        Nb = g * fft(np.real(ifft(b))**2)
        c = E2 * a + Q * (2 * Nb - Nv)
        Nc = g * fft(np.real(ifft(c))**2)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        if n in snaps:
            field[:, snaps[n]] = np.real(ifft(v))
    if not np.all(np.isfinite(field)):
        raise RuntimeError("KS ETDRK4 diverged")
    return field


def _ks_ic(N, L, rng):
    """Smooth random KS initial condition: sum of low Fourier modes."""
    x = np.linspace(0, L, N, endpoint=False)
    u = np.zeros(N)
    for m in range(1, 6):
        a = rng.standard_normal(); b = rng.standard_normal()
        u += (a * np.cos(2*np.pi*m*x/L) + b * np.sin(2*np.pi*m*x/L)) / m
    return u


def generate_ks_st(n_samples, n_x=64, n_t=60, n_sensors=64,
                   L=22.0, T=8.0, seed=42, res_solve=128, spinup_T=20.0):
    """KS IC -> short-horizon u(x,t) field."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, L, n_x, endpoint=False)
    t = np.linspace(0, T, n_t)
    sensor_idx = np.linspace(0, res_solve - 1, n_sensors, dtype=int)
    xidx = np.linspace(0, res_solve - 1, n_x, dtype=int)

    XX, TT = np.meshgrid(x, t, indexing="ij")
    y_trunk = np.stack([XX.ravel(), TT.ravel()], axis=-1).astype(np.float32)

    u_branch = np.zeros((n_samples, n_sensors), dtype=np.float32)
    s_target = np.zeros((n_samples, n_x * n_t), dtype=np.float32)
    n_fail = 0
    for i in range(n_samples):
        # spin onto the attractor, then take that as the IC
        u0 = _ks_ic(res_solve, L, rng)
        try:
            spun = _ks_trajectory(u0, L, spinup_T, 2, res_solve)[:, -1]
            field_full = _ks_trajectory(spun, L, T, n_t, res_solve)
        except RuntimeError:
            n_fail += 1; continue
        u_branch[i] = spun[sensor_idx]
        s_target[i] = field_full[xidx, :].ravel()
        if (i + 1) % 25 == 0:
            print(f"  ks-st: {i+1}/{n_samples}")
    if n_fail:
        raise RuntimeError(f"KS: {n_fail}/{n_samples} solves failed")
    meta = dict(n_x=n_x, n_t=n_t, L=L, T=T, x=x, t=t)
    return u_branch, y_trunk, s_target, meta


# ─────────────────────────── L96 ───────────────────────────────────────

def _l96_rhs(t, u, F):
    return (np.roll(u, -1) - np.roll(u, 2)) * np.roll(u, 1) - u + F


def _l96_trajectory(u0, F, T, n_t):
    """Lorenz-96 du_i/dt = (u_{i+1}-u_{i-2}) u_{i-1} - u_i + F.
    Returns field (N, n_t) with N = len(u0) treated as the 'spatial' ring."""
    t_eval = np.linspace(0, T, n_t)
    sol = solve_ivp(_l96_rhs, [0, T], u0, args=(F,), method="RK45",
                    t_eval=t_eval, rtol=1e-7, atol=1e-9)
    if not sol.success or sol.y.shape[1] != n_t:
        raise RuntimeError("L96 trajectory solve failed")
    return sol.y                       # (N, n_t)


def generate_l96_st(n_samples, n_x=40, n_t=50, n_sensors=40,
                    F=8.0, T=0.5, seed=42, spinup_T=5.0):
    """L96 IC -> short-horizon field. The 40 ring variables are the 'x' axis,
    normalized to [0, L=1) for the trunk; time is the short horizon T."""
    rng = np.random.default_rng(seed)
    N = n_x                                       # L96 state dimension
    x = np.linspace(0, 1, N, endpoint=False)      # ring index as [0,1)
    t = np.linspace(0, T, n_t)
    sensor_idx = np.linspace(0, N - 1, n_sensors, dtype=int)

    XX, TT = np.meshgrid(x, t, indexing="ij")
    y_trunk = np.stack([XX.ravel(), TT.ravel()], axis=-1).astype(np.float32)

    u_branch = np.zeros((n_samples, n_sensors), dtype=np.float32)
    s_target = np.zeros((n_samples, N * n_t), dtype=np.float32)
    n_fail = 0
    for i in range(n_samples):
        u0 = F + 0.5 * rng.standard_normal(N)     # near the F fixed point + noise
        try:
            spun = _l96_trajectory(u0, F, spinup_T, 2)[:, -1]   # onto attractor
            field = _l96_trajectory(spun, F, T, n_t)           # (N, n_t)
        except RuntimeError:
            n_fail += 1; continue
        u_branch[i] = spun[sensor_idx]
        s_target[i] = field.ravel()
        if (i + 1) % 25 == 0:
            print(f"  l96-st: {i+1}/{n_samples}")
    if n_fail:
        raise RuntimeError(f"L96: {n_fail}/{n_samples} solves failed")
    meta = dict(n_x=N, n_t=n_t, L=1.0, T=T, x=x, t=t)
    return u_branch, y_trunk, s_target, meta


GENERATORS = {"ks": generate_ks_st, "l96": generate_l96_st}


def generate_dataset(pde, **kw):
    if pde not in GENERATORS:
        raise ValueError(f"unknown chaotic-st pde {pde}; have {list(GENERATORS)}")
    return GENERATORS[pde](**kw)
