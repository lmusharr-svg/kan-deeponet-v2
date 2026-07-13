"""
PDE benchmark data generators for DeepONet training.  [PATCHED]

Fixes vs previous version:
  1. Burgers / reaction-diffusion: 2/3-rule DEALIASING of the nonlinear term
     (pseudo-spectral products alias otherwise), and NO silent physics
     substitution — solver failures are counted and RAISED, not replaced by
     the heat-equation solution.
  2. Darcy: genuine 2D Gaussian random field (spectral sampling with a
     Matern-like power spectrum) instead of the separable rank-1
     a=exp(gx+gy); sparse 5-point assembly + spsolve (orders of magnitude
     faster than dense).
  3. Registry is actually lazy: stores callables, resolves at dispatch.
  4. Chaotic generators return (u, y, s, groups); PDE generators return
     (u, y, s). generate_dataset passes through whatever the generator
     returns — unpack accordingly (see data/dataset.py: groups kwarg).
"""

import numpy as np
from scipy import linalg
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.integrate import solve_ivp
from scipy.fft import fft, ifft, fftfreq, fft2, ifft2
from typing import Tuple, Optional


# ── Random fields ─────────────────────────────────────────────────────

class GaussianRandomField:
    """1D GRF via KL expansion of a squared-exponential kernel."""

    def __init__(self, resolution, length_scale=0.1, sigma=1.0, seed=None):
        self.resolution = resolution
        self.rng = np.random.default_rng(seed)
        x = np.linspace(0, 1, resolution)
        C = sigma**2 * np.exp(-0.5 * (x[:, None] - x[None, :])**2 / length_scale**2)
        eigvals, eigvecs = linalg.eigh(C)
        keep = eigvals > 1e-10
        self.eigvals, self.eigvecs = eigvals[keep], eigvecs[:, keep]

    def sample(self, n_samples):
        z = self.rng.standard_normal((n_samples, len(self.eigvals)))
        return z @ np.diag(np.sqrt(self.eigvals)) @ self.eigvecs.T


class GaussianRandomField2D:
    """True 2D GRF sampled spectrally with power spectrum
        S(k) ~ (|k|^2 + tau^2)^(-alpha)
    (the standard construction used for Darcy benchmarks, cf. FNO datasets).
    Periodic sample on an N x N grid; use as log-permeability."""

    def __init__(self, N, alpha=2.0, tau=3.0, sigma=1.0, seed=None):
        self.N = N
        self.rng = np.random.default_rng(seed)
        k = np.fft.fftfreq(N, d=1.0 / N)   # integer wavenumbers
        kx, ky = np.meshgrid(k, k)
        spec = (kx**2 + ky**2 + tau**2) ** (-alpha / 2.0)
        spec[0, 0] = 0.0                    # zero-mean field
        self.sqrt_spec = sigma * spec

    def sample(self, n_samples):
        out = np.zeros((n_samples, self.N, self.N))
        for i in range(n_samples):
            noise = self.rng.standard_normal((self.N, self.N))
            f_hat = fft2(noise) * self.sqrt_spec
            f = np.real(ifft2(f_hat))
            f = f / (f.std() + 1e-12)       # unit variance
            out[i] = f
        return out


def _dealias_mask(N):
    """2/3-rule mask over fftfreq-ordered wavenumbers."""
    k = fftfreq(N, d=1.0 / N)
    return (np.abs(k) < N / 3.0).astype(float)


# ── Burgers ───────────────────────────────────────────────────────────

def generate_burgers(n_samples, resolution=128, n_sensors=128, n_eval=128,
                     viscosity=0.01, T=1.0, length_scale=0.2, seed=42):
    """1D viscous Burgers, pseudo-spectral with 2/3 dealiasing.
    Raises on solver failure — never substitutes different physics."""
    N = resolution
    L = 2 * np.pi
    dx = L / N
    x = np.linspace(0, L, N, endpoint=False)
    k = fftfreq(N, d=dx) * 2 * np.pi
    mask = _dealias_mask(N)

    grf = GaussianRandomField(N, length_scale=length_scale, sigma=1.0, seed=seed)
    u0_all = grf.sample(n_samples)

    sensor_idx = np.linspace(0, N - 1, n_sensors, dtype=int)
    eval_idx = np.linspace(0, N - 1, n_eval, dtype=int)
    u_branch = u0_all[:, sensor_idx]
    y_trunk = x[eval_idx, None]
    s_target = np.zeros((n_samples, n_eval))

    n_failed = 0
    for i in range(n_samples):
        u0_hat = fft(u0_all[i])
        y0 = np.concatenate([u0_hat.real, u0_hat.imag])

        def rhs(t, y_ri, _N=N, _k=k, _nu=viscosity, _m=mask):
            u_hat = y_ri[:_N] + 1j * y_ri[_N:]
            u = np.real(ifft(u_hat))
            u_x = np.real(ifft(1j * _k * u_hat))
            nl_hat = fft(-u * u_x) * _m          # dealiased nonlinear term
            duhat = nl_hat - _nu * _k**2 * u_hat
            return np.concatenate([duhat.real, duhat.imag])

        sol = solve_ivp(rhs, [0, T], y0, method="RK45",
                        rtol=1e-6, atol=1e-8, t_eval=[T])
        if not (sol.success and sol.y.shape[1] > 0):
            n_failed += 1
            continue
        uhat_T = sol.y[:N, -1] + 1j * sol.y[N:, -1]
        s_target[i] = np.real(ifft(uhat_T))[eval_idx]

    if n_failed:
        raise RuntimeError(
            f"generate_burgers: {n_failed}/{n_samples} solves FAILED. "
            "Refusing to return contaminated data (the old code silently "
            "substituted heat-equation solutions here). Reduce T, increase "
            "viscosity, or tighten tolerances.")

    return (u_branch.astype(np.float32), y_trunk.astype(np.float32),
            s_target.astype(np.float32))


# ── Darcy ─────────────────────────────────────────────────────────────

def _assemble_darcy_sparse(a_field, h):
    """Sparse 5-point assembly of -div(a grad u) = 1, zero Dirichlet BCs."""
    n = a_field.shape[0]
    nn = n * n
    main = np.zeros(nn)
    east = np.zeros(nn - 1)
    west = np.zeros(nn - 1)
    north = np.zeros(nn - n)
    south = np.zeros(nn - n)

    def hm(a, b):        # face coefficient (harmonic would also be fine)
        return 0.5 * (a + b)

    for j in range(n):
        for i in range(n):
            idx = j * n + i
            a_c = a_field[j, i]
            c = 0.0
            if i < n - 1:
                ae = hm(a_c, a_field[j, i + 1]); east[idx] = -ae / h**2; c += ae / h**2
            else:
                c += a_c / h**2
            if i > 0:
                aw = hm(a_c, a_field[j, i - 1]); west[idx - 1] = -aw / h**2; c += aw / h**2
            else:
                c += a_c / h**2
            if j < n - 1:
                an = hm(a_c, a_field[j + 1, i]); north[idx] = -an / h**2; c += an / h**2
            else:
                c += a_c / h**2
            if j > 0:
                a_s = hm(a_c, a_field[j - 1, i]); south[idx - n] = -a_s / h**2; c += a_s / h**2
            else:
                c += a_c / h**2
            main[idx] = c

    # zero the wrap-around east/west couplings at row boundaries
    for j in range(1, n):
        east[j * n - 1] = 0.0
        west[j * n - 1] = 0.0

    A = sparse.diags([main, east, west, north, south],
                     [0, 1, -1, n, -n], format="csr")
    return A


def generate_darcy(n_samples, resolution=64, n_sensors=64, n_eval=64,
                   alpha=2.0, tau=3.0, log_sigma=1.0, seed=42, **kwargs):
    """2D steady Darcy: -div(a grad u) = 1, a = exp(2D GRF).
    Sparse solve; genuine 2D random permeability."""
    N = resolution
    h = 1.0 / (N + 1)
    x1d = np.linspace(h, 1 - h, N)

    grf2d = GaussianRandomField2D(N, alpha=alpha, tau=tau, sigma=log_sigma, seed=seed)
    log_a_all = grf2d.sample(n_samples)

    s_idx = np.linspace(0, N - 1, min(n_sensors, N), dtype=int)
    e_idx = np.linspace(0, N - 1, min(n_eval, N), dtype=int)
    exx, eyy = np.meshgrid(x1d[e_idx], x1d[e_idx])
    y_trunk = np.stack([exx.ravel(), eyy.ravel()], -1).astype(np.float32)

    u_branch = np.zeros((n_samples, len(s_idx) ** 2), dtype=np.float32)
    s_target = np.zeros((n_samples, len(e_idx) ** 2), dtype=np.float32)
    sxx, syy = np.meshgrid(s_idx, s_idx)
    exi, eyi = np.meshgrid(e_idx, e_idx)

    for i in range(n_samples):
        a_field = np.exp(log_a_all[i])
        u_branch[i] = a_field[syy.ravel(), sxx.ravel()]
        A = _assemble_darcy_sparse(a_field, h)
        u = spsolve(A, np.ones(N * N)).reshape(N, N)
        s_target[i] = u[eyi.ravel(), exi.ravel()]
        if (i + 1) % 50 == 0:
            print(f"  Darcy: solved {i + 1}/{n_samples}")

    return u_branch, y_trunk, s_target


# ── Advection-diffusion (exact in Fourier space) ──────────────────────

def generate_advection_diffusion(n_samples, resolution=128, n_sensors=128,
                                 n_eval=128, velocity=1.0, diffusivity=0.01,
                                 T=0.5, length_scale=0.2, seed=42):
    N = resolution
    L = 2 * np.pi
    dx = L / N
    x = np.linspace(0, L, N, endpoint=False)
    k = fftfreq(N, d=dx) * 2 * np.pi

    grf = GaussianRandomField(N, length_scale=length_scale, sigma=1.0, seed=seed)
    u0_all = grf.sample(n_samples)

    sensor_idx = np.linspace(0, N - 1, n_sensors, dtype=int)
    eval_idx = np.linspace(0, N - 1, n_eval, dtype=int)
    u_branch = u0_all[:, sensor_idx]
    y_trunk = x[eval_idx, None]

    growth = np.exp((-1j * velocity * k - diffusivity * k**2) * T)
    s_target = np.real(ifft(fft(u0_all, axis=1) * growth[None, :], axis=1))[:, eval_idx]

    return (u_branch.astype(np.float32), y_trunk.astype(np.float32),
            s_target.astype(np.float32))


# ── Reaction-diffusion ────────────────────────────────────────────────

def generate_reaction_diffusion(n_samples, resolution=128, n_sensors=128,
                                n_eval=128, diffusivity=0.01, reaction_rate=1.0,
                                T=0.5, length_scale=0.2, seed=42):
    """Fisher-KPP, pseudo-spectral with dealiased reaction term.
    Raises on solver failure (no silent substitution)."""
    N = resolution
    L = 2 * np.pi
    dx = L / N
    x = np.linspace(0, L, N, endpoint=False)
    k = fftfreq(N, d=dx) * 2 * np.pi
    mask = _dealias_mask(N)

    grf = GaussianRandomField(N, length_scale=length_scale, sigma=0.5, seed=seed)
    u0_all = 1.0 / (1.0 + np.exp(-grf.sample(n_samples)))

    sensor_idx = np.linspace(0, N - 1, n_sensors, dtype=int)
    eval_idx = np.linspace(0, N - 1, n_eval, dtype=int)
    u_branch = u0_all[:, sensor_idx]
    y_trunk = x[eval_idx, None]
    s_target = np.zeros((n_samples, n_eval))

    n_failed = 0
    for i in range(n_samples):
        u0_hat = fft(u0_all[i])
        y0 = np.concatenate([u0_hat.real, u0_hat.imag])

        def rhs(t, y_ri, _N=N, _k=k, _D=diffusivity, _r=reaction_rate, _m=mask):
            u_hat = y_ri[:_N] + 1j * y_ri[_N:]
            u = np.real(ifft(u_hat))
            duhat = -_D * _k**2 * u_hat + fft(_r * u * (1 - u)) * _m
            return np.concatenate([duhat.real, duhat.imag])

        sol = solve_ivp(rhs, [0, T], y0, method="RK45",
                        rtol=1e-6, atol=1e-8, t_eval=[T])
        if not (sol.success and sol.y.shape[1] > 0):
            n_failed += 1
            continue
        uhat_T = sol.y[:N, -1] + 1j * sol.y[N:, -1]
        s_target[i] = np.real(ifft(uhat_T))[eval_idx]

    if n_failed:
        raise RuntimeError(
            f"generate_reaction_diffusion: {n_failed}/{n_samples} solves "
            "FAILED — refusing to return contaminated data.")

    return (u_branch.astype(np.float32), y_trunk.astype(np.float32),
            s_target.astype(np.float32))


# ── Helmholtz ─────────────────────────────────────────────────────────

def generate_helmholtz(n_samples, resolution=128, n_sensors=128, n_eval=128,
                       wavenumber=4.0, length_scale=0.2, seed=42):
    N = resolution
    h = 1.0 / (N + 1)
    x = np.linspace(h, 1 - h, N)

    diag_main = (-2.0 / h**2 + wavenumber**2) * np.ones(N)
    diag_off = (1.0 / h**2) * np.ones(N - 1)
    A = np.diag(diag_main) + np.diag(diag_off, 1) + np.diag(diag_off, -1)

    grf = GaussianRandomField(N, length_scale=length_scale, sigma=1.0, seed=seed)
    f_all = grf.sample(n_samples)

    sensor_idx = np.linspace(0, N - 1, n_sensors, dtype=int)
    eval_idx = np.linspace(0, N - 1, n_eval, dtype=int)
    u_branch = f_all[:, sensor_idx]
    y_trunk = x[eval_idx, None]

    # one LU factorization, all right-hand sides at once
    lu, piv = linalg.lu_factor(A)
    u_all = linalg.lu_solve((lu, piv), f_all.T).T
    s_target = u_all[:, eval_idx]

    return (u_branch.astype(np.float32), y_trunk.astype(np.float32),
            s_target.astype(np.float32))


# ── Registry (genuinely lazy) ─────────────────────────────────────────

def _ks(**kw):
    from data.chaotic_generators import generate_ks_deeponet
    return generate_ks_deeponet(**kw)


def _l96(**kw):
    from data.chaotic_generators import generate_l96_deeponet
    return generate_l96_deeponet(**kw)


GENERATORS = {
    "burgers": generate_burgers,
    "darcy": generate_darcy,
    "advection_diffusion": generate_advection_diffusion,
    "reaction_diffusion": generate_reaction_diffusion,
    "helmholtz": generate_helmholtz,
    "ks": _ks,          # returns 4-tuple (u, y, s, groups)
    "l96": _l96,        # returns 4-tuple (u, y, s, groups)
}


def generate_dataset(pde_type: str, **kwargs):
    """Dispatch. NOTE: 'ks' and 'l96' return (u, y, s, groups); pass the
    groups into create_dataloaders(groups=...) for a leak-free split."""
    if pde_type not in GENERATORS:
        raise ValueError(f"Unknown PDE type: {pde_type}. "
                         f"Choose from {list(GENERATORS.keys())}")
    return GENERATORS[pde_type](**kwargs)
