"""
Spatiotemporal PDE generators for IC -> trajectory operator learning.

Unlike one-step operator learning (u(t) -> u(t+dt)), here the operator maps an
INITIAL CONDITION to the FULL spatio-temporal solution field:

    G : u(x, 0)  ->  u(x, t)   for all (x, t) in [0,L] x [0,T]

DeepONet format for this:
    branch input : u(x_i, 0)          the IC at n_sensors spatial points
    trunk input  : (x, t)             a query point in space-time  (2D trunk)
    target       : u(x, t)            the solution there

Each PDE returns:
    u_branch : (N, n_sensors)           ICs
    y_trunk  : (n_x * n_t, 2)           all (x,t) query points, flattened
    s_target : (N, n_x * n_t)           full fields, flattened to match y_trunk
    meta     : dict with n_x, n_t, L, T, x grid, t grid  (for reshaping/plots)

The field reshapes to (n_x, n_t) as s_target[i].reshape(n_x, n_t) -> u(x,t).
This is exactly the array the FEDONet-style space-time figure plots.
"""

import numpy as np
from scipy import linalg
from scipy.integrate import solve_ivp
from scipy.fft import fft, ifft, fftfreq


class GaussianRandomField:
    """1D periodic GRF for smooth initial conditions. Produces O(1)-amplitude
    fields with a few dominant low modes (so viscous Burgers develops real
    shocks). Built by summing a handful of Fourier modes with random phase and
    power-law-decaying amplitude — simple, controllable, and O(1) by design."""
    def __init__(self, N, n_modes=6, decay=1.0, amp=1.0, seed=None):
        self.N = N
        self.n_modes = n_modes
        self.decay = decay
        self.amp = amp
        self.rng = np.random.default_rng(seed)

    def sample(self, n):
        x = np.linspace(0, 1, self.N, endpoint=False)
        out = np.zeros((n, self.N))
        for i in range(n):
            f = np.zeros(self.N)
            for m in range(1, self.n_modes + 1):
                a = self.rng.standard_normal() / m**self.decay
                b = self.rng.standard_normal() / m**self.decay
                f += a * np.sin(2 * np.pi * m * x) + b * np.cos(2 * np.pi * m * x)
            out[i] = self.amp * f
        return out


def _burgers_trajectory(u0, nu, L, T, n_t, n_x_full):
    """Solve viscous Burgers pseudo-spectrally; return u(x,t) at n_t snapshots."""
    N = n_x_full
    dx = L / N
    k = fftfreq(N, d=dx) * 2 * np.pi
    mask = (np.abs(k) < N / 3.0).astype(float)         # 2/3 dealias
    t_eval = np.linspace(0, T, n_t)

    def rhs(t, y_ri):
        uh = y_ri[:N] + 1j * y_ri[N:]
        u = np.real(ifft(uh))
        ux = np.real(ifft(1j * k * uh))
        duh = fft(-u * ux) * mask - nu * k**2 * uh
        return np.concatenate([duh.real, duh.imag])

    u0h = fft(u0)
    y0 = np.concatenate([u0h.real, u0h.imag])
    sol = solve_ivp(rhs, [0, T], y0, method="RK45", t_eval=t_eval,
                    rtol=1e-6, atol=1e-8)
    if not sol.success or sol.y.shape[1] != n_t:
        raise RuntimeError("burgers trajectory solve failed")
    field = np.zeros((N, n_t))
    for j in range(n_t):
        uh = sol.y[:N, j] + 1j * sol.y[N:, j]
        field[:, j] = np.real(ifft(uh))
    return field   # (n_x_full, n_t)


def generate_burgers_st(n_samples, n_x=64, n_t=50, n_sensors=64,
                        nu=0.01, L=1.0, T=1.0, seed=42, res_solve=128):
    """Parametric Burgers: IC -> u(x,t) field. Returns (u_branch, y_trunk,
    s_target, meta)."""
    rng_seed = seed
    grf = GaussianRandomField(res_solve, n_modes=6, decay=1.0, amp=1.0, seed=seed)
    u0_full = grf.sample(n_samples)                    # (N, res_solve)

    x_full = np.linspace(0, L, res_solve, endpoint=False)
    x = np.linspace(0, L, n_x, endpoint=False)
    t = np.linspace(0, T, n_t)
    sensor_idx = np.linspace(0, res_solve - 1, n_sensors, dtype=int)
    xidx = np.linspace(0, res_solve - 1, n_x, dtype=int)

    # trunk: all (x,t) pairs, normalized domains handled in the model
    XX, TT = np.meshgrid(x, t, indexing="ij")          # (n_x, n_t)
    y_trunk = np.stack([XX.ravel(), TT.ravel()], axis=-1).astype(np.float32)

    u_branch = u0_full[:, sensor_idx].astype(np.float32)
    s_target = np.zeros((n_samples, n_x * n_t), dtype=np.float32)
    n_fail = 0
    for i in range(n_samples):
        try:
            field_full = _burgers_trajectory(u0_full[i], nu, L, T, n_t, res_solve)
        except RuntimeError:
            n_fail += 1
            continue
        field = field_full[xidx, :]                    # (n_x, n_t)
        s_target[i] = field.ravel()
        if (i + 1) % 25 == 0:
            print(f"  burgers-st: {i+1}/{n_samples}")
    if n_fail:
        raise RuntimeError(f"{n_fail}/{n_samples} trajectory solves failed")

    meta = dict(n_x=n_x, n_t=n_t, L=L, T=T, x=x, t=t)
    return u_branch, y_trunk, s_target, meta


GENERATORS = {"burgers": generate_burgers_st}


def generate_dataset(pde, **kw):
    if pde not in GENERATORS:
        raise ValueError(f"unknown pde {pde}; have {list(GENERATORS)}")
    return GENERATORS[pde](**kw)
