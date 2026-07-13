"""
Kolmogorov-Arnold Network (KAN) — UNIFIED canonical implementation. [PATCHED]

This single module replaces kan.py / kan_v2.py / kan_gridext.py, which had
drifted apart (only this one is imported by models/deeponet.py). It keeps
the best of each:

  * input CLAMP to the spline grid range in every layer (from old kan.py) —
    without it, deep-layer activations drift off-grid and the spline path
    silently outputs zero there. Clamp is to range_max - eps so the last
    basis function is active exactly at the boundary (old code had a dead
    point at x == range_max because the order-0 basis uses x < grid[1:]).
  * GRID EXTENSION with a VECTORIZED least-squares projection (from
    kan_v2/gridext, minus the 16k-iteration Python loop).
  * SPARSIFICATION (L1 + entropy) regularizers.
  * OPTIONAL LayerNorm (default OFF). LayerNorm is not part of the KAN
    paper, changes the function class, and — decisive for interpretability
    claims — makes the extracted splines no longer equal the layer's actual
    function. Turn it on only as an ablation, and do not extract splines
    from normalized layers as if they were the mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple

_EPS = 1e-6


class BSplineBasis(nn.Module):
    """B-spline basis functions via Cox-de Boor recursion."""

    def __init__(self, grid_size: int = 5, spline_order: int = 3,
                 grid_range: Tuple[float, float] = (-1.0, 1.0)):
        super().__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = grid_range
        self.n_basis = grid_size + spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.linspace(grid_range[0] - spline_order * h,
                              grid_range[1] + spline_order * h,
                              grid_size + 2 * spline_order + 1)
        self.register_buffer("grid", grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        grid = self.grid
        bases = ((x >= grid[:-1]) & (x < grid[1:])).float()
        for k in range(1, self.spline_order + 1):
            left = (x - grid[:-(k + 1)]) / (grid[k:-1] - grid[:-(k + 1)] + 1e-8) \
                * bases[..., :-1]
            right = (grid[k + 1:] - x) / (grid[k + 1:] - grid[1:-k] + 1e-8) \
                * bases[..., 1:]
            bases = left + right
        return bases


class KANLayer(nn.Module):
    """out_j = sum_i phi_{i,j}(x_i), phi learnable B-splines, plus an
    optional SiLU-linear residual path (efficient-kan style)."""

    def __init__(self, in_features: int, out_features: int,
                 grid_size: int = 5, spline_order: int = 3,
                 grid_range: Tuple[float, float] = (-1.0, 1.0),
                 residual_weight: float = 1.0,
                 use_layernorm: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = grid_range

        self.basis = BSplineBasis(grid_size, spline_order, grid_range)
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features, self.basis.n_basis) * 0.1)

        self.residual_weight = residual_weight
        self.linear = nn.Linear(in_features, out_features) if residual_weight > 0 else None
        self.norm = nn.LayerNorm(out_features) if use_layernorm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # clamp to [lo, hi - eps]: keeps deep-layer activations on-grid AND
        # avoids the dead basis point exactly at the right boundary
        x_c = x.clamp(self.grid_range[0], self.grid_range[1] - _EPS)
        basis_vals = self.basis(x_c)                       # (B, in, n_basis)
        out = torch.einsum("bin,oin->bo", basis_vals, self.spline_weight)
        if self.linear is not None:
            out = out + self.residual_weight * self.linear(F.silu(x))
        if self.norm is not None:
            out = self.norm(out)
        return out

    # ── grid extension (paper Eq. 2.16), vectorized ──
    @torch.no_grad()
    def extend_grid(self, new_grid_size: int, n_sample: int = 1000):
        device = self.spline_weight.device
        x_s = torch.linspace(self.grid_range[0], self.grid_range[1] - _EPS,
                             n_sample, device=device)
        old_vals = torch.einsum("oin,sn->ois", self.spline_weight,
                                self.basis(x_s))            # (out, in, S)
        new_basis = BSplineBasis(new_grid_size, self.spline_order,
                                 self.grid_range).to(device)
        B = new_basis(x_s)                                  # (S, n_new)
        # solve (B^T B + reg) C = B^T y for ALL (out,in) pairs at once
        BtB = B.T @ B + 1e-6 * torch.eye(B.shape[1], device=device)
        Bty = torch.einsum("sn,ois->oin", B, old_vals)      # (out, in, n_new)
        # torch.linalg.solve broadcasting: reshape rhs to (n_new, out*in)
        o, i, nb = Bty.shape
        C = torch.linalg.solve(BtB, Bty.reshape(o * i, nb).T)  # (n_new, o*i)
        self.spline_weight = nn.Parameter(
            C.T.reshape(o, i, nb).contiguous())
        self.basis = new_basis
        self.grid_size = new_grid_size

    # ── sparsification (paper Eqs. 2.17-2.19) ──
    def l1_norm(self) -> torch.Tensor:
        return self.spline_weight.abs().mean()

    def entropy(self) -> torch.Tensor:
        edge = self.spline_weight.abs().mean(dim=-1)
        p = edge / (edge.sum() + 1e-8)
        return -(p * (p + 1e-8).log()).sum()

    # ── interpretability ──
    def get_spline_functions(self, n_points: int = 200):
        device = self.spline_weight.device
        g = self.basis.grid
        x_eval = torch.linspace(g[0].item(), g[-1].item() - _EPS,
                                n_points, device=device)
        vals = torch.einsum("oin,pn->oip", self.spline_weight,
                            self.basis(x_eval))
        return x_eval.cpu().numpy(), vals.detach().cpu().numpy()


class KANNetwork(nn.Module):
    """Multi-layer KAN. use_layernorm defaults OFF (see module docstring)."""

    def __init__(self, layer_dims: List[int], grid_size: int = 5,
                 spline_order: int = 3,
                 grid_range: Tuple[float, float] = (-1.0, 1.0),
                 residual_weight: float = 1.0,
                 use_layernorm: bool = False):
        super().__init__()
        self.layer_dims = layer_dims
        self.layers = nn.ModuleList([
            KANLayer(layer_dims[i], layer_dims[i + 1], grid_size,
                     spline_order, grid_range, residual_weight, use_layernorm)
            for i in range(len(layer_dims) - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    @torch.no_grad()
    def extend_grid(self, new_grid_size: int, n_sample: int = 1000):
        for layer in self.layers:
            layer.extend_grid(new_grid_size, n_sample)
        print(f"    Grid extended to G={new_grid_size} "
              f"(n_basis={self.layers[0].basis.n_basis})")

    def sparsification_loss(self, mu1: float = 1.0, mu2: float = 1.0):
        total = torch.zeros((), device=next(self.parameters()).device)
        for layer in self.layers:
            total = total + mu1 * layer.l1_norm() + mu2 * layer.entropy()
        return total

    def get_all_splines(self, n_points: int = 200):
        out = []
        for i, layer in enumerate(self.layers):
            x_eval, vals = layer.get_spline_functions(n_points)
            out.append({"layer": i, "x_eval": x_eval, "spline_vals": vals,
                        "in_features": layer.in_features,
                        "out_features": layer.out_features,
                        "grid_size": layer.grid_size})
        return out

    @property
    def current_grid_size(self) -> int:
        return self.layers[0].grid_size


# Back-compat aliases so `from models.kan_v2 import KANNetwork` style code
# can be redirected here with a one-line shim if needed.
KANNetworkExt = KANNetwork
KANLayerExt = KANLayer
