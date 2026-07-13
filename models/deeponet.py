"""
DeepONet: Deep Operator Network.  [PATCHED]

Changes vs previous version (all surgical, architecture unchanged):
  1. CHEBYSHEV FIX: the CoordinateNormalizer maps trunk coords to [-1, 1]
     BEFORE the embedding, but build_embedding was constructed with its
     default domain (0, 2*pi) — so ChebyshevEmbedding re-normalized
     already-normalized inputs into ~[-1.32, -0.68] and clamped, seeing only
     a sliver of its domain. Now, whenever a normalizer is present, the
     embedding is built with domain_min=-1, domain_max=1. Every prior
     Chebyshev/SEDONet comparison run through the old path must be rerun.
  2. The Fourier embedding is seeded (reproducible across runs/processes).
  3. KAN trunk gets a use_layernorm passthrough (default False; LayerNorm
     is off by default in the unified models/kan.py — see its docstring).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from models.kan import KANNetwork
from models.spectral_embeddings import build_embedding


class CoordinateNormalizer(nn.Module):
    """Normalizes trunk input coordinates to [-1, 1]."""

    def __init__(self, input_dim: int, domain_ranges: List[Tuple[float, float]]):
        super().__init__()
        assert len(domain_ranges) == input_dim
        mins = torch.tensor([r[0] for r in domain_ranges], dtype=torch.float32)
        maxs = torch.tensor([r[1] for r in domain_ranges], dtype=torch.float32)
        self.register_buffer("mins", mins)
        self.register_buffer("ranges", maxs - mins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * (x - self.mins) / (self.ranges + 1e-8) - 1.0


class MLP(nn.Module):
    ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh,
                   "silu": nn.SiLU, "elu": nn.ELU}

    def __init__(self, input_dim, hidden_dims, output_dim, activation="gelu",
                 dropout=0.0, final_activation=False):
        super().__init__()
        act = self.ACTIVATIONS.get(activation, nn.GELU)
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), act()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        if final_activation:
            layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    """Branch-trunk operator network: G(u)(y) ~= sum_k b_k(u) t_k(y)."""

    def __init__(
        self, n_sensors, trunk_input_dim=1, latent_dim=128,
        branch_hidden=[256, 256, 256], trunk_hidden=[128, 128, 128],
        trunk_type="kan", activation="gelu", dropout=0.0,
        embedding_type="fourier", n_frequencies=64, sigma=10.0,
        learnable_embedding=False, concatenate_input=True,
        kan_grid_size=5, kan_spline_order=3,
        kan_grid_range=(-1.0, 1.0), kan_use_layernorm=False,
        domain_ranges=None, embedding_seed=0,
    ):
        super().__init__()
        self.trunk_type = trunk_type
        self.latent_dim = latent_dim

        self.coord_normalizer = (CoordinateNormalizer(trunk_input_dim,
                                                      domain_ranges)
                                 if domain_ranges is not None else None)

        self.branch_net = MLP(n_sensors, branch_hidden, latent_dim,
                              activation, dropout)

        # --- THE FIX: embedding sees post-normalizer coordinates in [-1,1] ---
        if self.coord_normalizer is not None:
            emb_min, emb_max = -1.0, 1.0
        else:
            emb_min, emb_max = 0.0, 6.2832
        self.embedding = build_embedding(
            embedding_type=embedding_type, input_dim=trunk_input_dim,
            n_frequencies=n_frequencies, sigma=sigma,
            learnable=learnable_embedding, concatenate_input=concatenate_input,
            domain_min=emb_min, domain_max=emb_max, seed=embedding_seed)

        trunk_in = self.embedding.output_dim if self.embedding is not None \
            else trunk_input_dim

        if trunk_type == "mlp":
            self.trunk_net = MLP(trunk_in, trunk_hidden, latent_dim,
                                 activation, dropout)
        elif trunk_type == "kan":
            self.trunk_net = KANNetwork(
                [trunk_in] + trunk_hidden + [latent_dim],
                grid_size=kan_grid_size, spline_order=kan_spline_order,
                grid_range=kan_grid_range, use_layernorm=kan_use_layernorm)
        else:
            raise ValueError(f"Unknown trunk_type: {trunk_type}")

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        branch_out = self.branch_net(u)                       # (B, p)
        if self.coord_normalizer is not None:
            y = self.coord_normalizer(y)

        if y.dim() == 2 and y.shape[0] != u.shape[0]:
            ye = self.embedding(y) if self.embedding is not None else y
            trunk_out = self.trunk_net(ye)                    # (P, p)
            return torch.matmul(branch_out, trunk_out.T) + self.bias

        if y.dim() == 3:
            B, P, d = y.shape
            ye = self.embedding(y) if self.embedding is not None else y
            trunk = self.trunk_net(ye.reshape(B * P, -1)).reshape(B, P, -1)
            return torch.sum(branch_out.unsqueeze(1) * trunk, dim=-1) + self.bias

        if y.dim() == 2 and y.shape[0] == u.shape[0]:
            ye = self.embedding(y) if self.embedding is not None else y
            trunk_out = self.trunk_net(ye)
            return torch.sum(branch_out * trunk_out, dim=-1,
                             keepdim=True) + self.bias

        raise ValueError(f"Unexpected y shape: {y.shape}")

    def count_parameters(self) -> dict:
        b = sum(p.numel() for p in self.branch_net.parameters())
        t = sum(p.numel() for p in self.trunk_net.parameters())
        e = (sum(p.numel() for p in self.embedding.parameters())
             if self.embedding is not None else 0)
        return {"branch": b, "trunk": t, "embedding": e, "bias": 1,
                "total": b + t + e + 1}


def build_model(config) -> DeepONet:
    """Build DeepONet from experiment config."""
    import math

    DOMAIN_RANGES = {
        "burgers":             [(0.0, 2 * math.pi)],
        "advection_diffusion": [(0.0, 2 * math.pi)],
        "reaction_diffusion":  [(0.0, 2 * math.pi)],
        "helmholtz":           [(0.0, 1.0)],
        "ks":                  [(0.0, 2 * math.pi)],
        "l96":                 [(0.0, 2 * math.pi)],
        "darcy":               [(0.0, 1.0), (0.0, 1.0)],
    }
    pde = config.data.pde_type
    domain_ranges = DOMAIN_RANGES.get(pde, [(0.0, 1.0)])

    return DeepONet(
        n_sensors=config.data.n_sensors_branch,
        trunk_input_dim=len(domain_ranges),
        latent_dim=config.model.latent_dim,
        branch_hidden=config.model.branch_hidden,
        trunk_hidden=config.model.trunk_hidden,
        trunk_type=config.model.trunk_type,
        activation=config.model.activation,
        dropout=config.model.dropout,
        embedding_type=config.spectral.embedding_type,
        n_frequencies=config.spectral.n_frequencies,
        sigma=config.spectral.sigma,
        learnable_embedding=config.spectral.learnable,
        concatenate_input=config.spectral.concatenate_input,
        kan_grid_size=config.model.kan_grid_size,
        kan_spline_order=config.model.kan_spline_order,
        kan_grid_range=tuple(config.model.kan_grid_range),
        kan_use_layernorm=getattr(config.model, "kan_use_layernorm", False),
        domain_ranges=domain_ranges,
        embedding_seed=getattr(config.spectral, "seed", 0),
    )
