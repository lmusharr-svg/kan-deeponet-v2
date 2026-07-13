"""
Spectral Embedding Layers for DeepONet trunk networks.  [PATCHED]

Changes: FourierEmbedding takes an explicit seed (previously every process
got a different random B unless the global torch seed happened to be set —
fatal for an embedding-comparison study). ChebyshevEmbedding unchanged, but
NOTE: when a CoordinateNormalizer maps inputs to [-1,1] upstream, construct
Chebyshev with domain_min=-1, domain_max=1 (deeponet.build now does this) —
the old default (0, 2*pi) re-normalized already-normalized inputs into
[-1.32, -0.68] and clamped, so Chebyshev saw a sliver of its domain.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class FourierEmbedding(nn.Module):
    def __init__(self, input_dim=1, n_frequencies=64, sigma=10.0,
                 learnable=False, concatenate_input=True, seed=0):
        super().__init__()
        self.input_dim = input_dim
        self.n_frequencies = n_frequencies
        self.concatenate_input = concatenate_input
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(n_frequencies, input_dim, generator=g) * sigma
        if learnable:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)

    @property
    def output_dim(self):
        return 2 * self.n_frequencies + (self.input_dim if self.concatenate_input else 0)

    def forward(self, x):
        proj = 2.0 * np.pi * torch.matmul(x, self.B.T)
        feats = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        if self.concatenate_input:
            feats = torch.cat([x, feats], dim=-1)
        return feats


class ChebyshevEmbedding(nn.Module):
    def __init__(self, input_dim=1, n_polynomials=64, domain_min=0.0,
                 domain_max=1.0, concatenate_input=True):
        super().__init__()
        self.input_dim = input_dim
        self.n_polynomials = n_polynomials
        self.concatenate_input = concatenate_input
        self.register_buffer("domain_min", torch.tensor(float(domain_min)))
        self.register_buffer("domain_max", torch.tensor(float(domain_max)))

    @property
    def output_dim(self):
        return self.n_polynomials * self.input_dim + \
            (self.input_dim if self.concatenate_input else 0)

    def forward(self, x):
        x_norm = 2.0 * (x - self.domain_min) / (self.domain_max - self.domain_min) - 1.0
        x_norm = torch.clamp(x_norm, -1.0, 1.0)
        all_cheb = []
        for dim in range(self.input_dim):
            xi = x_norm[..., dim]
            vals = [torch.ones_like(xi), xi]
            for _ in range(2, self.n_polynomials):
                vals.append(2.0 * xi * vals[-1] - vals[-2])
            all_cheb.append(torch.stack(vals[: self.n_polynomials], dim=-1))
        feats = torch.cat(all_cheb, dim=-1)
        if self.concatenate_input:
            feats = torch.cat([x, feats], dim=-1)
        return feats


class HybridEmbedding(nn.Module):
    def __init__(self, input_dim=1, n_fourier=32, n_chebyshev=32, sigma=10.0,
                 learnable_fourier=False, domain_min=0.0, domain_max=1.0, seed=0):
        super().__init__()
        self.fourier = FourierEmbedding(input_dim, n_fourier, sigma,
                                        learnable_fourier, False, seed=seed)
        self.chebyshev = ChebyshevEmbedding(input_dim, n_chebyshev,
                                            domain_min, domain_max, False)
        self.input_dim = input_dim

    @property
    def output_dim(self):
        return self.fourier.output_dim + self.chebyshev.output_dim + self.input_dim

    def forward(self, x):
        return torch.cat([x, self.fourier(x), self.chebyshev(x)], dim=-1)


def build_embedding(embedding_type, input_dim=1, n_frequencies=64, sigma=10.0,
                    learnable=False, concatenate_input=True,
                    domain_min=0.0, domain_max=6.2832, seed=0):
    if embedding_type == "fourier":
        return FourierEmbedding(input_dim, n_frequencies, sigma, learnable,
                                concatenate_input, seed=seed)
    if embedding_type == "chebyshev":
        return ChebyshevEmbedding(input_dim, n_frequencies, domain_min,
                                  domain_max, concatenate_input)
    if embedding_type == "hybrid":
        nf = n_frequencies // 2
        return HybridEmbedding(input_dim, nf, n_frequencies - nf, sigma,
                               learnable, domain_min, domain_max, seed=seed)
    if embedding_type == "none":
        return None
    raise ValueError(f"Unknown embedding type: {embedding_type}")
