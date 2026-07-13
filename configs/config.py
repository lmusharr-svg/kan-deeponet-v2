"""
Experiment configuration for kan-deeponet-v2.

A single ExperimentConfig groups four sub-configs (data / model / spectral /
train). from_args() builds one from argparse so train.py stays a thin CLI.
PDE-specific defaults (resolution, grid domain, whether it's chaotic) live in
PDE_DEFAULTS so the CLI only needs the knobs that define an experiment.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Tuple
import json


# per-PDE structural defaults (not swept)
PDE_DEFAULTS = {
    "burgers":             dict(resolution=128, chaotic=False),
    "advection_diffusion": dict(resolution=128, chaotic=False),
    "reaction_diffusion":  dict(resolution=128, chaotic=False),
    "helmholtz":           dict(resolution=128, chaotic=False),
    "darcy":               dict(resolution=64,  chaotic=False),
    "ks":                  dict(resolution=128, chaotic=True),
    "l96":                 dict(resolution=40,  chaotic=True),
}


@dataclass
class DataConfig:
    pde_type: str = "burgers"
    n_samples: int = 2000
    resolution: int = 128
    n_sensors_branch: int = 128
    n_eval: int = 128
    n_skip: int = 10           # for chaotic operators; ignored otherwise
    train_ratio: float = 0.8
    chaotic: bool = False


@dataclass
class ModelConfig:
    trunk_type: str = "kan"            # "kan" | "mlp"
    latent_dim: int = 128
    branch_hidden: List[int] = field(default_factory=lambda: [256, 256, 256])
    trunk_hidden: List[int] = field(default_factory=lambda: [128, 128, 128])
    activation: str = "gelu"
    dropout: float = 0.0
    kan_grid_size: int = 5
    kan_spline_order: int = 3
    kan_grid_range: Tuple[float, float] = (-1.0, 1.0)
    kan_use_layernorm: bool = False
    # grid-extension schedule: list of (epoch, new_grid_size); empty = off
    grid_extension_schedule: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class SpectralConfig:
    embedding_type: str = "none"       # "none"|"fourier"|"chebyshev"|"hybrid"
    n_frequencies: int = 64
    sigma: float = 10.0
    learnable: bool = False
    concatenate_input: bool = True
    seed: int = 0


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    sparsity_mu1: float = 0.0          # KAN L1 (0 = off)
    sparsity_mu2: float = 0.0          # KAN entropy (0 = off)
    patience: int = 30                 # early-stop patience (epochs)
    seed: int = 0
    device: str = "cuda"               # falls back to cpu in train.py


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def tag(self) -> str:
        return (f"{self.data.pde_type}_{self.model.trunk_type}_"
                f"{self.spectral.embedding_type}_s{self.train.seed}")

    def to_json(self, path):
        json.dump(asdict(self), open(path, "w"), indent=2, default=list)

    @staticmethod
    def from_args(a) -> "ExperimentConfig":
        d = PDE_DEFAULTS.get(a.pde, dict(resolution=128, chaotic=False))
        res = a.resolution or d["resolution"]
        # Darcy is 2D: branch reads the permeability field on a res x res grid,
        # flattened -> res**2 sensors. Other PDEs are 1D (res sensors). Getting
        # this wrong gives a branch-net shape mismatch (mat1/mat2 cannot be
        # multiplied) -- the reason Darcy never ran.
        n_branch = res * res if a.pde == "darcy" else res
        cfg = ExperimentConfig(
            data=DataConfig(
                pde_type=a.pde, n_samples=a.n_samples, resolution=res,
                n_sensors_branch=n_branch, n_eval=res, n_skip=a.n_skip,
                chaotic=d["chaotic"]),
            model=ModelConfig(
                trunk_type=a.trunk, latent_dim=a.latent_dim,
                kan_grid_size=a.kan_grid, kan_use_layernorm=a.kan_layernorm,
                grid_extension_schedule=(
                    [tuple(map(int, s.split(":"))) for s in a.grid_ext]
                    if a.grid_ext else [])),
            spectral=SpectralConfig(
                embedding_type=a.embedding, n_frequencies=a.n_freq,
                sigma=a.sigma, seed=a.seed),
            train=TrainConfig(
                epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                sparsity_mu1=a.mu1, sparsity_mu2=a.mu2, seed=a.seed,
                device=a.device),
        )
        return cfg
