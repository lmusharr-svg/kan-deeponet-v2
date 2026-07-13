"""
PyTorch Dataset for DeepONet training.  [PATCHED]

CRITICAL FIX: create_dataloaders now accepts `groups` (e.g. trajectory IDs
from the chaotic generators) and splits train/test BY GROUP, never by pair.
For independent-sample datasets (Burgers, Darcy, ...) pass groups=None and
the old per-sample split applies (each sample is its own group).
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Optional


class DeepONetDataset(Dataset):
    """Point-mode dataset: one (function, coordinate) pair per item."""

    def __init__(self, u_branch, y_trunk, s_target, expand_pairs=True):
        self.u_branch = torch.tensor(u_branch, dtype=torch.float32)
        self.y_trunk = torch.tensor(y_trunk, dtype=torch.float32)
        self.s_target = torch.tensor(s_target, dtype=torch.float32)
        self.expand_pairs = expand_pairs
        self.n_functions = u_branch.shape[0]
        self.n_points = y_trunk.shape[0]
        self.total_len = self.n_functions * self.n_points if expand_pairs \
            else self.n_functions

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if self.expand_pairs:
            f, p = idx // self.n_points, idx % self.n_points
            return (self.u_branch[f], self.y_trunk[p],
                    self.s_target[f, p].unsqueeze(-1))
        return self.u_branch[idx], self.y_trunk, self.s_target[idx]


class DeepONetBatchDataset(Dataset):
    """Batch-mode dataset: full function with ALL evaluation points."""

    def __init__(self, u_branch, y_trunk, s_target):
        self.u_branch = torch.tensor(u_branch, dtype=torch.float32)
        self.y_trunk = torch.tensor(y_trunk, dtype=torch.float32)
        self.s_target = torch.tensor(s_target, dtype=torch.float32)

    def __len__(self):
        return self.u_branch.shape[0]

    def __getitem__(self, idx):
        return self.u_branch[idx], self.y_trunk, self.s_target[idx]


def group_split_indices(groups: np.ndarray, train_ratio: float, seed: int
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Split sample indices so that no group straddles train and test.
    Groups are shuffled, then assigned whole to train until the train_ratio
    of SAMPLES is (approximately) reached."""
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    n_total = len(groups)
    train_groups, count = [], 0
    for g in uniq:
        if count / n_total < train_ratio:
            train_groups.append(g)
            count += int(np.sum(groups == g))
    train_mask = np.isin(groups, np.array(train_groups))
    train_idx = np.nonzero(train_mask)[0]
    test_idx = np.nonzero(~train_mask)[0]
    if len(test_idx) == 0:
        raise ValueError("group split left an empty test set — need more "
                         "groups (trajectories) or a lower train_ratio")
    return train_idx, test_idx


def create_dataloaders(
    u_branch: np.ndarray,
    y_trunk: np.ndarray,
    s_target: np.ndarray,
    batch_size: int = 64,
    train_ratio: float = 0.8,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    batch_mode: bool = True,
    groups: Optional[np.ndarray] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create train/test DataLoaders.

    groups: (N,) array of group labels (trajectory IDs). If given, the split
    is BY GROUP — mandatory for chaotic-system data to avoid leakage. If
    None, a plain per-sample split is used (fine for independent samples).
    """
    n = u_branch.shape[0]
    if groups is not None:
        assert len(groups) == n, "groups must label every sample"
        train_idx, test_idx = group_split_indices(np.asarray(groups),
                                                  train_ratio, seed)
        n_tr_groups = len(np.unique(np.asarray(groups)[train_idx]))
        n_te_groups = len(np.unique(np.asarray(groups)[test_idx]))
        print(f"  [split] group-aware: {len(train_idx)} train pairs "
              f"({n_tr_groups} trajs) / {len(test_idx)} test pairs "
              f"({n_te_groups} trajs) — no trajectory straddles the split")
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(n)
        n_train = int(n * train_ratio)
        train_idx, test_idx = idx[:n_train], idx[n_train:]

    DS = DeepONetBatchDataset if batch_mode else DeepONetDataset
    train_ds = DS(u_branch[train_idx], y_trunk, s_target[train_idx])
    test_ds = DS(u_branch[test_idx], y_trunk, s_target[test_idx])

    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                       num_workers=num_workers, pin_memory=pin_memory),
            DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                       num_workers=num_workers, pin_memory=pin_memory))
