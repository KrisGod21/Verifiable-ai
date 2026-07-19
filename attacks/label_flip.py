"""
attacks/label_flip.py
=====================
Baseline Attack: Label Flipping.

Purpose
-------
Simplest possible poisoning attack. Used as a BASELINE ONLY to establish
that the attack surface is real.

The attack does not modify the model update directly — instead, the
malicious client trains on data with flipped labels (src_class → target_class).
The resulting model update naturally drifts toward the attacker's objective.

Mathematical formulation
------------------------
For each sample (x, y) in the malicious client's local data:
    if y == src_class:
        y' = target_class
    else:
        y' = y  (or optionally flip all classes)

The malicious client then trains normally on {(x, y')} and returns the
resulting Δw. No explicit modification to the update vector.

Why it is weak
--------------
The model update from label flipping is small and noisy. It is easy to
detect via cosine deviation (the update direction deviates from the
honest mean). This is intentional — it provides a lower bound on attack
effectiveness that more sophisticated attacks (constrain-scale, adaptive)
must exceed.

Role: Baseline (not part of our proposed pipeline)
Based on: Biggio et al. 2012; Fang et al. 2020
"""

import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from attacks.base import BaseAttack
from train import local_train


class LabelFlipAttack(BaseAttack):
    """
    Label flipping attack: flips src_class → target_class in local training data.

    Note: This attack modifies training behaviour, not the update directly.
    The MaliciousClient should use a dataloader built from a FlippedDataset
    rather than calling this attack's apply() method directly.

    The apply() method here is a no-op (returns the update unchanged)
    because the attack is implemented at the data level via FlippedDataset.

    Parameters
    ----------
    src_class : int
        Original class label to flip FROM.
    target_class : int
        Class label to flip TO.
    flip_all : bool
        If True, all labels → target_class (stronger but more detectable).
    """

    def __init__(
        self,
        src_class: int = 0,
        target_class: int = 1,
        flip_all: bool = False,
    ) -> None:
        self.src_class = src_class
        self.target_class = target_class
        self.flip_all = flip_all

    def apply(
        self,
        delta_w: Dict[str, torch.Tensor],
        global_model: nn.Module,
        context: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Label flip attack is implemented at the data level (FlippedDataset).
        This apply() is a pass-through — no update modification needed.
        """
        return delta_w

    def create_flipped_dataset(self, dataset: Dataset) -> "FlippedDataset":
        """
        Wrap a dataset to flip labels according to the attack parameters.

        Parameters
        ----------
        dataset : Dataset
        Returns
        -------
        FlippedDataset
        """
        return FlippedDataset(dataset, self.src_class, self.target_class, self.flip_all)


class FlippedDataset(Dataset):
    """
    Dataset wrapper that flips labels for the label-flip attack.

    Parameters
    ----------
    base_dataset : Dataset
    src_class : int
    target_class : int
    flip_all : bool
    """

    def __init__(
        self,
        base_dataset: Dataset,
        src_class: int,
        target_class: int,
        flip_all: bool = False,
    ) -> None:
        self.base_dataset = base_dataset
        self.src_class = src_class
        self.target_class = target_class
        self.flip_all = flip_all

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int):
        x, y = self.base_dataset[idx]
        y = int(y)
        if self.flip_all:
            y = self.target_class
        elif y == self.src_class:
            y = self.target_class
        return x, torch.tensor(y, dtype=torch.long)
