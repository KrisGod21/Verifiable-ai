"""
fl/client.py
============
Infrastructure module: FL client behaviour (honest and malicious).

Purpose
-------
Implements the two types of FL clients:
  - HonestClient: runs local training faithfully
  - MaliciousClient: applies an attack module to the update before returning it

Design
------
Both client types share the same interface: .compute_update() → Δw
This allows the server to treat all clients identically (it does not know
who is malicious — that is what the detector is for).

The separation of honest/malicious logic keeps attack implementations
isolated in the attacks/ package, and the FL orchestration clean.

Role: Infrastructure (not a research contribution by itself)
"""

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import local_train


class HonestClient:
    """
    An honest FL client that trains locally and returns the true gradient update.

    Parameters
    ----------
    client_id : int
        Unique identifier.
    dataloader : DataLoader
        This client's local data partition.
    config : dict
        Training hyperparameters (lr, epochs, optimizer_name, etc.).
    device : torch.device, optional
    """

    def __init__(
        self,
        client_id: int,
        dataloader: DataLoader,
        config: Dict,
        device: Optional[torch.device] = None,
    ) -> None:
        self.client_id = client_id
        self.dataloader = dataloader
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_samples = len(dataloader.dataset)  # type: ignore[arg-type]

    def compute_update(
        self, global_model: nn.Module
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Run local training and return the parameter delta Δw.

        Parameters
        ----------
        global_model : nn.Module
            Current global model from the server.

        Returns
        -------
        delta_w : dict
            w_local - w_global (parameter update to send to server).
        metadata : dict
            Auxiliary info: train_loss, train_time, n_samples, client_id.
        """
        delta_w, train_loss, train_time = local_train(
            model=global_model,
            dataloader=self.dataloader,
            optimizer_name=self.config.get("optimizer", "sgd"),
            lr=self.config.get("lr", 0.01),
            momentum=self.config.get("momentum", 0.9),
            weight_decay=self.config.get("weight_decay", 1e-4),
            epochs=self.config.get("local_epochs", 1),
            device=self.device,
        )
        metadata = {
            "client_id": self.client_id,
            "train_loss": train_loss,
            "train_time": train_time,
            "n_samples": self.n_samples,
            "is_malicious": False,
        }
        return delta_w, metadata


class MaliciousClient:
    """
    A malicious FL client that applies an attack to its local update.

    The client first trains locally (to obtain a plausible honest update),
    then passes the update (and the global model) to the attack module,
    which modifies it according to the attack strategy.

    Parameters
    ----------
    client_id : int
    dataloader : DataLoader
        This client's local data (possibly containing trigger patterns).
    attack : BaseAttack
        Attack module from attacks/ package.
    config : dict
    device : torch.device, optional
    """

    def __init__(
        self,
        client_id: int,
        dataloader: DataLoader,
        attack,
        config: Dict,
        device: Optional[torch.device] = None,
    ) -> None:
        self.client_id = client_id
        self.dataloader = dataloader
        self.attack = attack
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_samples = len(dataloader.dataset)  # type: ignore[arg-type]

    def compute_update(
        self,
        global_model: nn.Module,
        context: Optional[Dict] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Compute a poisoned parameter update.

        Parameters
        ----------
        global_model : nn.Module
            Current global model.
        context : dict, optional
            Contextual information passed to the attack module
            (e.g., honest updates for constrain-and-scale, round number).

        Returns
        -------
        poisoned_delta_w : dict
            The attack-modified update.
        metadata : dict
        """
        # Step 1: Honest local training (produces base update)
        delta_w, train_loss, train_time = local_train(
            model=global_model,
            dataloader=self.dataloader,
            optimizer_name=self.config.get("optimizer", "sgd"),
            lr=self.config.get("lr", 0.01),
            momentum=self.config.get("momentum", 0.9),
            weight_decay=self.config.get("weight_decay", 1e-4),
            epochs=self.config.get("local_epochs", 1),
            device=self.device,
        )

        # Step 2: Apply attack to the update
        ctx = context or {}
        ctx["device"] = self.device
        poisoned_delta_w = self.attack.apply(delta_w, global_model, ctx)

        metadata = {
            "client_id": self.client_id,
            "train_loss": train_loss,
            "train_time": train_time,
            "n_samples": self.n_samples,
            "is_malicious": True,
            "attack_type": type(self.attack).__name__,
        }
        return poisoned_delta_w, metadata
