"""
train.py
========
Infrastructure module: Local training and evaluation functions.

Purpose
-------
Implements the core local training loop used by all FL clients (both honest
and malicious). The training is standard SGD/Adam on cross-entropy loss.

The key output is Δw_i = w_local - w_global: the parameter update that the
client sends to the server. The server aggregates these updates via FedAvg.

Mathematical context
--------------------
FedAvg local update (McMahan et al. 2017):
    For each local epoch e = 1..E:
        For each minibatch (x, y):
            w ← w - η · ∇L(w; x, y)

    Δw_i = w_after_local_training - w_before_local_training
         = (the update sent to the server)

The server then aggregates:
    w_global ← w_global + Σᵢ (nᵢ/N) · Δw_i

This module does NOT implement the aggregation — that is in fl/server.py.

Based on
--------
McMahan et al. "Communication-Efficient Learning of Deep Networks
from Distributed Data." AISTATS 2017.
"""

import copy
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def local_train(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    epochs: int = 1,
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> Tuple[Dict[str, torch.Tensor], float, float]:
    """
    Run local training on a client and return the parameter delta.

    Parameters
    ----------
    model : nn.Module
        The global model (will NOT be modified in-place; a copy is trained).
    dataloader : DataLoader
        Client's local data.
    optimizer_name : str
        "sgd" or "adam".
    lr : float
        Learning rate.
    momentum : float
        SGD momentum (ignored for Adam).
    weight_decay : float
        L2 regularisation coefficient.
    epochs : int
        Number of local training epochs.
    device : torch.device, optional
        Defaults to CUDA if available, else CPU.
    verbose : bool
        If True, print loss per epoch.

    Returns
    -------
    delta_w : Dict[str, torch.Tensor]
        Parameter delta: w_local - w_global. Same keys as model.state_dict().
    train_loss : float
        Average training loss across all local epochs.
    train_time : float
        Wall-clock time for local training (seconds).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Deep copy: local training must NOT modify the original global model
    local_model = copy.deepcopy(model).to(device)
    global_state = copy.deepcopy(model.state_dict())  # Save initial weights

    # Set up optimiser
    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(local_model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(
            local_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )

    criterion = nn.CrossEntropyLoss()
    local_model.train()

    total_loss = 0.0
    total_batches = 0
    t_start = time.perf_counter()

    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = local_model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if verbose and n_batches > 0:
            print(f"  Epoch {epoch+1}/{epochs} — loss: {epoch_loss/n_batches:.4f}")

        total_loss += epoch_loss
        total_batches += n_batches

    train_time = time.perf_counter() - t_start
    avg_loss = total_loss / max(total_batches, 1)

    # Compute Δw = w_local - w_global (CPU tensors for transmission)
    local_state = local_model.state_dict()
    delta_w: Dict[str, torch.Tensor] = {}
    for key in global_state:
        delta_w[key] = (local_state[key].cpu().float() - global_state[key].cpu().float())

    return delta_w, avg_loss, train_time


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: Optional[torch.device] = None,
    num_classes: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Evaluate a model on a dataloader.

    Parameters
    ----------
    model : nn.Module
    dataloader : DataLoader
    device : torch.device, optional
    num_classes : int, optional
        If provided, enables per-class accuracy logging (not returned here).

    Returns
    -------
    accuracy : float
        Fraction of correctly classified samples.
    avg_loss : float
        Average cross-entropy loss.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_correct = 0
    total_samples = 0
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            preds = logits.argmax(dim=1)
            total_correct += (preds == y_batch).sum().item()
            total_samples += y_batch.size(0)
            total_loss += loss.item()
            n_batches += 1

    accuracy = total_correct / max(total_samples, 1)
    avg_loss = total_loss / max(n_batches, 1)
    return accuracy, avg_loss


def evaluate_backdoor(
    model: nn.Module,
    dataloader: DataLoader,
    trigger_fn,
    target_class: int,
    device: Optional[torch.device] = None,
) -> float:
    """
    Compute Attack Success Rate (ASR) for a backdoor attack.

    ASR = fraction of triggered samples that are classified as target_class.

    Parameters
    ----------
    model : nn.Module
    dataloader : DataLoader
        Clean test data (the trigger is applied on-the-fly).
    trigger_fn : callable
        Function (x_batch) → x_triggered_batch
        Applies the backdoor trigger pattern to a batch of inputs.
    target_class : int
        The class the attacker wants the model to predict for triggered inputs.
    device : torch.device, optional

    Returns
    -------
    asr : float
        Attack Success Rate in [0, 1].
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    total_success = 0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            # Only test on samples NOT already of target class
            # (to avoid inflating ASR with naturally correct predictions)
            mask = y_batch != target_class
            if mask.sum() == 0:
                continue

            x_clean = x_batch[mask]
            x_triggered = trigger_fn(x_clean).to(device)

            logits = model(x_triggered)
            preds = logits.argmax(dim=1)

            total_success += (preds == target_class).sum().item()
            total_samples += x_triggered.size(0)

    return total_success / max(total_samples, 1)
