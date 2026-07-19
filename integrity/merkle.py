"""Deterministic SHA-256 Merkle commitments for update batches."""

from __future__ import annotations

import hashlib
from typing import Iterable, List

import numpy as np


def update_hash(update: np.ndarray) -> str:
    """Return the SHA-256 commitment for one flattened model update."""
    return hashlib.sha256(np.ascontiguousarray(update).tobytes()).hexdigest()


def merkle_root(leaves: Iterable[str]) -> str:
    """Return a duplicate-last binary Merkle root for hexadecimal leaf hashes."""
    level: List[bytes] = [bytes.fromhex(leaf) for leaf in leaves]
    if not level:
        return hashlib.sha256(b"").hexdigest()
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()
