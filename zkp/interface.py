"""
zkp/interface.py
================
Infrastructure: Pluggable ZK Verification Interface.

Purpose
-------
Defines the abstract interface that any ZK verification backend must implement.
This ensures that replacing the current stub with a real prover (EZKL, RISC Zero,
SP1, GKR) requires NO changes to the experiment code — only a new implementation
of this interface.

Design Pattern: Strategy Pattern
---------------------------------
The experiment runner holds a reference to a ZKVerifierInterface.
It calls generate_and_verify() and records the returned metrics.
The actual prover implementation is irrelevant to the experiment logic.

Integration Points for Real ZK Provers
----------------------------------------
To integrate EZKL:
    class EZKLVerifier(ZKVerifierInterface):
        def generate_proof(self, update, params):
            # Call ezkl.gen_proof(...)
            ...
        def verify_proof(self, proof, public_inputs):
            # Call ezkl.verify(...)
            ...

To integrate RISC Zero:
    class RISCZeroVerifier(ZKVerifierInterface):
        ...

The experiment code in experiments/runner.py does not change.

Role: Infrastructure (not a research contribution)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class Proof:
    """
    Container for a ZK proof.

    Fields
    ------
    proof_bytes : bytes or None
        The raw proof (None for stub/simulation).
    public_inputs : dict
        Public inputs to the verifier (e.g., model hash, update commitment).
    gen_time : float
        Time to generate the proof (seconds).
    size_bytes : int
        Size of the proof in bytes.
    prover_name : str
        Name of the prover backend.
    """
    proof_bytes: Any  # bytes | None
    public_inputs: Dict[str, Any]
    gen_time: float
    size_bytes: int
    prover_name: str = "stub"


class ZKVerifierInterface(ABC):
    """
    Abstract base class for all ZK verification backends.

    Any class implementing this interface can be used as a drop-in
    replacement for the benchmark stub.
    """

    @abstractmethod
    def generate_proof(
        self,
        client_update: np.ndarray,
        model_params: np.ndarray,
        **kwargs: Any,
    ) -> Proof:
        """
        Generate a ZK proof for a client update.

        Parameters
        ----------
        client_update : np.ndarray, shape (d,)
            Flattened client update vector Δw_i.
        model_params : np.ndarray, shape (d,)
            Current global model parameters w.
        **kwargs : additional prover-specific inputs.

        Returns
        -------
        Proof
        """
        ...

    @abstractmethod
    def verify_proof(self, proof: Proof) -> bool:
        """
        Verify a ZK proof.

        Parameters
        ----------
        proof : Proof

        Returns
        -------
        bool : True if the proof is valid.
        """
        ...

    def generate_and_verify(
        self,
        client_update: np.ndarray,
        model_params: Optional = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Convenience method: generate proof and verify it, returning metrics.

        Parameters
        ----------
        client_update : np.ndarray
        model_params : np.ndarray, optional

        Returns
        -------
        dict with keys: gen_time, verify_time, proof_size_bytes, verified
        """
        import time
        if model_params is None:
            model_params = np.zeros_like(client_update)

        proof = self.generate_proof(client_update, model_params, **kwargs)

        t_verify_start = time.perf_counter()
        verified = self.verify_proof(proof)
        verify_time = time.perf_counter() - t_verify_start

        return {
            "gen_time": proof.gen_time,
            "verify_time": verify_time,
            "proof_size_bytes": proof.size_bytes,
            "verified": verified,
            "prover": proof.prover_name,
        }
