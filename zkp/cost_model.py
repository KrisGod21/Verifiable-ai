"""
zkp/cost_model.py
=================
Infrastructure module: Cost Model for Hybrid Defense Pipeline.

Purpose
-------
Computes and details the round-level latency and communication costs.
Enables comparisons between Full ZKP verification every round and
selective Adaptive Proof-of-Sampling.

Mathematical Formulation
------------------------
  T_round = k * (T_gen + T_ver) + N * T_light

where:
  - N is the total number of participating clients.
  - k is the number of clients sampled for ZK verification (k <= N).
  - T_gen is the proof generation time per client (expensive).
  - T_ver is the proof verification time per client (expensive).
  - T_light is the hybrid anomaly scoring time per client (very cheap).
"""

from typing import Dict, Any


def estimate_round_costs(
    num_clients: int,
    num_sampled: int,
    avg_gen_time: float,
    avg_verify_time: float,
    t_light: float = 0.01,
    proof_size_bytes: int = 1024,
) -> Dict[str, Any]:
    """
    Estimate total round costs (time & communication) based on the cost model.

    Parameters
    ----------
    num_clients : int
        Total participating clients (N).
    num_sampled : int
        Sampled clients for ZK verification (k).
    avg_gen_time : float
        Average proof generation time (T_gen).
    avg_verify_time : float
        Average proof verification time (T_ver).
    t_light : float
        Average time for lightweight anomaly scoring (T_light).
    proof_size_bytes : int
        Size of ZK proof per client in bytes.

    Returns
    -------
    Dict[str, Any]
        Breakdown of costs.
    """
    t_verify = avg_gen_time + avg_verify_time
    
    # Standard Full ZK cost (k = N)
    full_zk_time = num_clients * t_verify
    full_zk_comm_bytes = num_clients * proof_size_bytes

    # PoS Hybrid Cost
    pos_hybrid_time = num_sampled * t_verify + num_clients * t_light
    pos_hybrid_comm_bytes = num_sampled * proof_size_bytes

    # Savings
    time_saved = max(0.0, full_zk_time - pos_hybrid_time)
    comm_saved = max(0, full_zk_comm_bytes - pos_hybrid_comm_bytes)
    
    savings_ratio = (
        time_saved / full_zk_time if full_zk_time > 0 else 0.0
    )

    return {
        "num_clients": num_clients,
        "num_sampled": num_sampled,
        "t_verify_per_client": t_verify,
        "t_light_total": num_clients * t_light,
        "full_zk_estimated_time_s": full_zk_time,
        "full_zk_estimated_comm_bytes": full_zk_comm_bytes,
        "pos_hybrid_estimated_time_s": pos_hybrid_time,
        "pos_hybrid_estimated_comm_bytes": pos_hybrid_comm_bytes,
        "time_saved_s": time_saved,
        "comm_saved_bytes": comm_saved,
        "cost_reduction_ratio": savings_ratio,
    }
