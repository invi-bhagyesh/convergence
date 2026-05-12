"""
Probability-Weighted Motif Metrics Module

This module computes convergence and locality metrics from a probability-weighted graph
using both log-linear and log-log formulations.

Key components:
- Takes a probability-weighted graph and empirical distribution as input
- Computes diamond, V, and Lambda counts
- Returns both log-linear and log-log metrics
"""

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from utils.io_utils import logger


def compute_probability_weighted_metrics(
    edge_visits: dict,
    node_visits: dict,
    gamma: float = 0.985,
    n_iterations: int = 100,
    validate: bool = True,
) -> dict:
    """
    Compute probability-weighted motif metrics from a graph.

    :param edge_visits: Dictionary mapping (u, v) -> visit_count
    :param node_visits: Dictionary mapping node_id -> visit_count
    :param gamma: Discount factor (default 0.985)
    :param n_iterations: Number of matrix iterations (default 100)
    :param validate: Whether to run validation checks (default True)
    :return: Dictionary with all metrics
    """
    # Build probability-weighted graph
    nodes = list(node_visits.keys())
    n = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    logger.major(f"Building probability-weighted graph: {n} nodes")

    # Count outgoing visits
    node_outgoing = {}
    for (u, v), count in edge_visits.items():
        if u not in node_outgoing:
            node_outgoing[u] = 0
        node_outgoing[u] += count

    # Build W_1 with discount factor
    W = np.zeros((n, n))
    for (u, v), count in edge_visits.items():
        if u in node_to_idx and v in node_to_idx:
            i, j = node_to_idx[u], node_to_idx[v]
            prob = count / node_outgoing[u]
            W[i, j] = prob * gamma

    # Iterative matrix computation: W_{n+1} = (I + U_n) × W_n, U_{n+1} = U_n × U_n
    logger.major(
        f"Computing W_{n_iterations} with corrected recurrence (early stopping enabled)..."
    )
    I = np.eye(n)
    U = W.copy()

    converged_at = None
    for iteration in tqdm(
        range(n_iterations), desc="Matrix iterations", disable=not validate
    ):
        if np.any(np.isnan(W)) or np.any(np.isinf(W)):
            raise ValueError(f"Numerical instability in W at iteration {iteration}")
        if np.any(np.isnan(U)) or np.any(np.isinf(U)):
            raise ValueError(f"Numerical instability in U at iteration {iteration}")

        W_old = W.copy()
        W_new = (I + U) @ W
        U = U @ U
        W = W_new

        # Early stopping: check convergence after 20 iterations
        if iteration >= 20:
            max_change = np.abs(W - W_old).max()
            if max_change < 1e-12:
                converged_at = iteration + 1
                logger.major(
                    f"Converged at iteration {converged_at} (max change: {max_change:.2e})"
                )
                break

    if converged_at is None:
        logger.major(f"Matrix W_{n_iterations} computed (did not converge)")
    else:
        logger.major(f"Matrix converged at iteration {converged_at}/{n_iterations}")

    # Validation: matrix sum
    if validate:
        total_sum = W.sum()
        expected_sum = gamma * n / (1 - gamma)
        sum_error = abs(total_sum - expected_sum) / expected_sum

        logger.major(
            f"W_{n_iterations} sum: {total_sum:.2f}, expected: {expected_sum:.2f}, error: {sum_error:.2e}"
        )

        if sum_error > 0.01:
            raise ValueError(
                f"W_{n_iterations} sum validation failed: got {total_sum:.2f}, "
                f"expected {expected_sum:.2f} (error: {sum_error:.2%})"
            )

    # Compute W'
    W_prime = W @ W

    # Compute distribution g (uniform approximation)
    # In full pipeline, this would use proper starting distribution
    g = np.ones(n) / n

    # Compute empirical distribution h
    visit_counts = np.array([node_visits[node] for node in nodes])
    h = visit_counts / visit_counts.sum()

    # Distribution comparison
    if validate:
        cosine_sim = cosine_similarity([g], [h])[0, 0]
        correlation, _ = pearsonr(g, h)
        mask = h > 1e-10
        relative_errors = np.abs(g[mask] - h[mask]) / h[mask]
        mean_relative_error = relative_errors.mean()

        logger.major(
            f"Distribution (g vs h): cosine={cosine_sim:.6f}, "
            f"corr={correlation:.6f}, rel_error={mean_relative_error:.6f}"
        )

    # Compute motif counts
    logger.major("Computing motif counts...")

    diamond_count_outgoing = 0.0
    diamond_count_incoming = 0.0
    v_count = 0.0
    lambda_count = 0.0

    # Outgoing-based counts
    expected_row_sum = gamma / (1 - gamma)
    for i in tqdm(range(n), desc="Outgoing", disable=not validate):
        if validate:
            row_sum = W[i, :].sum()
            row_error = abs(row_sum - expected_row_sum) / expected_row_sum
            if row_error > 0.01:
                raise ValueError(
                    f"Row {i} sum validation failed: got {row_sum:.6f}, "
                    f"expected {expected_row_sum:.6f} (error: {row_error:.2%})"
                )

        # Diamond count: g[i]^2 * sum_j(W'[i,j]^2)
        diamond_count_outgoing += (g[i] ** 2) * (W_prime[i, :] ** 2).sum()

        # V-count: g[i]^2 * ((γ / (1 - γ))^2 - sum_j(W[i,j]^2))
        v_count += (g[i] ** 2) * ((gamma / (1 - gamma)) ** 2 - (W[i, :] ** 2).sum())

    # Incoming-based counts
    for j in tqdm(range(n), desc="Incoming", disable=not validate):
        s = g * W[:, j]
        s_prime = g * W_prime[:, j]

        # Diamond count: sum_i(s'[i]^2)
        diamond_count_incoming += (s_prime**2).sum()

        # Lambda-count: (sum_i(s[i]))^2 - sum_i(s[i]^2)
        lambda_count += (s.sum() ** 2) - (s**2).sum()

    # Verify diamond counts match
    diamond_error = (
        abs(diamond_count_outgoing - diamond_count_incoming) / diamond_count_outgoing
    )
    if validate:
        logger.major(
            f"Diamond counts: outgoing={diamond_count_outgoing:.6f}, "
            f"incoming={diamond_count_incoming:.6f}, error={diamond_error:.2e}"
        )

        if diamond_error > 0.01:
            logger.major(f"WARNING: Diamond count mismatch: {diamond_error:.2%}")

    diamond_count = (diamond_count_outgoing + diamond_count_incoming) / 2.0

    W_sum = W.sum()

    log_diamond = np.log(diamond_count)
    log_v = np.log(v_count)
    log_lambda = np.log(lambda_count)

    # Log-linear metrics
    convergence_log_linear = log_lambda - log_v
    locality_log_linear = log_diamond - (log_v + log_lambda)

    # Log-log metrics
    convergence_log_log = np.log(np.abs(log_lambda)) - np.log(np.abs(log_v))
    locality_log_log = np.log(np.abs(log_v + log_lambda)) - np.log(np.abs(log_diamond))

    logger.major(
        f"Metrics:\n"
        f"  Convergence (log-linear): {convergence_log_linear:.6f}\n"
        f"  Locality (log-linear): {locality_log_linear:.6f}\n"
        f"  Convergence (log-log): {convergence_log_log:.6f}\n"
        f"  Locality (log-log): {locality_log_log:.6f}"
    )

    return {
        "method": "probability_weighted",
        "gamma": gamma,
        "n_iterations": n_iterations,
        # Raw counts
        "diamond_count_raw": float(diamond_count),
        "v_count_raw": float(v_count),
        "lambda_count_raw": float(lambda_count),
        # Diamond verification
        "diamond_count_outgoing": float(diamond_count_outgoing),
        "diamond_count_incoming": float(diamond_count_incoming),
        "diamond_count_error": float(diamond_error),
        # Log values
        "log_diamond": float(log_diamond),
        "log_v": float(log_v),
        "log_lambda": float(log_lambda),
        # Log-linear metrics
        "convergence_log_linear": float(convergence_log_linear),
        "locality_log_linear": float(locality_log_linear),
        # Log-log metrics
        "convergence_log_log": float(convergence_log_log),
        "locality_log_log": float(locality_log_log),
        # Validation
        "W_sum": float(W_sum),
        "W_sum_expected": float(expected_sum) if validate else None,
        "W_sum_error": float(sum_error) if validate else None,
    }
