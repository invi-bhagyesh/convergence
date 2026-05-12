"""
Bootstrap Confidence Interval Module

This module computes bootstrap confidence intervals for probability-weighted metrics
by sampling random walks from the existing graph structure.

Key approach:
1. Sample random walks from the probability-weighted graph
2. Build new empirical graph from walks (no re-clustering)
3. Compute metrics on the new graph
4. Repeat many times in parallel using multiprocessing
"""

import multiprocessing as mp
import sys
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from utils.io_utils import logger


def sample_random_walk(
    start_node: str,
    transition_probs: Dict[str, Dict[str, float]],
    length: int,
    rng: np.random.Generator,
) -> List[str]:
    """
    Sample a random walk from the graph.

    :param start_node: Node to start from
    :param transition_probs: Dict mapping node -> {next_node: probability}
    :param length: Number of steps in the walk
    :param rng: Random number generator
    :return: List of nodes visited (including start_node)
    """
    walk = [start_node]
    current = start_node

    for _ in range(length - 1):
        if current not in transition_probs or not transition_probs[current]:
            break  # Dead end

        # Sample next node based on transition probabilities
        next_nodes = list(transition_probs[current].keys())
        probs = list(transition_probs[current].values())
        probs = np.array(probs)
        probs = probs / probs.sum()  # Normalize

        current = rng.choice(next_nodes, p=probs)
        walk.append(current)

    return walk


def bootstrap_sample_from_graph(
    edge_visits: Dict[Tuple[str, str], int],
    node_visits: Dict[str, int],
    n_walks: int,
    walk_lengths: List[int],
    seed: int,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    Generate a bootstrap sample by sampling random walks from the graph.

    :param edge_visits: Original edge visits
    :param node_visits: Original node visits
    :param n_walks: Number of walks to sample
    :param walk_lengths: List of walk lengths (one per walk)
    :param seed: Random seed for reproducibility
    :return: (bootstrap_edge_visits, bootstrap_node_visits)
    """
    rng = np.random.default_rng(seed)

    # Build transition probability matrix from edge visits
    transition_probs = {}
    node_outgoing = {}

    for (u, v), count in edge_visits.items():
        if u not in node_outgoing:
            node_outgoing[u] = 0
        node_outgoing[u] += count

    for (u, v), count in edge_visits.items():
        if u not in transition_probs:
            transition_probs[u] = {}
        transition_probs[u][v] = count / node_outgoing[u]

    # Sample starting nodes proportional to their visit counts
    nodes = list(node_visits.keys())
    node_probs = np.array([node_visits[node] for node in nodes])
    node_probs = node_probs / node_probs.sum()

    # Sample walks
    bootstrap_edge_visits = {}
    bootstrap_node_visits = {}

    for walk_idx in range(n_walks):
        start_node = rng.choice(nodes, p=node_probs)
        walk_length = walk_lengths[walk_idx]
        walk = sample_random_walk(start_node, transition_probs, walk_length, rng)

        # Count visits
        for node in walk:
            bootstrap_node_visits[node] = bootstrap_node_visits.get(node, 0) + 1

        # Count edges
        for i in range(len(walk) - 1):
            edge = (walk[i], walk[i + 1])
            bootstrap_edge_visits[edge] = bootstrap_edge_visits.get(edge, 0) + 1

    return bootstrap_edge_visits, bootstrap_node_visits


def _bootstrap_worker(args):
    """
    Worker function for parallel bootstrap computation.

    :param args: Tuple of (edge_visits, node_visits, n_walks, walk_lengths, gamma, n_iterations, seed)
    :return: Dictionary with metrics
    """
    edge_visits, node_visits, n_walks, walk_lengths, gamma, n_iterations, seed = args

    try:
        # Generate bootstrap sample
        boot_edge_visits, boot_node_visits = bootstrap_sample_from_graph(
            edge_visits, node_visits, n_walks, walk_lengths, seed
        )

        # Compute metrics (with validation disabled for speed)
        metrics = compute_probability_weighted_metrics(
            boot_edge_visits,
            boot_node_visits,
            gamma=gamma,
            n_iterations=n_iterations,
            validate=False,  # Disable validation for speed
        )

        return metrics

    except Exception as e:
        logger.minor(f"Bootstrap sample {seed} failed: {e}")
        return None


def compute_bootstrap_ci(
    edge_visits: Dict[Tuple[str, str], int],
    node_visits: Dict[str, int],
    n_walks: int,
    walk_length_distribution: List[int],
    gamma: float = 0.985,
    n_iterations: int = 100,
    n_bootstrap: int = 512,
    n_processes: int = 16,
    confidence_level: float = 0.90,
    seed: int = 42,
) -> Dict:
    """
    Compute bootstrap confidence intervals for probability-weighted metrics.

    :param edge_visits: Original edge visits
    :param node_visits: Original node visits
    :param n_walks: Number of walks to sample per bootstrap (should match original n_trajectories)
    :param walk_length_distribution: Distribution of walk lengths (to match original)
    :param gamma: Discount factor
    :param n_iterations: Number of matrix iterations
    :param n_bootstrap: Number of bootstrap samples (default 512)
    :param n_processes: Number of parallel processes (default 16)
    :param confidence_level: Confidence level (default 0.90)
    :param seed: Random seed
    :return: Dictionary with point estimates and CIs
    """
    logger.major(
        f"Computing bootstrap CIs with {n_bootstrap} samples, {n_processes} processes..."
    )

    # Compute point estimate on original graph
    logger.major("Computing point estimate on original graph...")
    point_estimate = compute_probability_weighted_metrics(
        edge_visits, node_visits, gamma=gamma, n_iterations=n_iterations, validate=True
    )

    # Prepare bootstrap tasks
    rng = np.random.default_rng(seed)
    tasks = []

    for boot_idx in range(n_bootstrap):
        # Sample walk lengths from original distribution
        boot_walk_lengths = rng.choice(
            walk_length_distribution, size=n_walks, replace=True
        ).tolist()
        boot_seed = int(rng.integers(0, 2**31))

        tasks.append(
            (
                edge_visits,
                node_visits,
                n_walks,
                boot_walk_lengths,
                gamma,
                n_iterations,
                boot_seed,
            )
        )

    # Run bootstrap in parallel using multiprocessing
    logger.major(
        f"Running {n_bootstrap} bootstrap samples in parallel ({n_processes} processes)..."
    )

    bootstrap_results = []
    with mp.Pool(processes=n_processes) as pool:
        pbar = tqdm(
            pool.imap_unordered(_bootstrap_worker, tasks),
            total=n_bootstrap,
            desc="    Bootstrap",
            unit="sample",
            ncols=80,
            file=sys.stdout,
        )
        for result in pbar:
            bootstrap_results.append(result)

    # Filter out failed samples
    bootstrap_results = [r for r in bootstrap_results if r is not None]
    n_successful = len(bootstrap_results)
    logger.major(f"Successful bootstrap samples: {n_successful}/{n_bootstrap}")

    min_required = min(
        50, n_bootstrap // 2
    )  # Require at least half, or 50, whichever is smaller
    if n_successful < min_required:
        raise ValueError(
            f"Too few successful bootstrap samples: {n_successful}/{n_bootstrap} (min required: {min_required})"
        )

    # Extract metrics
    metrics_of_interest = [
        "convergence_log_linear",
        "locality_log_linear",
        "convergence_log_log",
        "locality_log_log",
    ]

    bootstrap_distributions = {metric: [] for metric in metrics_of_interest}

    for result in bootstrap_results:
        for metric in metrics_of_interest:
            if metric in result:
                bootstrap_distributions[metric].append(result[metric])

    # Compute confidence intervals
    alpha = 1 - confidence_level
    lower_percentile = 100 * (alpha / 2)
    upper_percentile = 100 * (1 - alpha / 2)

    confidence_intervals = {}
    for metric in metrics_of_interest:
        values = np.array(bootstrap_distributions[metric])
        lower = np.percentile(values, lower_percentile)
        upper = np.percentile(values, upper_percentile)
        std = np.std(values)

        confidence_intervals[metric] = {
            "point_estimate": float(point_estimate[metric]),
            "lower": float(lower),
            "upper": float(upper),
            "std": float(std),
            "n_bootstrap": n_successful,
        }

    logger.major(f"\nBootstrap Confidence Intervals ({int(confidence_level*100)}%):")
    for metric, ci in confidence_intervals.items():
        logger.major(
            f"  {metric}: {ci['point_estimate']:.6f} "
            f"[{ci['lower']:.6f}, {ci['upper']:.6f}] (std: {ci['std']:.6f})"
        )

    return {
        "confidence_level": confidence_level,
        "n_bootstrap": n_bootstrap,
        "n_successful": n_successful,
        "confidence_intervals": confidence_intervals,
        "point_estimate": {
            metric: float(point_estimate[metric]) for metric in metrics_of_interest
        },
    }
