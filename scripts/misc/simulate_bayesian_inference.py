"""
Bayesian Inference Simulation for Convergence-Locality Analysis

This script simulates Bayesian inference processes and computes their
convergence/locality metrics for comparison with reasoning model behavior.

Simulations:
1. Unimodal Bayesian: N(0,1) prior, N(0,1) error, ground truth mean = 0
2. Bimodal Bayesian: Same but ground truth mean ~ Uniform({-1, +1}) per walk

Each walk is a 512-element sequence of samples from N(ground_truth, 1).
Each step's posterior N(mu, 1/n) is mapped to node (round(mu*20), n).

Usage:
    python -m scripts.misc.simulate_bayesian_inference
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

import utils.path_utils  # noqa: F401
from core.analyzer.bootstrap_ci import (
    bootstrap_sample_from_graph,
)
from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from utils.io_utils import logger

# Configuration
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
N_WALKS = 256  # Match the number of trajectories in the pipeline
WALK_LENGTH = 36  # Match average trajectory length from reasoning graphs
N_BOOTSTRAP = 512
N_PROCESSES = 16
GAMMA = 0.985
RANDOM_SEED = 42


def round_to_zero(x: float) -> int:
    """Round toward zero (truncate)."""
    if x >= 0:
        return int(np.floor(x))
    else:
        return int(np.ceil(x))


def simulate_bayesian_walk(
    ground_truth_mean: float,
    walk_length: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """
    Simulate a Bayesian inference walk.

    Each step:
    - Draw sample from N(ground_truth_mean, 1)
    - Update posterior: after n samples with sum S, posterior is N(S/n, 1/n)
    - Map to node: (round_to_zero(mu * 20), n)

    Args:
        ground_truth_mean: The true mean being estimated
        walk_length: Number of samples to draw
        rng: Random number generator

    Returns:
        List of (mu_quantized, n) tuples representing the walk
    """
    walk = []
    running_sum = 0.0

    for n in range(1, walk_length + 1):
        # Draw sample from true distribution
        sample = rng.normal(ground_truth_mean, 1.0)
        running_sum += sample

        # Posterior mean
        posterior_mean = running_sum / n

        # Quantize: round(mu * 20) toward zero, n is sample count
        mu_quantized = round_to_zero(posterior_mean * 20)

        walk.append((mu_quantized, n))

    return walk


def walks_to_graph(
    walks: List[List[Tuple[int, int]]],
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    Convert walks to edge_visits and node_visits dictionaries.

    Args:
        walks: List of walks, each walk is list of (mu_quantized, n) tuples

    Returns:
        (edge_visits, node_visits) dictionaries
    """
    edge_visits = {}
    node_visits = {}

    for walk in walks:
        # Convert to string node IDs for consistency with existing code
        node_ids = [f"({mu},{n})" for mu, n in walk]

        # Count node visits
        for node_id in node_ids:
            node_visits[node_id] = node_visits.get(node_id, 0) + 1

        # Count edge visits
        for i in range(len(node_ids) - 1):
            edge = (node_ids[i], node_ids[i + 1])
            edge_visits[edge] = edge_visits.get(edge, 0) + 1

    return edge_visits, node_visits


def simulate_unimodal_bayesian(
    n_walks: int = N_WALKS,
    walk_length: int = WALK_LENGTH,
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int], List[int]]:
    """
    Simulate unimodal Bayesian inference.
    Ground truth mean = 0 for all walks.

    Returns:
        (edge_visits, node_visits, walk_lengths)
    """
    rng = np.random.default_rng(seed)

    walks = []
    for _ in tqdm(range(n_walks), desc="Simulating unimodal Bayesian"):
        walk = simulate_bayesian_walk(
            ground_truth_mean=0.0,
            walk_length=walk_length,
            rng=rng,
        )
        walks.append(walk)

    edge_visits, node_visits = walks_to_graph(walks)
    walk_lengths = [len(w) for w in walks]

    return edge_visits, node_visits, walk_lengths


def simulate_bimodal_bayesian(
    n_walks: int = N_WALKS,
    walk_length: int = WALK_LENGTH,
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int], List[int]]:
    """
    Simulate bimodal Bayesian inference.
    Ground truth mean ~ Uniform({-1, +1}) independently for each walk.

    Returns:
        (edge_visits, node_visits, walk_lengths)
    """
    rng = np.random.default_rng(seed)

    walks = []
    for _ in tqdm(range(n_walks), desc="Simulating bimodal Bayesian"):
        # Sample ground truth from {-1, +1}
        ground_truth = rng.choice([-1.0, 1.0])

        walk = simulate_bayesian_walk(
            ground_truth_mean=ground_truth,
            walk_length=walk_length,
            rng=rng,
        )
        walks.append(walk)

    edge_visits, node_visits = walks_to_graph(walks)
    walk_lengths = [len(w) for w in walks]

    return edge_visits, node_visits, walk_lengths


def _bootstrap_worker_no_validate(args):
    """Worker function for bootstrap with validation disabled."""
    edge_visits, node_visits, n_walks, walk_lengths, gamma, n_iterations, seed = args

    try:
        # Generate bootstrap sample
        boot_edge_visits, boot_node_visits = bootstrap_sample_from_graph(
            edge_visits, node_visits, n_walks, walk_lengths, seed
        )

        # Compute metrics without validation (for DAG graphs)
        metrics = compute_probability_weighted_metrics(
            boot_edge_visits,
            boot_node_visits,
            gamma=gamma,
            n_iterations=n_iterations,
            validate=False,
        )

        return metrics

    except Exception as e:
        logger.minor(f"Bootstrap sample {seed} failed: {e}")
        return None


def compute_bootstrap_ci_no_validate(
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
    Compute bootstrap CIs without validation (for DAG graphs).
    """
    # Compute point estimate
    point_estimate = compute_probability_weighted_metrics(
        edge_visits, node_visits, gamma=gamma, n_iterations=n_iterations, validate=False
    )

    # Prepare bootstrap tasks
    rng = np.random.default_rng(seed)
    tasks = []

    for boot_idx in range(n_bootstrap):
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

    # Run bootstrap in parallel
    bootstrap_results = []
    with mp.Pool(processes=n_processes) as pool:
        pbar = tqdm(
            pool.imap_unordered(_bootstrap_worker_no_validate, tasks),
            total=n_bootstrap,
            desc="    Bootstrap",
            unit="sample",
            ncols=80,
            file=sys.stdout,
        )
        for result in pbar:
            bootstrap_results.append(result)

    # Filter out failed samples
    valid_results = [r for r in bootstrap_results if r is not None]
    logger.major(f"  Valid bootstrap samples: {len(valid_results)}/{n_bootstrap}")

    if len(valid_results) < 10:
        raise ValueError(f"Too few valid bootstrap samples: {len(valid_results)}")

    # Compute CIs
    alpha = 1 - confidence_level
    lower_pct = alpha / 2 * 100
    upper_pct = (1 - alpha / 2) * 100

    metrics_to_ci = [
        "convergence_log_linear",
        "locality_log_linear",
        "convergence_log_log",
        "locality_log_log",
    ]

    confidence_intervals = {}
    bootstrap_samples = {}

    for metric in metrics_to_ci:
        values = [r[metric] for r in valid_results if r.get(metric) is not None]
        if values:
            values = np.array(values)
            lower = np.percentile(values, lower_pct)
            upper = np.percentile(values, upper_pct)
            confidence_intervals[metric] = {
                "point_estimate": point_estimate[metric],
                "lower": lower,
                "upper": upper,
                "ci": [lower, upper],
                "n_valid_samples": len(values),
            }
            bootstrap_samples[metric] = values.tolist()

    return {
        "point_estimate": point_estimate,
        "confidence_intervals": confidence_intervals,
        "bootstrap_samples": bootstrap_samples,
        "n_bootstrap": n_bootstrap,
        "n_valid": len(valid_results),
        "confidence_level": confidence_level,
    }


def compute_metrics_with_ci(
    edge_visits: Dict[Tuple[str, str], int],
    node_visits: Dict[str, int],
    walk_lengths: List[int],
    name: str,
    gamma: float = GAMMA,
    n_bootstrap: int = N_BOOTSTRAP,
    n_processes: int = N_PROCESSES,
    seed: int = RANDOM_SEED,
) -> Dict:
    """
    Compute metrics and bootstrap CIs for a simulated graph.

    Returns:
        Dictionary with point estimates and CIs
    """
    logger.major(f"\nComputing metrics for {name}...")
    logger.major(f"  Nodes: {len(node_visits)}, Edges: {len(edge_visits)}")

    # Compute point estimates
    # Note: Bayesian inference graphs are DAGs, so the standard validation formula
    # (which assumes ergodic graphs) doesn't apply. Disable validation.
    metrics = compute_probability_weighted_metrics(
        edge_visits=edge_visits,
        node_visits=node_visits,
        gamma=gamma,
        n_iterations=100,
        validate=False,
    )

    logger.major(f"  Convergence (log-log): {metrics['convergence_log_log']:.4f}")
    logger.major(f"  Locality (log-log): {metrics['locality_log_log']:.4f}")
    logger.major(f"  Convergence (log-linear): {metrics['convergence_log_linear']:.4f}")
    logger.major(f"  Locality (log-linear): {metrics['locality_log_linear']:.4f}")

    # Compute bootstrap CIs without validation
    logger.major(f"  Computing bootstrap CIs ({n_bootstrap} samples)...")
    ci_results = compute_bootstrap_ci_no_validate(
        edge_visits=edge_visits,
        node_visits=node_visits,
        n_walks=len(walk_lengths),
        walk_length_distribution=walk_lengths,
        gamma=gamma,
        n_iterations=100,
        n_bootstrap=n_bootstrap,
        n_processes=n_processes,
        confidence_level=0.90,
        seed=seed,
    )

    return {
        "name": name,
        "metrics": metrics,
        "ci_results": ci_results,
        "graph_stats": {
            "n_nodes": len(node_visits),
            "n_edges": len(edge_visits),
            "n_walks": len(walk_lengths),
            "walk_length": walk_lengths[0] if walk_lengths else 0,
        },
    }


def main():
    """Main entry point."""
    logger.major("=" * 60)
    logger.major("Bayesian Inference Simulation")
    logger.major("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # Simulate unimodal Bayesian
    logger.major("\n--- Unimodal Bayesian Inference ---")
    edge_visits_uni, node_visits_uni, walk_lengths_uni = simulate_unimodal_bayesian()
    results["unimodal_bayesian"] = compute_metrics_with_ci(
        edge_visits_uni,
        node_visits_uni,
        walk_lengths_uni,
        "Unimodal Bayesian",
    )

    # Simulate bimodal Bayesian
    logger.major("\n--- Bimodal Bayesian Inference ---")
    edge_visits_bi, node_visits_bi, walk_lengths_bi = simulate_bimodal_bayesian()
    results["bimodal_bayesian"] = compute_metrics_with_ci(
        edge_visits_bi,
        node_visits_bi,
        walk_lengths_bi,
        "Bimodal Bayesian",
    )

    # Save results
    output_file = OUTPUT_DIR / "bayesian_simulation_results.json"

    # Convert to JSON-serializable format
    json_results = {}
    for key, data in results.items():
        json_results[key] = {
            "name": data["name"],
            "graph_stats": data["graph_stats"],
            "metrics": {
                "convergence_log_log": data["metrics"]["convergence_log_log"],
                "locality_log_log": data["metrics"]["locality_log_log"],
                "convergence_log_linear": data["metrics"]["convergence_log_linear"],
                "locality_log_linear": data["metrics"]["locality_log_linear"],
            },
            "ci_90": {
                "convergence_log_log": data["ci_results"]["confidence_intervals"][
                    "convergence_log_log"
                ],
                "locality_log_log": data["ci_results"]["confidence_intervals"][
                    "locality_log_log"
                ],
                "convergence_log_linear": data["ci_results"]["confidence_intervals"][
                    "convergence_log_linear"
                ],
                "locality_log_linear": data["ci_results"]["confidence_intervals"][
                    "locality_log_linear"
                ],
            },
        }

    with open(output_file, "w") as f:
        json.dump(json_results, f, indent=2)

    logger.major(f"\nResults saved to: {output_file}")

    # Print summary
    logger.major("\n" + "=" * 60)
    logger.major("Summary")
    logger.major("=" * 60)

    for key, data in json_results.items():
        logger.major(f"\n{data['name']}:")
        logger.major(
            f"  Convergence (log-log): {data['metrics']['convergence_log_log']:.4f}"
        )
        conv_ci = data["ci_90"]["convergence_log_log"]
        logger.major(f"    90% CI: [{conv_ci['lower']:.4f}, {conv_ci['upper']:.4f}]")
        logger.major(f"  Locality (log-log): {data['metrics']['locality_log_log']:.4f}")
        loc_ci = data["ci_90"]["locality_log_log"]
        logger.major(f"    90% CI: [{loc_ci['lower']:.4f}, {loc_ci['upper']:.4f}]")

    return json_results


if __name__ == "__main__":
    main()
