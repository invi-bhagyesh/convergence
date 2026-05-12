"""
Bayesian Inference Simulation (1D Nodes) for Convergence-Locality Analysis

This script simulates Bayesian inference processes using only the quantized
posterior mean as the node identifier (no precision/time step component).

Simulations with different (prior_variance, error_variance) parameters:
- (1, 1): Standard Bayesian inference
- (10, 1): Diffuse prior, standard errors
- (1, 10): Tight prior, large errors
- (10, 10): Diffuse prior, large errors

Each walk is a sequence of samples from N(ground_truth, error_std).
Each step's posterior mean is mapped to node: round_to_zero(mu * 20)

Usage:
    python -m scripts.misc.simulate_bayesian_inference_1d
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

import utils.path_utils  # noqa: F401
from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from utils.io_utils import logger

# Configuration
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
N_WALKS = 256  # Match the number of trajectories in the pipeline
WALK_LENGTH = 2048  # At least 2048 time steps per trajectory
GAMMA = 0.9999
RANDOM_SEED = 42

# Variance configurations: (prior_variance, error_variance)
# Full grid: [1, 2, 4, 8, 16] x [1, 2, 4, 8, 16] = 25 combinations
VARIANCE_VALUES = [1, 2, 4, 8, 16]
VARIANCE_CONFIGS = [
    (float(p), float(e)) for p in VARIANCE_VALUES for e in VARIANCE_VALUES
]


def round_to_zero(x: float) -> int:
    """Round toward zero (truncate)."""
    if x >= 0:
        return int(np.floor(x))
    else:
        return int(np.ceil(x))


def simulate_bayesian_walk_1d(
    ground_truth_mean: float,
    walk_length: int,
    rng: np.random.Generator,
    prior_variance: float = 1.0,
    error_variance: float = 1.0,
) -> List[int]:
    """
    Simulate a Bayesian inference walk with 1D node representation.

    Bayesian update for normal-normal conjugate model:
    - Prior: N(prior_mean=0, prior_variance)
    - Likelihood: x_i | mu ~ N(mu, error_variance)
    - Posterior after n observations with sum S:
        precision_posterior = 1/prior_variance + n/error_variance
        variance_posterior = 1/precision_posterior
        mean_posterior = variance_posterior * (0/prior_variance + S/error_variance)
                       = (S/error_variance) / (1/prior_variance + n/error_variance)

    Each step:
    - Draw sample from N(ground_truth_mean, error_std)
    - Update posterior using conjugate formula
    - Map to node: round_to_zero(mu * 20) - just the quantized mean

    Args:
        ground_truth_mean: The true mean being estimated
        walk_length: Number of samples to draw
        rng: Random number generator
        prior_variance: Variance of the prior distribution
        error_variance: Variance of the observation noise

    Returns:
        List of mu_quantized values representing the walk (1D nodes)
    """
    walk = []
    running_sum = 0.0
    error_std = np.sqrt(error_variance)

    for n in range(1, walk_length + 1):
        # Draw sample from true distribution
        sample = rng.normal(ground_truth_mean, error_std)
        running_sum += sample

        # Posterior using conjugate normal-normal update
        # Prior precision + data precision
        precision_posterior = 1.0 / prior_variance + n / error_variance
        # Posterior mean: weighted combination of prior mean (0) and data mean
        posterior_mean = (running_sum / error_variance) / precision_posterior

        # Quantize: normalize by prior_std, then scale by 20
        mu_quantized = round_to_zero(posterior_mean / (prior_variance ** 0.5) * 20)

        walk.append(mu_quantized)

    return walk


def walks_to_graph_1d(
    walks: List[List[int]],
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    Convert 1D walks to edge_visits and node_visits dictionaries.

    Args:
        walks: List of walks, each walk is list of mu_quantized integers

    Returns:
        (edge_visits, node_visits) dictionaries
    """
    edge_visits = {}
    node_visits = {}

    for walk in walks:
        # Convert to string node IDs for consistency with existing code
        node_ids = [str(mu) for mu in walk]

        # Count node visits
        for node_id in node_ids:
            node_visits[node_id] = node_visits.get(node_id, 0) + 1

        # Count edge visits
        for i in range(len(node_ids) - 1):
            edge = (node_ids[i], node_ids[i + 1])
            edge_visits[edge] = edge_visits.get(edge, 0) + 1

    return edge_visits, node_visits


def simulate_bayesian_with_variances(
    prior_variance: float,
    error_variance: float,
    n_walks: int = N_WALKS,
    walk_length: int = WALK_LENGTH,
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int], List[int]]:
    """
    Simulate Bayesian inference with specified variance parameters.
    Ground truth mean = 0 for all walks.

    Args:
        prior_variance: Variance of the prior distribution
        error_variance: Variance of the observation noise
        n_walks: Number of walks to simulate
        walk_length: Length of each walk
        seed: Random seed

    Returns:
        (edge_visits, node_visits, walk_lengths)
    """
    rng = np.random.default_rng(seed)

    desc = f"Simulating Bayesian (prior_var={prior_variance}, error_var={error_variance})"
    walks = []
    for _ in tqdm(range(n_walks), desc=desc):
        walk = simulate_bayesian_walk_1d(
            ground_truth_mean=0.0,
            walk_length=walk_length,
            rng=rng,
            prior_variance=prior_variance,
            error_variance=error_variance,
        )
        walks.append(walk)

    edge_visits, node_visits = walks_to_graph_1d(walks)
    walk_lengths = [len(w) for w in walks]

    return edge_visits, node_visits, walk_lengths


def compute_metrics_point_estimate(
    edge_visits: Dict[Tuple[str, str], int],
    node_visits: Dict[str, int],
    name: str,
    gamma: float = GAMMA,
) -> Dict:
    """
    Compute metrics point estimates (no bootstrap) for a simulated graph.

    Returns:
        Dictionary with point estimates
    """
    logger.major(f"\nComputing metrics for {name}...")
    logger.major(f"  Nodes: {len(node_visits)}, Edges: {len(edge_visits)}")

    # Compute point estimates
    # Note: Bayesian inference graphs may have cycles now (1D representation),
    # so validation might work, but we disable it for consistency.
    metrics = compute_probability_weighted_metrics(
        edge_visits=edge_visits,
        node_visits=node_visits,
        gamma=gamma,
        n_iterations=20000,
        validate=False,
    )

    logger.major(f"  Convergence (log-log): {metrics['convergence_log_log']:.4f}")
    logger.major(f"  Locality (log-log): {metrics['locality_log_log']:.4f}")
    logger.major(f"  Convergence (log-linear): {metrics['convergence_log_linear']:.4f}")
    logger.major(f"  Locality (log-linear): {metrics['locality_log_linear']:.4f}")

    return {
        "name": name,
        "metrics": metrics,
        "graph_stats": {
            "n_nodes": len(node_visits),
            "n_edges": len(edge_visits),
        },
    }


def main():
    """Main entry point."""
    logger.major("=" * 60)
    logger.major("Bayesian Inference Simulation (1D Nodes)")
    logger.major("=" * 60)
    logger.major("Node representation: round_to_zero(20 * posterior_mean)")
    logger.major(f"Walk length: {WALK_LENGTH} steps")
    logger.major("No bootstrap")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # Simulate all variance configurations
    for prior_var, error_var in VARIANCE_CONFIGS:
        key = f"bayesian_prior{int(prior_var)}_error{int(error_var)}"
        name = f"Bayesian (σ²_prior={int(prior_var)}, σ²_error={int(error_var)})"

        logger.major(f"\n--- {name} ---")
        edge_visits, node_visits, walk_lengths = simulate_bayesian_with_variances(
            prior_variance=prior_var,
            error_variance=error_var,
        )
        results[key] = compute_metrics_point_estimate(
            edge_visits,
            node_visits,
            name,
        )
        results[key]["n_walks"] = len(walk_lengths)
        results[key]["walk_length"] = walk_lengths[0]
        results[key]["prior_variance"] = prior_var
        results[key]["error_variance"] = error_var

    # Save results
    output_file = OUTPUT_DIR / "bayesian_simulation_results_1d.json"

    # Convert to JSON-serializable format
    json_results = {}
    for key, data in results.items():
        json_results[key] = {
            "name": data["name"],
            "prior_variance": data["prior_variance"],
            "error_variance": data["error_variance"],
            "graph_stats": {
                "n_nodes": data["graph_stats"]["n_nodes"],
                "n_edges": data["graph_stats"]["n_edges"],
                "n_walks": data["n_walks"],
                "walk_length": data["walk_length"],
            },
            "metrics": {
                "convergence_log_log": data["metrics"]["convergence_log_log"],
                "locality_log_log": data["metrics"]["locality_log_log"],
                "convergence_log_linear": data["metrics"]["convergence_log_linear"],
                "locality_log_linear": data["metrics"]["locality_log_linear"],
                "diamond_count_raw": data["metrics"]["diamond_count_raw"],
                "v_count_raw": data["metrics"]["v_count_raw"],
                "lambda_count_raw": data["metrics"]["lambda_count_raw"],
            },
        }

    with open(output_file, "w") as f:
        json.dump(json_results, f, indent=2)

    logger.major(f"\nResults saved to: {output_file}")

    # Print summary
    logger.major("\n" + "=" * 60)
    logger.major("Summary (1D Nodes - No Bootstrap)")
    logger.major("=" * 60)

    for key, data in json_results.items():
        logger.major(f"\n{data['name']}:")
        logger.major(f"  Graph: {data['graph_stats']['n_nodes']} nodes, "
                     f"{data['graph_stats']['n_edges']} edges")
        logger.major(
            f"  Convergence (log-log): {data['metrics']['convergence_log_log']:.4f}"
        )
        logger.major(f"  Locality (log-log): {data['metrics']['locality_log_log']:.4f}")
        logger.major(
            f"  Convergence (log-linear): {data['metrics']['convergence_log_linear']:.4f}"
        )
        logger.major(
            f"  Locality (log-linear): {data['metrics']['locality_log_linear']:.4f}"
        )

    return json_results


def plot_bayesian_grid(json_results: Dict, output_dir: Path):
    """
    Create a plot showing only Bayesian inference data points
    with 25 parameter pairs colored by prior_variance and sized by error_variance.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    logger.major("Creating Bayesian parameter grid plot...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Color by prior_variance, marker size by error_variance
    prior_colors = {1: "purple", 2: "blue", 4: "green", 8: "orange", 16: "red"}
    error_sizes = {1: 50, 2: 100, 4: 150, 8: 200, 16: 250}

    for metric_type, ax in zip(["log_log", "log_linear"], axes):
        for key, data in json_results.items():
            prior_var = int(data["prior_variance"])
            error_var = int(data["error_variance"])

            if metric_type == "log_log":
                conv = data["metrics"]["convergence_log_log"]
                loc = data["metrics"]["locality_log_log"]
            else:
                conv = data["metrics"]["convergence_log_linear"]
                loc = data["metrics"]["locality_log_linear"]

            ax.scatter(
                conv,
                loc,
                c=prior_colors[prior_var],
                s=error_sizes[error_var],
                alpha=0.7,
                edgecolor="white",
                linewidth=1,
            )

            # Add text label
            ax.annotate(
                f"({prior_var},{error_var})",
                (conv, loc),
                fontsize=6,
                ha="center",
                va="bottom",
                xytext=(0, 5),
                textcoords="offset points",
            )

        ax.set_xlabel(f"Convergence ({metric_type.replace('_', '-')})")
        ax.set_ylabel(f"Locality ({metric_type.replace('_', '-')})")
        ax.set_title(f"Bayesian Inference: {metric_type.replace('_', '-')} metrics")
        ax.grid(True, alpha=0.3)

    # Create legend for prior variance (color)
    from matplotlib.lines import Line2D

    color_handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=color,
            markersize=10, label=f"σ²_prior={val}"
        )
        for val, color in prior_colors.items()
    ]

    # Create legend for error variance (size)
    size_handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="gray",
            markersize=np.sqrt(size / 5), label=f"σ²_error={val}"
        )
        for val, size in error_sizes.items()
    ]

    # Add legends
    axes[0].legend(
        handles=color_handles, loc="upper left", title="Prior Variance", fontsize=8
    )
    axes[1].legend(
        handles=size_handles, loc="upper left", title="Error Variance", fontsize=8
    )

    plt.tight_layout()

    # Save
    for ext in ["png", "pdf"]:
        filepath = output_dir / f"bayesian_parameter_grid.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


def plot_bayesian_3d_motifs(json_results: Dict, output_dir: Path):
    """
    Create a 3D plot showing the three motif counts as dimensions.
    X: diamond_count, Y: v_count, Z: lambda_count
    Points colored by prior_variance and sized by error_variance.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import numpy as np

    logger.major("Creating 3D motif count plot...")

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Color by prior_variance, marker size by error_variance
    prior_colors = {1: "purple", 2: "blue", 4: "green", 8: "orange", 16: "red"}
    error_sizes = {1: 50, 2: 100, 4: 150, 8: 200, 16: 250}

    # Collect data for plotting
    diamonds = []
    vs = []
    lambdas = []
    colors = []
    sizes = []
    labels = []

    for key, data in json_results.items():
        prior_var = int(data["prior_variance"])
        error_var = int(data["error_variance"])

        diamond = data["metrics"]["diamond_count_raw"]
        v = data["metrics"]["v_count_raw"]
        lam = data["metrics"]["lambda_count_raw"]

        diamonds.append(diamond)
        vs.append(v)
        lambdas.append(lam)
        colors.append(prior_colors[prior_var])
        sizes.append(error_sizes[error_var])
        labels.append(f"({prior_var},{error_var})")

    # Convert to numpy arrays for easier manipulation
    diamonds = np.array(diamonds)
    vs = np.array(vs)
    lambdas = np.array(lambdas)

    # Get axis limits for projections
    x_min, x_max = diamonds.min(), diamonds.max()
    y_min, y_max = vs.min(), vs.max()
    z_min, z_max = lambdas.min(), lambdas.max()

    # Add some padding to limits
    x_pad = (x_max - x_min) * 0.05
    y_pad = (y_max - y_min) * 0.05
    z_pad = (z_max - z_min) * 0.05

    # Plot projections on each plane (with reduced alpha)
    proj_alpha = 0.3
    proj_size_factor = 0.5

    # XY plane projection (at z_min)
    ax.scatter(
        diamonds,
        vs,
        [z_min - z_pad] * len(diamonds),
        c=colors,
        s=[s * proj_size_factor for s in sizes],
        alpha=proj_alpha,
        edgecolor="none",
        marker="o",
    )

    # XZ plane projection (at y_max)
    ax.scatter(
        diamonds,
        [y_max + y_pad] * len(diamonds),
        lambdas,
        c=colors,
        s=[s * proj_size_factor for s in sizes],
        alpha=proj_alpha,
        edgecolor="none",
        marker="o",
    )

    # YZ plane projection (at x_min)
    ax.scatter(
        [x_min - x_pad] * len(diamonds),
        vs,
        lambdas,
        c=colors,
        s=[s * proj_size_factor for s in sizes],
        alpha=proj_alpha,
        edgecolor="none",
        marker="o",
    )

    # Plot main scatter (on top)
    ax.scatter(
        diamonds,
        vs,
        lambdas,
        c=colors,
        s=sizes,
        alpha=0.8,
        edgecolor="white",
        linewidth=1,
        zorder=10,
    )

    # Add text labels
    for i, label in enumerate(labels):
        ax.text(
            diamonds[i],
            vs[i],
            lambdas[i],
            label,
            fontsize=6,
            ha="center",
            va="bottom",
        )

    # Set axis limits to include projections
    ax.set_xlim(x_min - x_pad * 2, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad * 2)
    ax.set_zlim(z_min - z_pad * 2, z_max + z_pad)

    ax.set_xlabel("Diamond Count (raw)")
    ax.set_ylabel("V Count (raw)")
    ax.set_zlabel("Lambda Count (raw)")
    ax.set_title("Bayesian Inference: 3D Motif Counts")

    # Create legend for prior variance (color)
    from matplotlib.lines import Line2D

    color_handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=color,
            markersize=10, label=f"σ²_prior={val}"
        )
        for val, color in prior_colors.items()
    ]

    # Create legend for error variance (size)
    size_handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="gray",
            markersize=np.sqrt(size / 5), label=f"σ²_error={val}"
        )
        for val, size in error_sizes.items()
    ]

    # Add combined legend
    ax.legend(
        handles=color_handles + size_handles,
        loc="upper left",
        fontsize=8,
        title="Parameters",
    )

    plt.tight_layout()

    # Save
    for ext in ["png", "pdf"]:
        filepath = output_dir / f"bayesian_3d_motifs.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


if __name__ == "__main__":
    results = main()
    plot_bayesian_grid(results, OUTPUT_DIR)
    plot_bayesian_3d_motifs(results, OUTPUT_DIR)
