"""
Bayesian Walk with Variance Scaling (α) and Ground-Truth Drift (γ_drift) — 3-DOF Test Case

This script extends the 1D Bayesian simulation with two mechanisms that create
path dependence beyond the standard conjugate update:

    σ²_{t+1} = α · σ²_post          (variance scaling)
    At step t=20 only:
      μ_truth = γ · μ_post + (1-γ) · μ_truth   (one-shot reality drift toward belief)

This gives a 3-dimensional parameter space:
  - r₀ = σ²_prior / σ²_obs  (starting variance ratio)
  - α  (variance scaling factor)
  - γ_drift (how much ground truth drifts toward belief at step 20)

Regimes:
  - α < 1: Overconfident — variance shrinks faster than Bayesian → path dependence
  - α = 1: Standard Bayesian (reproduces 1-DOF results when γ_drift=0)
  - γ_drift = 0: Fixed ground truth (standard)
  - γ_drift = 1: Truth instantly jumps to belief at step 20

Usage:
    python -m scripts.misc.simulate_bayesian_path_dependence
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

# Configuration (matching existing script)
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
N_WALKS = 256
WALK_LENGTH = 2048
GAMMA = 0.9999
RANDOM_SEED = 42

# Parameter grid
# Fix σ²_obs = 1. Let σ²_prior = r (so r = σ²_prior / σ²_obs).
R_VALUES = [1, 2, 4, 8, 16]
ALPHA_VALUES = [0.5, 0.95, 1.0]
DRIFT_VALUES = [0, 0.5, 1.0]
DRIFT_STEP = 20  # The single time step at which ground truth drifts


def round_to_zero(x: float) -> int:
    """Round toward zero (truncate)."""
    if x >= 0:
        return int(np.floor(x))
    else:
        return int(np.ceil(x))


def simulate_bayesian_walk_alpha(
    ground_truth_mean: float,
    walk_length: int,
    rng: np.random.Generator,
    prior_variance: float,
    error_variance: float,
    alpha: float,
    drift: float = 0.0,
) -> List[int]:
    """
    Simulate a Bayesian inference walk with variance scaling and one-shot truth drift.

    At each step t:
    1. Draw observation: x_t ~ N(ground_truth, σ²_obs)
    2. Standard Bayesian conjugate update:
       σ²_post = 1 / (1/σ²_t + 1/σ²_obs)
       μ_post = σ²_post · (μ_t/σ²_t + x_t/σ²_obs)
    3. Apply variance multiplier: σ²_{t+1} = α · σ²_post
    4. Keep mean: μ_{t+1} = μ_post
    5. At step DRIFT_STEP only:
       μ_truth = drift · μ_post + (1 - drift) · μ_truth
    6. Quantize: node = round_to_zero(μ_post / √σ²_prior * 20)

    Args:
        ground_truth_mean: The initial true mean being estimated
        walk_length: Number of observation steps
        rng: Random number generator
        prior_variance: Initial variance σ²_prior (also used for normalization)
        error_variance: Observation noise variance σ²_obs
        alpha: Variance multiplier applied after each update
        drift: One-shot ground truth drift toward belief at step DRIFT_STEP
               (0 = fixed, 1 = truth jumps to belief)

    Returns:
        List of quantized node IDs (1D)
    """
    walk = []
    current_mean = 0.0
    current_var = prior_variance
    error_std = np.sqrt(error_variance)
    prior_std = np.sqrt(prior_variance)
    mu_truth = ground_truth_mean

    # Floor to prevent underflow when α < 1 drives variance to zero.
    # When variance is this small, the agent is effectively frozen (no new
    # information gets through), which is the correct overconfident behavior.
    VAR_FLOOR = 1e-300

    for t in range(1, walk_length + 1):
        # Draw observation from true distribution
        sample = rng.normal(mu_truth, error_std)

        # Standard Bayesian conjugate update
        posterior_precision = 1.0 / current_var + 1.0 / error_variance
        posterior_var = 1.0 / posterior_precision
        posterior_mean = posterior_var * (
            current_mean / current_var + sample / error_variance
        )

        # Apply variance multiplier (the path dependence mechanism)
        current_var = max(alpha * posterior_var, VAR_FLOOR)
        current_mean = posterior_mean

        # One-shot ground truth drift at step DRIFT_STEP
        if t == DRIFT_STEP:
            mu_truth = drift * posterior_mean + (1.0 - drift) * mu_truth

        # Quantize (same normalization as existing code)
        mu_quantized = round_to_zero(posterior_mean / prior_std * 20)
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
        node_ids = [str(mu) for mu in walk]

        for node_id in node_ids:
            node_visits[node_id] = node_visits.get(node_id, 0) + 1

        for i in range(len(node_ids) - 1):
            edge = (node_ids[i], node_ids[i + 1])
            edge_visits[edge] = edge_visits.get(edge, 0) + 1

    return edge_visits, node_visits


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


def simulate_with_params(
    r: float,
    alpha: float,
    drift: float = 0.0,
    n_walks: int = N_WALKS,
    walk_length: int = WALK_LENGTH,
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int], List[int]]:
    """
    Simulate Bayesian walks with given (r, alpha, drift) parameters.

    Fixes σ²_obs = 1, σ²_prior = r.

    Args:
        r: Variance ratio r₀ = σ²_prior / σ²_obs (since σ²_obs=1, σ²_prior = r)
        alpha: Variance multiplier applied after each update
        drift: Ground truth drift toward belief
        n_walks: Number of walks to simulate
        walk_length: Length of each walk
        seed: Random seed

    Returns:
        (edge_visits, node_visits, walk_lengths)
    """
    prior_variance = r
    error_variance = 1.0
    rng = np.random.default_rng(seed)

    desc = f"Simulating (r={r}, α={alpha}, γ={drift})"
    walks = []
    for _ in tqdm(range(n_walks), desc=desc):
        walk = simulate_bayesian_walk_alpha(
            ground_truth_mean=0.0,
            walk_length=walk_length,
            rng=rng,
            prior_variance=prior_variance,
            error_variance=error_variance,
            alpha=alpha,
            drift=drift,
        )
        walks.append(walk)

    edge_visits, node_visits = walks_to_graph_1d(walks)
    walk_lengths = [len(w) for w in walks]

    return edge_visits, node_visits, walk_lengths


def main():
    """Main entry point: sweep (r, α, γ_drift) grid and compute metrics."""
    logger.major("=" * 60)
    logger.major("Bayesian Walk with Variance Scaling (α) and Drift (γ)")
    logger.major("3-DOF Parameter Space: r₀ × α × γ_drift")
    logger.major("=" * 60)
    logger.major(f"r values: {R_VALUES}")
    logger.major(f"α values: {ALPHA_VALUES}")
    logger.major(f"γ_drift values: {DRIFT_VALUES}")
    total = len(R_VALUES) * len(ALPHA_VALUES) * len(DRIFT_VALUES)
    logger.major(
        f"Grid size: {len(R_VALUES)} × {len(ALPHA_VALUES)} × {len(DRIFT_VALUES)} = "
        f"{total} points"
    )
    logger.major(f"Walk length: {WALK_LENGTH}, N walks: {N_WALKS}")
    logger.major("σ²_obs = 1 (fixed), σ²_prior = r")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for r in R_VALUES:
        for alpha in ALPHA_VALUES:
            for drift in DRIFT_VALUES:
                key = f"bayesian_r{r}_alpha{alpha}_drift{drift}"
                name = f"Bayesian (r={r}, α={alpha}, γ={drift})"

                logger.major(f"\n--- {name} ---")
                edge_visits, node_visits, walk_lengths = simulate_with_params(
                    r=float(r), alpha=alpha, drift=drift
                )

                result = compute_metrics_point_estimate(edge_visits, node_visits, name)
                result["r"] = float(r)
                result["prior_variance"] = float(r)
                result["error_variance"] = 1.0
                result["alpha"] = alpha
                result["drift"] = drift
                result["graph_stats"]["n_walks"] = N_WALKS
                result["graph_stats"]["walk_length"] = WALK_LENGTH

                # Sanity checks
                for metric_key in [
                    "convergence_log_log",
                    "locality_log_log",
                    "convergence_log_linear",
                    "locality_log_linear",
                ]:
                    val = result["metrics"][metric_key]
                    assert np.isfinite(val), (
                        f"Non-finite metric {metric_key}={val} "
                        f"for r={r}, α={alpha}, γ={drift}"
                    )

                results[key] = result

    # Convert to JSON-serializable format
    json_results = {}
    for key, data in results.items():
        json_results[key] = {
            "name": data["name"],
            "r": data["r"],
            "prior_variance": data["prior_variance"],
            "error_variance": data["error_variance"],
            "alpha": data["alpha"],
            "drift": data["drift"],
            "graph_stats": {
                "n_nodes": data["graph_stats"]["n_nodes"],
                "n_edges": data["graph_stats"]["n_edges"],
                "n_walks": data["graph_stats"]["n_walks"],
                "walk_length": data["graph_stats"]["walk_length"],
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

    # Save results
    output_file = OUTPUT_DIR / "bayesian_3dof_simulation_results.json"
    with open(output_file, "w") as f:
        json.dump(json_results, f, indent=2)
    logger.major(f"\nResults saved to: {output_file}")

    # Print summary table
    logger.major("\n" + "=" * 90)
    logger.major("Summary")
    logger.major("=" * 90)
    logger.major(
        f"{'r':>4} {'α':>5} {'γ':>5} | {'Conv(ll)':>10} {'Loc(ll)':>10} "
        f"{'Conv(llin)':>10} {'Loc(llin)':>10} | {'Nodes':>5} {'Edges':>5}"
    )
    logger.major("-" * 90)

    for key, data in json_results.items():
        m = data["metrics"]
        g = data["graph_stats"]
        logger.major(
            f"{data['r']:4.0f} {data['alpha']:5.2f} {data['drift']:5.2f} | "
            f"{m['convergence_log_log']:10.4f} {m['locality_log_log']:10.4f} "
            f"{m['convergence_log_linear']:10.4f} {m['locality_log_linear']:10.4f} | "
            f"{g['n_nodes']:5d} {g['n_edges']:5d}"
        )

    return json_results


def plot_drift_grid(json_results: Dict, output_dir: Path):
    """
    Create scatter plots in convergence-locality space.

    Layout: 1 row × 3 columns, one subplot per α value.
    Within each subplot: color by γ_drift (4 discrete colors), size by r (5 sizes).
    Annotate each point with (r, γ).
    Two figures: one for log-log, one for log-linear.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    logger.major("Creating 3-DOF drift grid plots...")

    # Color scheme for γ_drift (blue→red)
    drift_colors = {
        0: "#2166ac",
        0.5: "#ef8a62",
        1.0: "#b2182b",
    }

    # Size by r
    r_sizes = {1: 60, 2: 100, 4: 150, 8: 210, 16: 280}

    for metric_type, plot_suffix in [
        ("log_log", "loglog"),
        ("log_linear", "loglinear"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for ax_idx, alpha in enumerate(ALPHA_VALUES):
            ax = axes[ax_idx]

            for key, data in json_results.items():
                if data["alpha"] != alpha:
                    continue

                r = int(data["r"])
                drift = data["drift"]

                conv_key = f"convergence_{metric_type}"
                loc_key = f"locality_{metric_type}"
                conv = data["metrics"][conv_key]
                loc = data["metrics"][loc_key]

                ax.scatter(
                    conv,
                    loc,
                    c=drift_colors[drift],
                    s=r_sizes[r],
                    alpha=0.8,
                    edgecolor="white",
                    linewidth=1,
                    zorder=5,
                )

                # Annotate with (r, γ)
                ax.annotate(
                    f"({r},{drift})",
                    (conv, loc),
                    fontsize=5.5,
                    ha="center",
                    va="bottom",
                    xytext=(0, 5),
                    textcoords="offset points",
                )

            ax.set_xlabel(f"Convergence ({metric_type.replace('_', '-')})", fontsize=10)
            ax.set_ylabel(f"Locality ({metric_type.replace('_', '-')})", fontsize=10)
            ax.set_title(f"α = {alpha}", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3)

        # Legend for γ_drift (color) on first subplot
        color_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color,
                markersize=10,
                label=f"γ={val}",
            )
            for val, color in drift_colors.items()
        ]
        axes[0].legend(
            handles=color_handles,
            loc="best",
            title="γ_drift",
            fontsize=8,
            title_fontsize=9,
        )

        # Legend for r (size) on last subplot
        size_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="gray",
                markersize=np.sqrt(size / 5),
                label=f"r={val}",
            )
            for val, size in r_sizes.items()
        ]
        axes[-1].legend(
            handles=size_handles,
            loc="best",
            title="r (variance ratio)",
            fontsize=8,
            title_fontsize=9,
        )

        fig.suptitle(
            f"Bayesian 3-DOF: convergence vs locality ({metric_type.replace('_', '-')})",
            fontsize=13,
            y=1.02,
        )
        plt.tight_layout()

        for ext in ["png", "pdf"]:
            filepath = output_dir / f"bayesian_3dof_scatter_{plot_suffix}.{ext}"
            fig.savefig(filepath, dpi=150, bbox_inches="tight")
            logger.major(f"Saved: {filepath}")

        plt.close()


def plot_motif_bars(json_results: Dict, output_dir: Path):
    """
    Grouped bar chart of motif counts.

    Layout: 3 rows (α=0.5, 0.95, 1.0) × 3 columns (V, Λ, ◇).
    Within each subplot: groups by r, bars within group by γ_drift (4 bars, 4 colors).
    Y-axes shared within each column.
    """
    import matplotlib.pyplot as plt

    logger.major("Creating 3-DOF motif bar plot...")

    motifs = [
        ("v_count_raw", "V Count"),
        ("lambda_count_raw", "Λ Count"),
        ("diamond_count_raw", "◇ Count"),
    ]

    # Color scheme for γ_drift (blue→red)
    drift_colors = {
        0: "#2166ac",
        0.5: "#ef8a62",
        1.0: "#b2182b",
    }

    # Extract data: {alpha: {r: {drift: {metric_key: value}}}}
    data_by_params = {}
    for entry in json_results.values():
        a = entry["alpha"]
        r = int(entry["r"])
        d = entry["drift"]
        if a not in data_by_params:
            data_by_params[a] = {}
        if r not in data_by_params[a]:
            data_by_params[a][r] = {}
        data_by_params[a][r][d] = entry["metrics"]

    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True)

    n_groups = len(R_VALUES)
    n_bars = len(DRIFT_VALUES)
    bar_width = 0.22
    group_positions = np.arange(n_groups)

    for col_idx, (metric_key, metric_label) in enumerate(motifs):
        # Compute shared y-limit for this column
        all_vals = []
        for a in ALPHA_VALUES:
            for r in R_VALUES:
                for d in DRIFT_VALUES:
                    all_vals.append(data_by_params[a][r][d][metric_key])
        y_max = max(all_vals) * 1.15

        for row_idx, a in enumerate(ALPHA_VALUES):
            ax = axes[row_idx, col_idx]

            for bar_idx, d in enumerate(DRIFT_VALUES):
                vals = [data_by_params[a][r][d][metric_key] for r in R_VALUES]
                offset = (bar_idx - (n_bars - 1) / 2) * bar_width
                ax.bar(
                    group_positions + offset,
                    vals,
                    bar_width,
                    color=drift_colors[d],
                    edgecolor="white",
                    linewidth=0.5,
                    label=f"γ={d}" if row_idx == 0 and col_idx == 0 else None,
                )

            ax.set_ylim(0, y_max)
            ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

            if row_idx == len(ALPHA_VALUES) - 1:
                ax.set_xticks(group_positions)
                ax.set_xticklabels([f"r={r}" for r in R_VALUES], fontsize=9)
            if row_idx == 0:
                ax.set_title(metric_label, fontsize=11)

            # Row label on leftmost column
            if col_idx == 0:
                ax.set_ylabel(f"α = {a}", fontsize=11, fontweight="bold")

            ax.grid(axis="y", alpha=0.3)

    # Single legend from top-left subplot
    handles_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles_labels[0],
        handles_labels[1],
        loc="upper center",
        ncol=len(DRIFT_VALUES),
        fontsize=9,
        title="γ_drift",
        title_fontsize=10,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.suptitle(
        "Motif counts across (α, r, γ_drift)",
        fontsize=13,
        y=1.06,
    )
    plt.tight_layout()

    for ext in ["png", "pdf"]:
        filepath = output_dir / f"bayesian_3dof_motif_bars.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


def plot_variance_trajectories(output_dir: Path):
    """
    Visualize how σ²_t / σ²_obs evolves over time for different (r, α) combos.

    One panel per r value, lines colored by α.
    Variance trajectories are independent of γ_drift (only α matters).
    """
    import matplotlib.pyplot as plt

    logger.major("Creating variance trajectory plot...")

    n_steps = 200  # Show first 200 steps (enough to see convergence)

    fig, axes = plt.subplots(
        1, len(R_VALUES), figsize=(4 * len(R_VALUES), 4), sharey=True
    )

    alpha_colors = {
        0.5: "#2166ac",
        0.95: "#67a9cf",
        1.0: "#b2182b",
    }

    for ax_idx, r in enumerate(R_VALUES):
        ax = axes[ax_idx]

        for alpha in ALPHA_VALUES:
            # Compute variance trajectory analytically
            # r_{t+1} = α · r_t / (r_t + 1), with r_0 = σ²_prior / σ²_obs = r
            r_t = float(r)
            trajectory = [r_t]
            for _ in range(n_steps):
                r_t = alpha * r_t / (r_t + 1.0)
                trajectory.append(r_t)

            ax.plot(
                range(n_steps + 1),
                trajectory,
                color=alpha_colors[alpha],
                label=f"α={alpha}",
                linewidth=1.5,
                alpha=0.8,
            )

        ax.set_xlabel("Step t")
        if ax_idx == 0:
            ax.set_ylabel("r_t = σ²_t / σ²_obs")
        ax.set_title(f"r₀ = {r}")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    # Single legend
    axes[-1].legend(fontsize=7, loc="best")

    fig.suptitle(
        "Variance ratio trajectories: r_{t+1} = α · r_t / (r_t + 1)",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()

    for ext in ["png", "pdf"]:
        filepath = output_dir / f"bayesian_3dof_variance_trajectories.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


if __name__ == "__main__":
    results = main()
    plot_drift_grid(results, OUTPUT_DIR)
    plot_motif_bars(results, OUTPUT_DIR)
    plot_variance_trajectories(OUTPUT_DIR)
