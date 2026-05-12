"""
Convergence-Locality Visualization Script

This script creates visualizations for convergence vs locality metrics
across different reasoning models.

Visualizations:
1. Per-model scatter + density plot (one point per question)
2. Per-model scatter + density with bootstrap samples
3. Overlay of three models' density contours

Usage:
    python -m scripts.misc.visualize_convergence_locality
"""

import json
import multiprocessing as mp
import re
import sys
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from tqdm import tqdm

import utils.path_utils  # noqa: F401
from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from utils.io_utils import logger

# Configuration
RUNS_DIR = Path("data/runs")
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
PATTERN = "single-question-*-reasoning-only-hmath-*"

# Model name mapping for display
MODEL_DISPLAY_NAMES = {
    "deepseek-r1": "DeepSeek R1",
    "kimi-k2-thinking": "Kimi K2",
    "qwen-3-235b-a22b-thinking": "Qwen 3 235B",
    "nemotron-3-nano": "Nemotron 3 Nano",
    "step-3.5-flash": "Step 3.5 Flash",
    "glm-5": "GLM-5",
    "minimax-m2": "MiniMax M2",
    "qwen3-30b-a3b-thinking": "Qwen 3 30B",
}

# Colors for each model
MODEL_COLORS = {
    "deepseek-r1": "#1f77b4",  # Blue
    "kimi-k2-thinking": "#ff7f0e",  # Orange
    "qwen-3-235b-a22b-thinking": "#2ca02c",  # Green
    "nemotron-3-nano": "#d62728",  # Red
    "step-3.5-flash": "#9467bd",  # Purple
    "glm-5": "#8c564b",  # Brown
    "minimax-m2": "#e377c2",  # Pink
    "qwen3-30b-a3b-thinking": "#17becf",  # Cyan
}


def extract_model_name(run_dir: str) -> str:
    """Extract model name from run directory name."""
    # Pattern: single-question-{model}-reasoning-only-[hmath-]Q{idx}-{timestamp}
    match = re.match(
        r"single-question-(.+)-reasoning-only-(?:hmath-)?Q\d+-\d+", run_dir
    )
    if match:
        return match.group(1)
    return "unknown"


def load_all_runs() -> Dict[str, List[Dict]]:
    """Load all runs matching the pattern, grouped by model."""
    runs_by_model = {}

    summary_files = sorted(glob(str(RUNS_DIR / PATTERN / "summary.json")))
    logger.major(f"Found {len(summary_files)} runs matching pattern")

    for summary_file in tqdm(summary_files, desc="Loading runs"):
        run_dir = Path(summary_file).parent.name
        model_name = extract_model_name(run_dir)

        with open(summary_file, "r") as f:
            summary = json.load(f)

        # Load graph data for bootstrap
        graph_file = Path(summary_file).parent / "reasoning_graph.json"
        if graph_file.exists():
            with open(graph_file, "r") as f:
                graph_data = json.load(f)
        else:
            graph_data = None

        # Extract CI data
        bootstrap_ci = summary.get("bootstrap_ci_90", {})
        conv_ci = bootstrap_ci.get("convergence_log_log", {})
        loc_ci = bootstrap_ci.get("locality_log_log", {})

        run_data = {
            "run_dir": run_dir,
            "summary": summary,
            "graph_data": graph_data,
            "convergence_log_log": summary["metrics"]["convergence_log_log"],
            "locality_log_log": summary["metrics"]["locality_log_log"],
            # CI data
            "convergence_ci": conv_ci.get("ci", [None, None]),
            "locality_ci": loc_ci.get("ci", [None, None]),
        }

        if model_name not in runs_by_model:
            runs_by_model[model_name] = []
        runs_by_model[model_name].append(run_data)

    for model, runs in runs_by_model.items():
        logger.major(f"  {model}: {len(runs)} runs")

    return runs_by_model


# =============================================================================
# Bootstrap sampling functions (adapted from bootstrap_ci.py)
# =============================================================================


def sample_random_walk(
    start_node: str,
    transition_probs: Dict[str, Dict[str, float]],
    length: int,
    rng: np.random.Generator,
) -> List[str]:
    """Sample a random walk from the graph."""
    walk = [start_node]
    current = start_node

    for _ in range(length - 1):
        if current not in transition_probs or not transition_probs[current]:
            break  # Dead end

        next_nodes = list(transition_probs[current].keys())
        probs = list(transition_probs[current].values())
        probs = np.array(probs)
        probs = probs / probs.sum()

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
    """Generate a bootstrap sample by sampling random walks."""
    rng = np.random.default_rng(seed)

    # Build transition probability matrix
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

    # Sample starting nodes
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

        for node in walk:
            bootstrap_node_visits[node] = bootstrap_node_visits.get(node, 0) + 1

        for i in range(len(walk) - 1):
            edge = (walk[i], walk[i + 1])
            bootstrap_edge_visits[edge] = bootstrap_edge_visits.get(edge, 0) + 1

    return bootstrap_edge_visits, bootstrap_node_visits


def _bootstrap_worker(args):
    """Worker function for parallel bootstrap computation."""
    edge_visits, node_visits, n_walks, walk_lengths, gamma, n_iterations, seed = args

    try:
        boot_edge_visits, boot_node_visits = bootstrap_sample_from_graph(
            edge_visits, node_visits, n_walks, walk_lengths, seed
        )

        metrics = compute_probability_weighted_metrics(
            boot_edge_visits,
            boot_node_visits,
            gamma=gamma,
            n_iterations=n_iterations,
            validate=False,
        )

        return {
            "convergence_log_log": metrics["convergence_log_log"],
            "locality_log_log": metrics["locality_log_log"],
            "convergence_log_linear": metrics["convergence_log_linear"],
            "locality_log_linear": metrics["locality_log_linear"],
        }

    except Exception as e:
        logger.minor(f"Bootstrap sample {seed} failed: {e}")
        return None


def generate_bootstrap_samples(
    graph_data: Dict,
    n_bootstrap: int = 100,
    gamma: float = 0.985,
    n_processes: int = 8,
) -> List[Dict]:
    """Generate bootstrap samples for a single run."""
    # Parse graph data
    node_visits = {node["id"]: node["visits"] for node in graph_data["nodes"]}
    edge_visits = {
        (edge["source"], edge["target"]): edge["weight"] for edge in graph_data["edges"]
    }

    n_walks = graph_data["metadata"]["n_traces"]
    n_steps = graph_data["metadata"]["n_steps"]
    avg_walk_length = n_steps // n_walks

    # Create walk length distribution (approximate)
    walk_lengths = [avg_walk_length] * n_walks

    # Prepare tasks
    rng = np.random.default_rng(42)
    tasks = []
    for boot_idx in range(n_bootstrap):
        boot_walk_lengths = rng.choice(
            walk_lengths, size=n_walks, replace=True
        ).tolist()
        boot_seed = int(rng.integers(0, 2**31))
        tasks.append(
            (
                edge_visits,
                node_visits,
                n_walks,
                boot_walk_lengths,
                gamma,
                100,
                boot_seed,
            )
        )

    # Run in parallel
    results = []
    with mp.Pool(processes=n_processes) as pool:
        for result in pool.imap_unordered(_bootstrap_worker, tasks):
            if result is not None:
                results.append(result)

    return results


def save_figure(fig, output_dir: Path, basename: str):
    """Save figure in both PNG and PDF formats."""
    png_file = output_dir / f"{basename}.png"
    pdf_file = output_dir / f"{basename}.pdf"
    fig.savefig(png_file, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_file, bbox_inches="tight")
    logger.major(f"Saved: {png_file}")
    logger.major(f"Saved: {pdf_file}")


def draw_ci_crosses(ax, runs: List[Dict], color: str, alpha: float = 0.5):
    """Draw point estimates with CI error bars as crosses."""
    for run in runs:
        conv = run["convergence_log_log"]
        loc = run["locality_log_log"]
        conv_ci = run["convergence_ci"]
        loc_ci = run["locality_ci"]

        # Only draw if we have valid CI data
        if conv_ci[0] is not None and conv_ci[1] is not None:
            # Horizontal error bar (convergence CI)
            ax.hlines(
                loc, conv_ci[0], conv_ci[1], colors=color, alpha=alpha, linewidth=1
            )
        if loc_ci[0] is not None and loc_ci[1] is not None:
            # Vertical error bar (locality CI)
            ax.vlines(
                conv, loc_ci[0], loc_ci[1], colors=color, alpha=alpha, linewidth=1
            )


# =============================================================================
# Visualization functions
# =============================================================================


def plot_per_model_scatter_density(
    runs_by_model: Dict[str, List[Dict]], output_dir: Path
):
    """Plot 1: Per-model scatter + density (one point per question)."""
    logger.major("Creating per-model scatter + density plots...")

    n_models = len(runs_by_model)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    for ax, (model_name, runs) in zip(axes, runs_by_model.items()):
        convergence = [r["convergence_log_log"] for r in runs]
        locality = [r["locality_log_log"] for r in runs]

        color = MODEL_COLORS.get(model_name, "gray")
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        # Draw CI crosses first (behind points)
        draw_ci_crosses(ax, runs, color, alpha=0.4)

        # Scatter plot (point estimates)
        ax.scatter(convergence, locality, alpha=0.7, color=color, s=50, zorder=5)

        # KDE contours (if enough points)
        if len(convergence) >= 5:
            try:
                sns.kdeplot(
                    x=convergence,
                    y=locality,
                    ax=ax,
                    color=color,
                    levels=5,
                    fill=False,
                    linewidths=0.8,
                    bw_adjust=1.5,
                )
            except Exception as e:
                logger.minor(f"KDE failed for {model_name}: {e}")

        ax.set_xlabel("Convergence (log-log)")
        ax.set_ylabel("Locality (log-log)")
        ax.set_title(f"{display_name}\n({len(runs)} questions)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, output_dir, "plot1_per_model_question_scatter_density")
    plt.close()


def plot_per_model_bootstrap_scatter_density(
    runs_by_model: Dict[str, List[Dict]],
    output_dir: Path,
    n_bootstrap_per_question: int = 100,
):
    """Plot 2: Per-model scatter + density with bootstrap samples."""
    logger.major("Creating per-model bootstrap scatter + density plots...")

    n_models = len(runs_by_model)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    # Collect bootstrap samples for plot 3 and CI validation
    all_bootstrap_by_model = {}
    # Track per-question bootstrap samples for CI validation
    bootstrap_per_question = {}

    for ax, (model_name, runs) in zip(axes, runs_by_model.items()):
        color = MODEL_COLORS.get(model_name, "gray")
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        all_convergence = []
        all_locality = []
        all_convergence_log_linear = []
        all_locality_log_linear = []
        bootstrap_per_question[model_name] = []

        # Generate bootstrap samples for each question
        logger.major(f"Generating bootstrap samples for {model_name}...")
        for run in tqdm(runs, desc=f"Bootstrap {model_name}", file=sys.stdout):
            if run["graph_data"] is None:
                logger.minor(f"Skipping {run['run_dir']}: no graph data")
                bootstrap_per_question[model_name].append(
                    {
                        "run": run,
                        "samples": [],
                    }
                )
                continue

            bootstrap_samples = generate_bootstrap_samples(
                run["graph_data"],
                n_bootstrap=n_bootstrap_per_question,
                n_processes=8,
            )

            # Store per-question for CI validation
            bootstrap_per_question[model_name].append(
                {
                    "run": run,
                    "samples": bootstrap_samples,
                }
            )

            for sample in bootstrap_samples:
                all_convergence.append(sample["convergence_log_log"])
                all_locality.append(sample["locality_log_log"])
                all_convergence_log_linear.append(
                    sample.get("convergence_log_linear", sample["convergence_log_log"])
                )
                all_locality_log_linear.append(
                    sample.get("locality_log_linear", sample["locality_log_log"])
                )

        logger.major(f"{model_name}: {len(all_convergence)} bootstrap samples")

        # Store for plot 3 (both log-log and log-linear metrics)
        all_bootstrap_by_model[model_name] = {
            "convergence": all_convergence,
            "locality": all_locality,
            "convergence_log_linear": all_convergence_log_linear,
            "locality_log_linear": all_locality_log_linear,
        }

        # Draw CI crosses first (behind everything)
        draw_ci_crosses(ax, runs, color, alpha=0.6)

        # Scatter plot (with low alpha due to many points)
        ax.scatter(
            all_convergence, all_locality, alpha=0.1, color=color, s=10, rasterized=True
        )

        # KDE contours
        if len(all_convergence) >= 10:
            try:
                sns.kdeplot(
                    x=all_convergence,
                    y=all_locality,
                    ax=ax,
                    color=color,
                    levels=5,
                    fill=False,
                    linewidths=0.8,
                    bw_adjust=1.5,
                )
            except Exception as e:
                logger.minor(f"KDE failed for {model_name}: {e}")

        ax.set_xlabel("Convergence (log-log)")
        ax.set_ylabel("Locality (log-log)")
        ax.set_title(f"{display_name}\n({len(all_convergence)} bootstrap samples)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, output_dir, "plot2_per_model_bootstrap_scatter_density")
    plt.close()

    return all_bootstrap_by_model, bootstrap_per_question


def plot_overlaid_density_contours(
    runs_by_model: Dict[str, List[Dict]],
    bootstrap_by_model: Dict[str, Dict],
    output_dir: Path,
):
    """Plot 3: Overlay of three models' density contours."""
    logger.major("Creating overlaid density contour plot...")

    fig, ax = plt.subplots(figsize=(8, 6))

    legend_handles = []
    for model_name, data in bootstrap_by_model.items():
        convergence = data["convergence"]
        locality = data["locality"]
        color = MODEL_COLORS.get(model_name, "gray")
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        if len(convergence) >= 10:
            try:
                sns.kdeplot(
                    x=convergence,
                    y=locality,
                    ax=ax,
                    color=color,
                    levels=5,
                    fill=False,
                    linewidths=0.8,
                    bw_adjust=3.0,
                )
                legend_handles.append(
                    Line2D([0], [0], color=color, linewidth=1.5, label=display_name)
                )
            except Exception as e:
                logger.minor(f"KDE failed for {model_name}: {e}")

    # Draw CI crosses for all models
    for model_name, runs in runs_by_model.items():
        color = MODEL_COLORS.get(model_name, "gray")
        draw_ci_crosses(ax, runs, color, alpha=0.3)

    ax.set_xlabel("Convergence (log-log)")
    ax.set_ylabel("Locality (log-log)")
    ax.set_title("Convergence vs Locality: Model Comparison")
    ax.legend(handles=legend_handles)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, output_dir, "plot3_overlaid_density_contours")
    plt.close()


def plot_overlaid_density_contours_with_references(
    runs_by_model: Dict[str, List[Dict]],
    bootstrap_by_model: Dict[str, Dict],
    output_dir: Path,
    metric_type: str = "log_log",  # "log_log" or "log_linear"
):
    """
    Plot 3 enhanced: Overlay of three models' density contours with:
    - Marginal density plots along edges
    - Model mean crosses with CIs (cross-question normalized)
    """
    logger.major(
        f"Creating overlaid density contour plot with references ({metric_type})..."
    )

    # Filter out "unknown" models
    filtered_runs_by_model = {}
    filtered_bootstrap_by_model = {}

    for model_name in runs_by_model.keys():
        if model_name == "unknown":
            continue

        if runs_by_model[model_name]:
            filtered_runs_by_model[model_name] = runs_by_model[model_name]

        if model_name in bootstrap_by_model:
            filtered_bootstrap_by_model[model_name] = bootstrap_by_model[model_name]

    # Use filtered data
    runs_by_model = filtered_runs_by_model
    bootstrap_by_model = filtered_bootstrap_by_model

    # Report all runs used
    logger.major("Runs used in plot:")
    for model_name, runs in runs_by_model.items():
        logger.major(f"  {model_name}: {len(runs)} runs")
        for run in runs:
            logger.minor(f"    - {run['run_dir']}")

    # Set up figure with marginals using GridSpec
    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[4, 1],
        height_ratios=[1, 4],
        wspace=0.05,
        hspace=0.05,
    )

    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    # Hide tick labels on marginal axes
    ax_top.tick_params(labelbottom=False)
    ax_right.tick_params(labelleft=False)

    legend_handles = []

    # Collect all data for axis limits
    all_conv = []
    all_loc = []

    # Plot density contours and marginals for each model
    for model_name, data in bootstrap_by_model.items():
        if metric_type == "log_log":
            convergence = data["convergence"]
            locality = data["locality"]
        else:
            # Need to access log_linear metrics from bootstrap samples
            # These are stored during bootstrap generation
            convergence = data.get("convergence_log_linear", data["convergence"])
            locality = data.get("locality_log_linear", data["locality"])

        color = MODEL_COLORS.get(model_name, "gray")
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        all_conv.extend(convergence)
        all_loc.extend(locality)

        if len(convergence) >= 10:
            try:
                # Main plot: KDE contours with strong smoothing
                sns.kdeplot(
                    x=convergence,
                    y=locality,
                    ax=ax_main,
                    color=color,
                    levels=5,
                    fill=False,
                    linewidths=0.8,
                    bw_adjust=3.5,
                )
                legend_handles.append(
                    Line2D([0], [0], color=color, linewidth=1.5, label=display_name)
                )

                # Top marginal: convergence density
                sns.kdeplot(
                    x=convergence,
                    ax=ax_top,
                    color=color,
                    fill=True,
                    alpha=0.3,
                    linewidth=0.8,
                    bw_adjust=3.5,
                )

                # Right marginal: locality density
                sns.kdeplot(
                    y=locality,
                    ax=ax_right,
                    color=color,
                    fill=True,
                    alpha=0.3,
                    linewidth=0.8,
                    bw_adjust=3.5,
                )
            except Exception as e:
                logger.minor(f"KDE failed for {model_name}: {e}")

    # Compute and plot model means with cross-question normalized CIs
    logger.major("Computing model means with cross-question normalized CIs...")

    # First, organize data by question across models
    questions_data = {}  # question_idx -> {model: {conv, loc}}

    for model_name, runs in runs_by_model.items():
        for run in runs:
            # Extract question index from run_dir
            match = re.search(r"Q(\d+)", run["run_dir"])
            if match:
                q_idx = int(match.group(1))
                if q_idx not in questions_data:
                    questions_data[q_idx] = {}

                if metric_type == "log_log":
                    questions_data[q_idx][model_name] = {
                        "conv": run["convergence_log_log"],
                        "loc": run["locality_log_log"],
                    }
                else:
                    # Need to load log_linear metrics from summary
                    questions_data[q_idx][model_name] = {
                        "conv": run["summary"]["metrics"].get(
                            "convergence_log_linear", run["convergence_log_log"]
                        ),
                        "loc": run["summary"]["metrics"].get(
                            "locality_log_linear", run["locality_log_log"]
                        ),
                    }

    # Compute model means
    model_means = {}
    for model_name in runs_by_model.keys():
        conv_vals = [
            qd[model_name]["conv"] for qd in questions_data.values() if model_name in qd
        ]
        loc_vals = [
            qd[model_name]["loc"] for qd in questions_data.values() if model_name in qd
        ]
        if conv_vals and loc_vals:
            model_means[model_name] = {
                "conv_mean": np.mean(conv_vals),
                "loc_mean": np.mean(loc_vals),
                "conv_vals": conv_vals,
                "loc_vals": loc_vals,
            }

    # Compute cross-question normalized CIs
    # For each question, subtract the mean across models (normalize)
    for model_name, means in model_means.items():
        conv_normalized = []
        loc_normalized = []

        for q_idx, qd in questions_data.items():
            if model_name not in qd:
                continue
            # Get all models' values for this question
            q_conv_vals = [qd[m]["conv"] for m in runs_by_model.keys() if m in qd]
            q_loc_vals = [qd[m]["loc"] for m in runs_by_model.keys() if m in qd]

            # Normalize (subtract question mean)
            q_conv_mean = np.mean(q_conv_vals)
            q_loc_mean = np.mean(q_loc_vals)

            conv_normalized.append(qd[model_name]["conv"] - q_conv_mean)
            loc_normalized.append(qd[model_name]["loc"] - q_loc_mean)

        # 90% CI from normalized values
        if len(conv_normalized) >= 2:
            conv_se = np.std(conv_normalized, ddof=1) / np.sqrt(len(conv_normalized))
            loc_se = np.std(loc_normalized, ddof=1) / np.sqrt(len(loc_normalized))
            t_val = 1.645  # ~90% CI for large N

            means["conv_ci_half"] = t_val * conv_se
            means["loc_ci_half"] = t_val * loc_se

    # Plot model means with thick crosses
    for model_name, means in model_means.items():
        color = MODEL_COLORS.get(model_name, "gray")
        conv = means["conv_mean"]
        loc = means["loc_mean"]
        conv_ci_half = means.get("conv_ci_half", 0)
        loc_ci_half = means.get("loc_ci_half", 0)

        # Draw thick cross
        ax_main.scatter(
            [conv],
            [loc],
            color=color,
            s=100,
            marker="o",
            zorder=10,
            edgecolor="white",
            linewidth=1,
        )
        ax_main.hlines(
            loc,
            conv - conv_ci_half,
            conv + conv_ci_half,
            colors=color,
            linewidth=3,
            zorder=9,
        )
        ax_main.vlines(
            conv,
            loc - loc_ci_half,
            loc + loc_ci_half,
            colors=color,
            linewidth=3,
            zorder=9,
        )

        # Also add vertical lines to marginals
        ax_top.axvline(conv, color=color, linestyle="--", alpha=0.7, linewidth=1.5)
        ax_right.axhline(loc, color=color, linestyle="--", alpha=0.7, linewidth=1.5)

    # Labels
    conv_label = (
        "Convergence (log-log)"
        if metric_type == "log_log"
        else "Convergence (log-linear)"
    )
    loc_label = (
        "Locality (log-log)" if metric_type == "log_log" else "Locality (log-linear)"
    )

    ax_main.set_xlabel(conv_label)
    ax_main.set_ylabel(loc_label)
    ax_main.grid(True, alpha=0.3)

    ax_top.set_ylabel("Density")
    ax_right.set_xlabel("Density")

    ax_main.legend(handles=legend_handles, loc="lower right", fontsize=8)

    plt.tight_layout()

    basename = f"plot3_with_references_{metric_type}"
    save_figure(fig, output_dir, basename)
    plt.close()


def validate_bootstrap_ci_coverage(
    bootstrap_per_question: Dict[str, List[Dict]],
    output_dir: Path,
):
    """
    Validate that bootstrap samples fall within original CIs.
    Expected: 80-97% coverage for 90% CIs.
    """
    logger.major("\n" + "=" * 60)
    logger.major("CI Coverage Validation")
    logger.major("=" * 60)

    all_violations = []

    for model_name, questions in bootstrap_per_question.items():
        logger.major(f"\nModel: {model_name}")
        logger.major("-" * 40)

        model_conv_in_ci = 0
        model_conv_total = 0
        model_loc_in_ci = 0
        model_loc_total = 0

        question_violations = []

        for q_data in questions:
            run = q_data["run"]
            samples = q_data["samples"]

            if not samples:
                continue

            conv_ci = run["convergence_ci"]
            loc_ci = run["locality_ci"]

            if conv_ci[0] is None or loc_ci[0] is None:
                continue

            # Count samples within CI
            conv_in_ci = 0
            loc_in_ci = 0

            for sample in samples:
                conv_val = sample["convergence_log_log"]
                loc_val = sample["locality_log_log"]

                if conv_ci[0] <= conv_val <= conv_ci[1]:
                    conv_in_ci += 1
                if loc_ci[0] <= loc_val <= loc_ci[1]:
                    loc_in_ci += 1

            n_samples = len(samples)
            conv_pct = 100.0 * conv_in_ci / n_samples
            loc_pct = 100.0 * loc_in_ci / n_samples

            model_conv_in_ci += conv_in_ci
            model_conv_total += n_samples
            model_loc_in_ci += loc_in_ci
            model_loc_total += n_samples

            # Check for violations (outside 80-97% range)
            is_violation = False
            if conv_pct < 80 or conv_pct > 97:
                is_violation = True
            if loc_pct < 80 or loc_pct > 97:
                is_violation = True

            if is_violation:
                question_violations.append(
                    {
                        "run_dir": run["run_dir"],
                        "conv_pct": conv_pct,
                        "loc_pct": loc_pct,
                        "n_samples": n_samples,
                    }
                )
                all_violations.append(
                    {
                        "model": model_name,
                        "run_dir": run["run_dir"],
                        "conv_pct": conv_pct,
                        "loc_pct": loc_pct,
                    }
                )

        # Model-level statistics
        if model_conv_total > 0:
            overall_conv_pct = 100.0 * model_conv_in_ci / model_conv_total
            overall_loc_pct = 100.0 * model_loc_in_ci / model_loc_total
            logger.major(f"  Overall convergence coverage: {overall_conv_pct:.1f}%")
            logger.major(f"  Overall locality coverage: {overall_loc_pct:.1f}%")
            logger.major(f"  Questions with violations: {len(question_violations)}")

            if question_violations:
                logger.major("  Violations (coverage outside 80-97%):")
                for v in question_violations[:5]:  # Show first 5
                    logger.major(
                        f"    {v['run_dir']}: conv={v['conv_pct']:.1f}%, loc={v['loc_pct']:.1f}%"
                    )
                if len(question_violations) > 5:
                    logger.major(f"    ... and {len(question_violations) - 5} more")

    # Summary report
    logger.major("\n" + "=" * 60)
    logger.major("Summary")
    logger.major("=" * 60)
    logger.major(f"Total violations across all models: {len(all_violations)}")

    # Save detailed report
    report_file = output_dir / "ci_coverage_report.json"
    report = {
        "violations": all_violations,
        "total_violations": len(all_violations),
        "per_model_summary": {},
    }

    for model_name, questions in bootstrap_per_question.items():
        valid_questions = [q for q in questions if q["samples"]]
        total_samples = sum(len(q["samples"]) for q in valid_questions)

        conv_in = sum(
            sum(
                1
                for s in q["samples"]
                if q["run"]["convergence_ci"][0] is not None
                and q["run"]["convergence_ci"][0]
                <= s["convergence_log_log"]
                <= q["run"]["convergence_ci"][1]
            )
            for q in valid_questions
            if q["run"]["convergence_ci"][0] is not None
        )

        loc_in = sum(
            sum(
                1
                for s in q["samples"]
                if q["run"]["locality_ci"][0] is not None
                and q["run"]["locality_ci"][0]
                <= s["locality_log_log"]
                <= q["run"]["locality_ci"][1]
            )
            for q in valid_questions
            if q["run"]["locality_ci"][0] is not None
        )

        report["per_model_summary"][model_name] = {
            "n_questions": len(valid_questions),
            "total_samples": total_samples,
            "convergence_coverage_pct": (
                100.0 * conv_in / total_samples if total_samples > 0 else 0
            ),
            "locality_coverage_pct": (
                100.0 * loc_in / total_samples if total_samples > 0 else 0
            ),
        }

    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.major(f"\nDetailed report saved to: {report_file}")

    return report


def main():
    """Main entry point."""
    logger.major("=" * 60)
    logger.major("Convergence-Locality Visualization")
    logger.major("=" * 60)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load all runs
    runs_by_model = load_all_runs()

    if not runs_by_model:
        logger.major("No runs found matching pattern. Exiting.")
        sys.exit(1)

    # Plot 1: Per-model scatter + density (questions)
    plot_per_model_scatter_density(runs_by_model, OUTPUT_DIR)

    # Plot 2: Per-model scatter + density (bootstrap) + collect data for plot 3
    bootstrap_by_model, bootstrap_per_question = (
        plot_per_model_bootstrap_scatter_density(
            runs_by_model, OUTPUT_DIR, n_bootstrap_per_question=100
        )
    )

    # Plot 3: Overlaid density contours (original)
    plot_overlaid_density_contours(runs_by_model, bootstrap_by_model, OUTPUT_DIR)

    # Plot 3 with references: log-log metric
    plot_overlaid_density_contours_with_references(
        runs_by_model, bootstrap_by_model, OUTPUT_DIR, metric_type="log_log"
    )

    # Plot 3 with references: log-linear metric
    plot_overlaid_density_contours_with_references(
        runs_by_model, bootstrap_by_model, OUTPUT_DIR, metric_type="log_linear"
    )

    # Validate CI coverage
    validate_bootstrap_ci_coverage(bootstrap_per_question, OUTPUT_DIR)

    logger.major("\n" + "=" * 60)
    logger.major("All visualizations complete!")
    logger.major(f"Output directory: {OUTPUT_DIR}")
    logger.major("=" * 60)


if __name__ == "__main__":
    main()
