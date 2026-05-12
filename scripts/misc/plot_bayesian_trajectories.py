"""
Plot Bayesian Inference Trajectories

Creates visualization of Bayesian inference walks showing how posterior means
evolve over time steps for both unimodal and bimodal setups.

Usage:
    python -m scripts.misc.plot_bayesian_trajectories
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Tuple

import utils.path_utils  # noqa: F401

# Configuration
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
N_WALKS = 50  # Number of walks to display (subset for clarity)
WALK_LENGTH = 36
RANDOM_SEED = 42


def simulate_bayesian_walks_with_means(
    ground_truth_mean: float,
    n_walks: int,
    walk_length: int,
    rng: np.random.Generator,
) -> Tuple[List[List[float]], List[float]]:
    """
    Simulate Bayesian inference walks and return posterior means at each step.

    Returns:
        (walks, ground_truths): List of walks (each walk is list of posterior means),
                                and list of ground truth values used
    """
    walks = []
    ground_truths = []

    for _ in range(n_walks):
        # For bimodal, ground_truth_mean is used as indicator to sample
        if ground_truth_mean is None:
            gt = rng.choice([-1.0, 1.0])
        else:
            gt = ground_truth_mean

        ground_truths.append(gt)
        walk = []
        running_sum = 0.0

        for n in range(1, walk_length + 1):
            sample = rng.normal(gt, 1.0)
            running_sum += sample
            posterior_mean = running_sum / n
            walk.append(posterior_mean)

        walks.append(walk)

    return walks, ground_truths


def plot_trajectories(
    walks: List[List[float]],
    ground_truths: List[float],
    title: str,
    ax: plt.Axes,
    alpha: float = 0.3,
):
    """Plot trajectories on given axes."""
    time_steps = np.arange(1, len(walks[0]) + 1)

    # Color by ground truth for bimodal case
    unique_gts = list(set(ground_truths))
    if len(unique_gts) == 1:
        # Unimodal - all same color
        for walk in walks:
            ax.plot(time_steps, walk, alpha=alpha, color="purple", linewidth=0.8)
        ax.axhline(y=unique_gts[0], color="black", linestyle="--", linewidth=2,
                   label=f"Ground Truth = {unique_gts[0]}")
    else:
        # Bimodal - color by ground truth
        colors = {-1.0: "blue", 1.0: "red"}
        for walk, gt in zip(walks, ground_truths):
            ax.plot(time_steps, walk, alpha=alpha, color=colors[gt], linewidth=0.8)

        # Add ground truth lines
        ax.axhline(y=-1.0, color="blue", linestyle="--", linewidth=2,
                   label="Ground Truth = -1")
        ax.axhline(y=1.0, color="red", linestyle="--", linewidth=2,
                   label="Ground Truth = +1")

    ax.set_xlabel("Time Step (n)", fontsize=12)
    ax.set_ylabel("Posterior Mean (μ)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Set y-axis limits to show convergence clearly
    ax.set_ylim(-2.5, 2.5)


def main():
    """Generate trajectory plots for both Bayesian setups."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Unimodal Bayesian
    print("Simulating unimodal Bayesian walks...")
    walks_uni, gts_uni = simulate_bayesian_walks_with_means(
        ground_truth_mean=0.0,
        n_walks=N_WALKS,
        walk_length=WALK_LENGTH,
        rng=rng,
    )
    plot_trajectories(
        walks_uni, gts_uni,
        "Unimodal Bayesian Inference\n(Ground Truth = 0)",
        axes[0],
    )

    # Bimodal Bayesian
    print("Simulating bimodal Bayesian walks...")
    walks_bi, gts_bi = simulate_bayesian_walks_with_means(
        ground_truth_mean=None,  # Will sample from {-1, +1}
        n_walks=N_WALKS,
        walk_length=WALK_LENGTH,
        rng=rng,
    )
    plot_trajectories(
        walks_bi, gts_bi,
        "Bimodal Bayesian Inference\n(Ground Truth ∈ {-1, +1})",
        axes[1],
    )

    plt.tight_layout()

    # Save plots
    output_png = OUTPUT_DIR / "bayesian_trajectories.png"
    output_pdf = OUTPUT_DIR / "bayesian_trajectories.pdf"

    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")

    print(f"\nSaved: {output_png}")
    print(f"Saved: {output_pdf}")

    plt.close(fig)

    # Also create individual plots for each setup
    for name, walks, gts, title in [
        ("unimodal", walks_uni, gts_uni, "Unimodal Bayesian Inference\n(Ground Truth = 0)"),
        ("bimodal", walks_bi, gts_bi, "Bimodal Bayesian Inference\n(Ground Truth ∈ {-1, +1})"),
    ]:
        fig_single, ax_single = plt.subplots(figsize=(8, 5))
        plot_trajectories(walks, gts, title, ax_single, alpha=0.4)

        output_single_png = OUTPUT_DIR / f"bayesian_trajectories_{name}.png"
        output_single_pdf = OUTPUT_DIR / f"bayesian_trajectories_{name}.pdf"

        fig_single.savefig(output_single_png, dpi=150, bbox_inches="tight")
        fig_single.savefig(output_single_pdf, bbox_inches="tight")

        print(f"Saved: {output_single_png}")

        plt.close(fig_single)


if __name__ == "__main__":
    main()
