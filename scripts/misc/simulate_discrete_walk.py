"""
Discrete Grid Walk Simulation with 2-DOF (d, L)

A discrete random walk on Z with two parameters that approximately independently
control convergence and locality:

Model: Biased Random Walk with Geometric Step Sizes
    State: x_t ∈ Z, starting at x_0 = 0 (not included in the walk).
    At each step from position x_t:
        1. Draw step magnitude: s ~ Geometric(1/L), giving s ∈ {1,2,3,...} with mean L
        2. Choose direction:
           - If x_t > 0: toward 0 with prob d, away with prob (1-d)
           - If x_t < 0: toward 0 with prob d, away with prob (1-d)
           - If x_t = 0: +s or -s with equal probability
        3. x_{t+1} = x_t + direction × s

Parameters:
    d ∈ [0.5, 1]: inward drift probability → controls convergence
        d = 0.5: unbiased random walk (no convergence)
        d → 1: strongly attracted to origin (high convergence, high Λ)
    L ≥ 1: mean step size → controls locality
        L = 1: nearest-neighbor walk (high locality, high ◇)
        L large: long jumps (low locality, fewer ◇)

Usage:
    python -m scripts.misc.simulate_discrete_walk
"""

import json
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import utils.path_utils  # noqa: F401
from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from utils.io_utils import logger

# Configuration
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
N_WALKS = 51200
WALK_LENGTH = 2048
GAMMA = 0.9999
RANDOM_SEED = 42

# Parameter grid
D_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9]
L_VALUES = [1, 2, 4, 8, 16]


def simulate_discrete_walk(
    d: float,
    L: float,
    walk_length: int,
    rng: np.random.Generator,
) -> List[int]:
    """
    Simulate a biased random walk on Z with geometric step sizes.

    Args:
        d: Inward drift probability (0.5 = unbiased, 1.0 = fully attracted to origin)
        L: Mean step size (parameter of geometric distribution)
        walk_length: Number of steps
        rng: Random number generator

    Returns:
        List of walk_length integer positions (x_0=0 not included)
    """
    walk = []
    x = 0

    # Geometric(p) with p = 1/L gives mean L and support {1, 2, 3, ...}
    p_geom = 1.0 / L

    for _ in range(walk_length):
        # Draw step magnitude: s ~ Geometric(1/L), s ∈ {1, 2, 3, ...}
        s = rng.geometric(p_geom)

        # Choose direction
        if x > 0:
            # Toward 0 (negative) with probability d
            direction = -1 if rng.random() < d else 1
        elif x < 0:
            # Toward 0 (positive) with probability d
            direction = 1 if rng.random() < d else -1
        else:
            # At origin: equal probability
            direction = 1 if rng.random() < 0.5 else -1

        x = x + direction * s
        walk.append(x)

    return walk


def walks_to_graph_1d(
    walks: List[List[int]],
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    Convert 1D walks to edge_visits and node_visits dictionaries.

    Args:
        walks: List of walks, each walk is list of integer positions

    Returns:
        (edge_visits, node_visits) dictionaries
    """
    edge_visits = {}
    node_visits = {}

    for walk in walks:
        node_ids = [str(x) for x in walk]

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


def _simulate_walk_batch(args):
    """Worker for multiprocessing: simulate a batch of walks and return partial counts."""
    d, L, walk_length, seeds = args
    edge_visits = {}
    node_visits = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        walk = simulate_discrete_walk(d=d, L=L, walk_length=walk_length, rng=rng)
        node_ids = [str(x) for x in walk]
        for nid in node_ids:
            node_visits[nid] = node_visits.get(nid, 0) + 1
        for i in range(len(node_ids) - 1):
            edge = (node_ids[i], node_ids[i + 1])
            edge_visits[edge] = edge_visits.get(edge, 0) + 1
    return edge_visits, node_visits


def simulate_with_params(
    d: float,
    L: float,
    n_walks: int = N_WALKS,
    walk_length: int = WALK_LENGTH,
    seed: int = RANDOM_SEED,
    n_workers: int = None,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int], List[int]]:
    """
    Simulate discrete walks with given (d, L) parameters, using multiprocessing.

    Each walk gets a deterministic seed derived from the base seed.
    """
    if n_workers is None:
        n_workers = min(mp.cpu_count(), n_walks, 64)

    # Generate one deterministic seed per walk
    base_rng = np.random.default_rng(seed)
    walk_seeds = base_rng.integers(0, 2**63, size=n_walks).tolist()

    # Split seeds into batches for workers
    batch_size = (n_walks + n_workers - 1) // n_workers
    batches = []
    for i in range(0, n_walks, batch_size):
        batches.append((d, L, walk_length, walk_seeds[i : i + batch_size]))

    logger.major(
        f"Simulating (d={d}, L={L}): {n_walks} walks across {len(batches)} workers"
    )

    with mp.Pool(len(batches)) as pool:
        partial_results = pool.map(_simulate_walk_batch, batches)

    # Merge partial counts
    edge_visits = {}
    node_visits = {}
    for p_edges, p_nodes in partial_results:
        for k, v in p_edges.items():
            edge_visits[k] = edge_visits.get(k, 0) + v
        for k, v in p_nodes.items():
            node_visits[k] = node_visits.get(k, 0) + v

    return edge_visits, node_visits, [walk_length] * n_walks


def main():
    """Main entry point: sweep d × L grid and compute metrics."""
    logger.major("=" * 60)
    logger.major("Discrete Grid Walk Simulation with 2-DOF (d, L)")
    logger.major("Biased Random Walk with Geometric Step Sizes")
    logger.major("=" * 60)
    logger.major(f"d values (drift): {D_VALUES}")
    logger.major(f"L values (step size): {L_VALUES}")
    total = len(D_VALUES) * len(L_VALUES)
    logger.major(f"Grid size: {len(D_VALUES)} × {len(L_VALUES)} = {total} points")
    logger.major(f"Walk length: {WALK_LENGTH}, N walks: {N_WALKS}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for d in D_VALUES:
        for L in L_VALUES:
            key = f"discrete_d{d}_L{L}"
            name = f"Discrete (d={d}, L={L})"

            logger.major(f"\n--- {name} ---")
            edge_visits, node_visits, walk_lengths = simulate_with_params(
                d=d, L=float(L)
            )

            result = compute_metrics_point_estimate(edge_visits, node_visits, name)
            result["d"] = d
            result["L"] = L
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
                assert np.isfinite(
                    val
                ), f"Non-finite metric {metric_key}={val} for d={d}, L={L}"

            results[key] = result

    # Convert to JSON-serializable format
    json_results = {}
    for key, data in results.items():
        json_results[key] = {
            "name": data["name"],
            "d": data["d"],
            "L": data["L"],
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
                "log_diamond": data["metrics"]["log_diamond"],
                "log_v": data["metrics"]["log_v"],
                "log_lambda": data["metrics"]["log_lambda"],
                "W_sum": data["metrics"]["W_sum"],
            },
        }

    # Save results
    output_file = OUTPUT_DIR / "discrete_walk_simulation_results.json"
    with open(output_file, "w") as f:
        json.dump(json_results, f, indent=2)
    logger.major(f"\nResults saved to: {output_file}")

    # Print summary table
    logger.major("\n" + "=" * 90)
    logger.major("Summary")
    logger.major("=" * 90)
    logger.major(
        f"{'d':>5} {'L':>5} | {'Conv(ll)':>10} {'Loc(ll)':>10} "
        f"{'Conv(llin)':>10} {'Loc(llin)':>10} | {'Nodes':>5} {'Edges':>5}"
    )
    logger.major("-" * 90)

    for key, data in json_results.items():
        m = data["metrics"]
        g = data["graph_stats"]
        logger.major(
            f"{data['d']:5.2f} {data['L']:5d} | "
            f"{m['convergence_log_log']:10.4f} {m['locality_log_log']:10.4f} "
            f"{m['convergence_log_linear']:10.4f} {m['locality_log_linear']:10.4f} | "
            f"{g['n_nodes']:5d} {g['n_edges']:5d}"
        )

    return json_results


def plot_scatter(json_results: Dict, output_dir: Path):
    """
    Create scatter plots in convergence-locality space.

    Layout: 1×2 panels (log-log, log-linear).
    Color by d (5 colors, cool→warm), size by L (5 sizes).
    Annotate each point with (d, L).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    logger.major("Creating discrete walk scatter plots...")

    # Color scheme for d (cool→warm)
    d_colors = {
        0.5: "#2166ac",
        0.6: "#67a9cf",
        0.7: "#a6a6a6",
        0.8: "#ef8a62",
        0.9: "#b2182b",
    }

    # Size by L
    l_sizes = {1: 60, 2: 100, 4: 150, 8: 210, 16: 280}

    for metric_type, plot_suffix in [
        ("log_log", "loglog"),
        ("log_linear", "loglinear"),
    ]:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        for key, data in json_results.items():
            d = data["d"]
            L = data["L"]

            conv_key = f"convergence_{metric_type}"
            loc_key = f"locality_{metric_type}"
            conv = data["metrics"][conv_key]
            loc = data["metrics"][loc_key]

            ax.scatter(
                conv,
                loc,
                c=d_colors[d],
                s=l_sizes[L],
                alpha=0.8,
                edgecolor="white",
                linewidth=1,
                zorder=5,
            )

            # Annotate with (d, L)
            ax.annotate(
                f"({d},{L})",
                (conv, loc),
                fontsize=5.5,
                ha="center",
                va="bottom",
                xytext=(0, 5),
                textcoords="offset points",
            )

        ax.set_xlabel(f"Convergence ({metric_type.replace('_', '-')})", fontsize=10)
        ax.set_ylabel(f"Locality ({metric_type.replace('_', '-')})", fontsize=10)
        ax.set_title(
            f"Discrete Walk: convergence vs locality ({metric_type.replace('_', '-')})",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)

        # Legend for d (color)
        color_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color,
                markersize=10,
                label=f"d={val}",
            )
            for val, color in d_colors.items()
        ]
        legend1 = ax.legend(
            handles=color_handles,
            loc="upper left",
            title="d (drift)",
            fontsize=8,
            title_fontsize=9,
        )
        ax.add_artist(legend1)

        # Legend for L (size)
        size_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="gray",
                markersize=np.sqrt(size / 5),
                label=f"L={val}",
            )
            for val, size in l_sizes.items()
        ]
        ax.legend(
            handles=size_handles,
            loc="lower right",
            title="L (step size)",
            fontsize=8,
            title_fontsize=9,
        )

        plt.tight_layout()

        for ext in ["png", "pdf"]:
            filepath = output_dir / f"discrete_walk_scatter_{plot_suffix}.{ext}"
            fig.savefig(filepath, dpi=150, bbox_inches="tight")
            logger.major(f"Saved: {filepath}")

        plt.close()


def plot_motif_bars(json_results: Dict, output_dir: Path):
    """
    Grouped bar chart of motif counts.

    Layout: 1×3 panels (V, Λ, ◇).
    Within each: grouped bars — groups by L (5 groups), bars by d (5 colors per group).
    Y-axes shared within each column.
    """
    import matplotlib.pyplot as plt

    logger.major("Creating discrete walk motif bar plot...")

    motifs = [
        ("v_count_raw", "V Count"),
        ("lambda_count_raw", "Λ Count"),
        ("diamond_count_raw", "◇ Count"),
    ]

    # Color scheme for d (cool→warm)
    d_colors = {
        0.5: "#2166ac",
        0.6: "#67a9cf",
        0.7: "#a6a6a6",
        0.8: "#ef8a62",
        0.9: "#b2182b",
    }

    # Extract data: {L: {d: {metric_key: value}}}
    data_by_params = {}
    for entry in json_results.values():
        L = entry["L"]
        d = entry["d"]
        if L not in data_by_params:
            data_by_params[L] = {}
        data_by_params[L][d] = entry["metrics"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    n_groups = len(L_VALUES)
    n_bars = len(D_VALUES)
    bar_width = 0.15
    group_positions = np.arange(n_groups)

    for col_idx, (metric_key, metric_label) in enumerate(motifs):
        ax = axes[col_idx]

        # Compute y-limit for this panel
        all_vals = []
        for L in L_VALUES:
            for d in D_VALUES:
                all_vals.append(data_by_params[L][d][metric_key])
        y_max = max(all_vals) * 1.15

        for bar_idx, d in enumerate(D_VALUES):
            vals = [data_by_params[L][d][metric_key] for L in L_VALUES]
            offset = (bar_idx - (n_bars - 1) / 2) * bar_width
            ax.bar(
                group_positions + offset,
                vals,
                bar_width,
                color=d_colors[d],
                edgecolor="white",
                linewidth=0.5,
                label=f"d={d}" if col_idx == 0 else None,
            )

        ax.set_ylim(0, y_max)
        ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
        ax.set_xticks(group_positions)
        ax.set_xticklabels([f"L={L}" for L in L_VALUES], fontsize=9)
        ax.set_title(metric_label, fontsize=11)
        ax.grid(axis="y", alpha=0.3)

    # Single legend from first subplot
    handles_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles_labels[0],
        handles_labels[1],
        loc="upper center",
        ncol=len(D_VALUES),
        fontsize=9,
        title="d (drift probability)",
        title_fontsize=10,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.suptitle(
        "Discrete walk motif counts across (d, L)",
        fontsize=13,
        y=1.08,
    )
    plt.tight_layout()

    for ext in ["png", "pdf"]:
        filepath = output_dir / f"discrete_walk_motif_bars.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


def diagnose_locality_sign_flip(json_results: Dict):
    """
    Trace the locality metric sign discrepancy between log-log and log-linear.

    For each intermediate quantity in the formula chain, regress on d and L
    to identify where the L-coefficient sign flips.
    """
    # Extract arrays sorted by (d, L)
    entries = sorted(json_results.values(), key=lambda x: (x["d"], x["L"]))
    n = len(entries)

    d_arr = np.array([e["d"] for e in entries])
    L_arr = np.array([e["L"] for e in entries])
    m = [e["metrics"] for e in entries]

    logD = np.array([mi["log_diamond"] for mi in m])
    logV = np.array([mi["log_v"] for mi in m])
    logLam = np.array([mi["log_lambda"] for mi in m])
    W_sum = np.array([mi["W_sum"] for mi in m])

    # Derived quantities
    logV_plus_logLam = logV + logLam
    log_abs_logD = np.log(np.abs(logD))
    log_abs_logVL = np.log(np.abs(logV_plus_logLam))

    loc_loglinear = logD - logV_plus_logLam
    loc_loglog = log_abs_logVL - log_abs_logD

    # --- Decomposition table ---
    logger.major("\n" + "=" * 120)
    logger.major("LOCALITY DECOMPOSITION TABLE")
    logger.major("=" * 120)
    header = (
        f"{'d':>4} {'L':>3} | {'log◇':>10} {'logV':>10} {'logΛ':>10} "
        f"{'logV+logΛ':>10} | {'log|log◇|':>10} {'log|logV+logΛ|':>14} "
        f"| {'loc_llin':>10} {'loc_ll':>10}"
    )
    logger.major(header)
    logger.major("-" * 120)
    for i, e in enumerate(entries):
        logger.major(
            f"{d_arr[i]:4.1f} {L_arr[i]:3.0f} | "
            f"{logD[i]:10.4f} {logV[i]:10.4f} {logLam[i]:10.4f} "
            f"{logV_plus_logLam[i]:10.4f} | {log_abs_logD[i]:10.4f} {log_abs_logVL[i]:14.4f} "
            f"| {loc_loglinear[i]:10.4f} {loc_loglog[i]:10.4f}"
        )

    # --- OLS helper using numpy ---
    def ols_on_d_L(y, label):
        """Regress y ~ 1 + d + L. Return (intercept, coef_d, coef_L, R²)."""
        X = np.column_stack([np.ones(n), d_arr, L_arr])
        beta, residuals, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return beta[0], beta[1], beta[2], r2

    # --- Regressions ---
    quantities = [
        ("log(◇)", logD),
        ("log(V)", logV),
        ("log(Λ)", logLam),
        ("log(W_sum)", np.log(W_sum)),
        ("log(V) + log(Λ)", logV_plus_logLam),
        ("log|log(◇)|", log_abs_logD),
        ("log|log(V)+log(Λ)|", log_abs_logVL),
        ("locality_loglinear", loc_loglinear),
        ("locality_loglog", loc_loglog),
    ]

    logger.major("\n" + "=" * 100)
    logger.major("REGRESSION OF EACH QUANTITY ON d AND L")
    logger.major("=" * 100)
    logger.major(
        f"{'Quantity':<40} {'intercept':>10} {'coef_d':>10} {'coef_L':>10} "
        f"{'sign(L)':>8} {'R²':>8}"
    )
    logger.major("-" * 100)

    sign_trace = []
    for label, y in quantities:
        b0, b_d, b_L, r2 = ols_on_d_L(y, label)
        sign_L = "+" if b_L > 0 else "-"
        sign_trace.append((label, sign_L, b_L))
        logger.major(
            f"{label:<40} {b0:10.4f} {b_d:10.4f} {b_L:10.6f} " f"{sign_L:>8} {r2:8.4f}"
        )

    # --- Sign trace summary ---
    logger.major("\n" + "=" * 70)
    logger.major("SIGN TRACE: L-coefficient at each formula stage")
    logger.major("=" * 70)
    for label, sign, coef in sign_trace:
        marker = " <<<" if label.startswith("locality") else ""
        logger.major(f"  {sign}  coef_L={coef:+.6f}  {label}{marker}")

    logger.major("\n--- Interpretation ---")
    ll_sign = [s for lbl, s, c in sign_trace if "loglinear" in lbl][0]
    lg_sign = [s for lbl, s, c in sign_trace if "loglog" in lbl][0]
    if ll_sign != lg_sign:
        logger.major(
            f"  SIGN FLIP: locality_loglinear has L-coef {ll_sign}, "
            f"locality_loglog has L-coef {lg_sign}"
        )
    else:
        logger.major(f"  No sign flip: both metrics have L-coef sign = {ll_sign}")


def plot_locality_decomposition(json_results: Dict, output_dir: Path):
    """
    Create a 2×3 panel figure decomposing locality into intermediate quantities.

    Row 1 (log-linear pathway): log(◇), log(V)+log(Λ), locality_loglinear — all vs L
    Row 2 (log-log pathway): log|log(◇)|, log|log(V)+log(Λ)|, locality_loglog — all vs L
    Each panel has one line per d value.
    """
    import matplotlib.pyplot as plt

    logger.major("Creating locality decomposition plot...")

    d_colors = {
        0.5: "#2166ac",
        0.6: "#67a9cf",
        0.7: "#a6a6a6",
        0.8: "#ef8a62",
        0.9: "#b2182b",
    }

    # Organize data: {d: {L: metrics}}
    data_by_d = {}
    for e in json_results.values():
        d, L = e["d"], e["L"]
        if d not in data_by_d:
            data_by_d[d] = {}
        data_by_d[d][L] = e["metrics"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    panel_specs = [
        # Row 0: log-linear pathway
        (0, 0, "log_diamond", "log(◇)", False),
        (
            0,
            1,
            lambda m: m["log_v"] + m["log_lambda"],
            "log(V) + log(Λ)",
            True,
        ),
        (0, 2, "locality_log_linear", "locality (log-linear)", False),
        # Row 1: log-log pathway
        (1, 0, lambda m: np.log(abs(m["log_diamond"])), "log|log(◇)|", True),
        (
            1,
            1,
            lambda m: np.log(abs(m["log_v"] + m["log_lambda"])),
            "log|log(V)+log(Λ)|",
            True,
        ),
        (1, 2, "locality_log_log", "locality (log-log)", False),
    ]

    for row, col, key_or_fn, title, is_callable in panel_specs:
        ax = axes[row, col]

        for d_val in sorted(data_by_d.keys()):
            Ls = sorted(data_by_d[d_val].keys())
            if is_callable:
                vals = [key_or_fn(data_by_d[d_val][L]) for L in Ls]
            else:
                vals = [data_by_d[d_val][L][key_or_fn] for L in Ls]

            ax.plot(
                Ls,
                vals,
                "o-",
                color=d_colors[d_val],
                label=f"d={d_val}",
                markersize=5,
                linewidth=1.5,
            )

        ax.set_xlabel("L (mean step size)", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)

        if col == 0:
            ax.legend(fontsize=7, title="d", title_fontsize=8)

    axes[0, 0].set_ylabel("log(count)", fontsize=9)
    axes[1, 0].set_ylabel("log absolute value", fontsize=9)

    fig.suptitle(
        "Locality metric decomposition: log-linear (top) vs log-log (bottom)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    for ext in ["png", "pdf"]:
        filepath = output_dir / f"discrete_walk_locality_decomposition.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


def plot_two_panel_loglinear(json_results: Dict, output_dir: Path):
    """
    Create a 1×2 figure: log-linear convergence (left) and log-linear locality (right).
    Each panel plots metric vs L, with one line per d value.
    """
    import matplotlib.pyplot as plt

    logger.major("Creating 2-panel log-linear convergence & locality plot...")

    d_colors = {
        0.6: "#67a9cf",
        0.7: "#a6a6a6",
        0.8: "#ef8a62",
        0.9: "#b2182b",
    }

    # Organize: {d: {L: metrics}}, skip d=0.5 (unbiased, too noisy)
    data_by_d = {}
    for e in json_results.values():
        d, L = e["d"], e["L"]
        if d == 0.5:
            continue
        if d not in data_by_d:
            data_by_d[d] = {}
        data_by_d[d][L] = e["metrics"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    panels = [
        (0, "convergence_log_linear", "Convergence (log-linear)"),
        (1, "locality_log_linear", "Locality (log-linear)"),
    ]

    for col, metric_key, title in panels:
        ax = axes[col]
        for d_val in sorted(data_by_d.keys()):
            Ls = sorted(data_by_d[d_val].keys())
            vals = [data_by_d[d_val][L][metric_key] for L in Ls]
            ax.plot(
                Ls,
                vals,
                "o-",
                color=d_colors[d_val],
                label=f"d = {d_val}",
                markersize=6,
                linewidth=1.8,
            )
        ax.set_xlabel("L (mean step size)", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, title="d (drift)", title_fontsize=10)

    fig.suptitle(
        "Discrete random walk validation: d controls convergence, L controls locality (d >= 0.6)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    for ext in ["png", "pdf"]:
        filepath = output_dir / f"discrete_walk_two_panel_loglinear.{ext}"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.major(f"Saved: {filepath}")

    plt.close()


if __name__ == "__main__":
    results = main()
    plot_scatter(results, OUTPUT_DIR)
    plot_motif_bars(results, OUTPUT_DIR)
    diagnose_locality_sign_flip(results)
    plot_locality_decomposition(results, OUTPUT_DIR)
    plot_two_panel_loglinear(results, OUTPUT_DIR)
