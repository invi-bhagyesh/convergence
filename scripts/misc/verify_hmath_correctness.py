"""
HMath Correctness Verification & Regression on Convergence/Locality

Uses GPT-5.2 as a judge to:
1. Extract each trajectory's final answer from sampled-outputs-raw.json
2. Check correctness against HuggingFace ground truth (JVRoggeveen/HARDMath2)
3. Compute per-(model, question) correctness rates
4. Recompute convergence/locality metrics from reasoning_graph.json
5. Regress correct_rate ~ convergence + locality with model and question fixed effects

Usage:
    python -m scripts.misc.verify_hmath_correctness              # full run
    python -m scripts.misc.verify_hmath_correctness --dry-run     # no API calls
    python -m scripts.misc.verify_hmath_correctness --max-questions 1  # test on 1
"""

import argparse
import json
import os
import re
import sys
from glob import glob
from pathlib import Path

# Use cached HuggingFace datasets (avoid network hang)
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import utils.path_utils  # noqa: F401
from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from core.data_sources import load_questions
from utils.async_utils import run_coroutine
from utils.io_utils import logger

# ============================================================================
# Configuration
# ============================================================================

RUNS_DIR = Path("data/runs")
OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
CACHE_DIR = OUTPUT_DIR / "hmath_verification"

# Glob pattern for hmath runs
HMATH_GLOB = "single-question-*-hmath-Q*-*"

# How many chars from the end of each trajectory to send to the judge
TAIL_CHARS = 4000

# Model display names and colors
MODEL_DISPLAY_NAMES = {
    "deepseek-r1": "DeepSeek R1",
    "gpt-5": "GPT-5",
    "kimi-k2-thinking": "Kimi K2",
    "qwen-3-235b-a22b-thinking": "Qwen 3 235B",
    "nemotron-3-nano": "Nemotron 3 Nano",
    "step-3.5-flash": "Step 3.5 Flash",
    "glm-5": "GLM-5",
    "minimax-m2": "MiniMax M2",
    "qwen3-30b-a3b-thinking": "Qwen 3 30B",
}

MODEL_COLORS = {
    "deepseek-r1": "#1f77b4",
    "gpt-5": "#d62728",
    "kimi-k2-thinking": "#ff7f0e",
    "qwen-3-235b-a22b-thinking": "#2ca02c",
    "nemotron-3-nano": "#d62728",
    "step-3.5-flash": "#9467bd",
    "glm-5": "#8c564b",
    "minimax-m2": "#e377c2",
    "qwen3-30b-a3b-thinking": "#17becf",
}


# ============================================================================
# Step 1: Load ground truth
# ============================================================================


def load_ground_truth():
    """Load HARDMath2 ground truth via core/data_sources.py."""
    logger.major("Loading HARDMath2 ground truth from HuggingFace...")
    questions = load_questions("hardmath", max_questions=63)
    assert len(questions) == 63, f"Expected 63 questions, got {len(questions)}"

    # Build a lookup: question text -> solution
    gt_lookup = {}
    for idx, q in enumerate(questions):
        gt_lookup[q.question.strip()] = {
            "solution": q.metadata["solution"],
            "type": q.metadata["type"],
            "question_idx": idx + 1,  # 1-based to match Q01, Q02, ...
        }

    logger.major(f"Loaded {len(gt_lookup)} ground truth solutions")
    return questions, gt_lookup


# ============================================================================
# Step 2: Scan hmath run directories
# ============================================================================


def extract_model_and_question(run_dir_name: str):
    """Extract model name and question index from run directory name.

    Patterns:
      single-question-{model}-reasoning-only-hmath-Q{idx}-{timestamp}
      single-question-{model}-response-only-hmath-Q{idx}-{timestamp}
    """
    match = re.match(
        r"single-question-(.+)-(reasoning|response)-only-hmath-Q(\d+)-\d+",
        run_dir_name,
    )
    if match:
        model_name = match.group(1)
        variant = match.group(2)
        q_idx = int(match.group(3))
        return model_name, variant, q_idx
    return None, None, None


def discover_hmath_runs():
    """Find all hmath run directories and organize by (model, variant, question).

    Uses a 3-part key (model_name, variant, q_idx) to avoid collisions
    when a model has both reasoning-only and response-only runs.
    """
    pattern = str(RUNS_DIR / HMATH_GLOB)
    run_dirs = sorted(glob(pattern))
    logger.major(f"Found {len(run_dirs)} hmath run directories")

    runs = {}  # (model_name, variant, q_idx) -> run_info
    for run_path in run_dirs:
        run_dir = Path(run_path)
        dir_name = run_dir.name
        model_name, variant, q_idx = extract_model_and_question(dir_name)

        if model_name is None:
            logger.minor(f"Skipping unrecognized directory: {dir_name}")
            continue

        # Check required files exist
        summary_file = run_dir / "summary.json"
        raw_outputs_file = run_dir / "sampled-outputs-raw.json"
        question_info_file = run_dir / "question_info.json"

        if not summary_file.exists() or not raw_outputs_file.exists():
            logger.minor(f"Skipping incomplete run: {dir_name}")
            continue

        runs[(model_name, variant, q_idx)] = {
            "run_dir": run_dir,
            "dir_name": dir_name,
            "model_name": model_name,
            "variant": variant,
            "q_idx": q_idx,
            "summary_file": summary_file,
            "raw_outputs_file": raw_outputs_file,
            "question_info_file": question_info_file,
        }

    logger.major(f"Discovered {len(runs)} valid (model, variant, question) tuples")

    # Report per model+variant
    model_counts = {}
    for (model, variant, _), _ in runs.items():
        key = f"{model} ({variant})"
        model_counts[key] = model_counts.get(key, 0) + 1
    for model, count in sorted(model_counts.items()):
        logger.major(f"  {model}: {count} questions")

    return runs


def match_ground_truth(runs, gt_lookup, questions):
    """Match each run's question to its ground truth solution.

    Uses the question index (Q01=first question loaded, Q02=second, etc.)
    to directly map to the ordered list from load_questions().
    """
    matched = {}
    for (model_name, variant, q_idx), run_info in runs.items():
        # Q01 corresponds to questions[0], Q02 to questions[1], etc.
        assert (
            1 <= q_idx <= len(questions)
        ), f"Question index {q_idx} out of range [1, {len(questions)}]"
        q = questions[q_idx - 1]

        # Verify by loading question_info.json and comparing question text
        if run_info["question_info_file"].exists():
            with open(run_info["question_info_file"], "r") as f:
                q_info = json.load(f)
            run_question = q_info.get("question", "").strip()
            expected_question = q.question.strip()
            # Compare first 200 chars as sanity check
            assert run_question[:200] == expected_question[:200], (
                f"Question mismatch for {model_name} ({variant}) Q{q_idx:02d}!\n"
                f"  Run: {run_question[:100]}...\n"
                f"  Expected: {expected_question[:100]}..."
            )

        matched[(model_name, variant, q_idx)] = {
            **run_info,
            "solution": q.metadata["solution"],
            "problem_type": q.metadata["type"],
        }

    logger.major(f"Matched {len(matched)} runs to ground truth")
    return matched


# ============================================================================
# Step 3: GPT-5.2 verification
# ============================================================================


JUDGE_PROMPT_TEMPLATE = """\
You are a mathematics answer verifier.

GROUND TRUTH SOLUTION: {ground_truth}

MODEL OUTPUT (last portion):
{trajectory_tail}

TASK:
1. Extract the model's final mathematical answer from the output above.
   Look for \\boxed{{}} expressions, or the last clear mathematical conclusion.
2. If you cannot determine a clear final answer, respond: UNEXTRACTABLE
3. If you found an answer, determine if it is mathematically equivalent
   to the ground truth (e.g., e^x = exp(x), y=x is equivalent to y(x)=x,
   2/4 = 1/2, etc.).

Respond with EXACTLY one line in this format:
CORRECT <extracted answer>
INCORRECT <extracted answer>
UNEXTRACTABLE"""


def build_judge_prompt(trajectory: str, solution: str) -> str:
    """Build the judge prompt for a single trajectory."""
    tail = trajectory[-TAIL_CHARS:] if len(trajectory) > TAIL_CHARS else trajectory
    return JUDGE_PROMPT_TEMPLATE.format(
        ground_truth=solution,
        trajectory_tail=tail,
    )


def parse_judge_response(response: str) -> dict:
    """Parse the judge's response into a verdict."""
    response = response.strip()
    # Take only the first line
    first_line = response.split("\n")[0].strip()

    if first_line.startswith("CORRECT"):
        extracted = first_line[len("CORRECT") :].strip()
        return {"verdict": "correct", "extracted_answer": extracted}
    elif first_line.startswith("INCORRECT"):
        extracted = first_line[len("INCORRECT") :].strip()
        return {"verdict": "incorrect", "extracted_answer": extracted}
    elif first_line.startswith("UNEXTRACTABLE"):
        return {"verdict": "unextractable", "extracted_answer": None}
    else:
        # If the response doesn't match expected format, treat as unextractable
        logger.minor(f"Unexpected judge response format: {first_line[:100]}")
        return {"verdict": "unextractable", "extracted_answer": None}


# ============================================================================
# Step 4: Batched async execution with caching
# ============================================================================


def get_cache_path(model_name: str, q_idx: int) -> Path:
    """Get cache file path for a (model, question) pair."""
    return CACHE_DIR / f"{model_name}_Q{q_idx:02d}.json"


def load_cached_results(model_name: str, q_idx: int):
    """Load cached verification results if they exist."""
    cache_path = get_cache_path(model_name, q_idx)
    if cache_path.exists():
        with open(cache_path, "r") as f:
            return json.load(f)
    return None


def save_cached_results(model_name: str, q_idx: int, results: list):
    """Save verification results to cache."""
    cache_path = get_cache_path(model_name, q_idx)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(results, f, indent=2)


async def verify_single_run(
    model_name: str,
    q_idx: int,
    run_info: dict,
    judge_model,
) -> list:
    """Verify all trajectories for a single (model, question) pair."""
    # Check cache
    cached = load_cached_results(model_name, q_idx)
    if cached is not None:
        logger.major(
            f"  [{model_name} Q{q_idx:02d}] Using cached results "
            f"({len(cached)} trajectories)"
        )
        return cached

    # Load raw outputs
    with open(run_info["raw_outputs_file"], "r") as f:
        trajectories = json.load(f)

    assert isinstance(
        trajectories, list
    ), f"Expected list of trajectories, got {type(trajectories)}"
    n_trajs = len(trajectories)
    logger.major(f"  [{model_name} Q{q_idx:02d}] Verifying {n_trajs} trajectories...")

    # Build prompts
    solution = run_info["solution"]
    prompts = [build_judge_prompt(traj, solution) for traj in trajectories]

    # Call judge model in batch
    responses = await judge_model.infer_batch_async(prompts)

    # Parse responses
    results = []
    for i, response in enumerate(responses):
        parsed = parse_judge_response(response)
        results.append(parsed)

    # Save to cache
    save_cached_results(model_name, q_idx, results)

    # Log summary
    n_correct = sum(1 for r in results if r["verdict"] == "correct")
    n_incorrect = sum(1 for r in results if r["verdict"] == "incorrect")
    n_unext = sum(1 for r in results if r["verdict"] == "unextractable")
    logger.major(
        f"  [{model_name} Q{q_idx:02d}] "
        f"correct={n_correct}, incorrect={n_incorrect}, "
        f"unextractable={n_unext}"
    )

    return results


async def run_verification(matched_runs: dict, max_questions: int = None):
    """Run GPT-5.2 verification on all matched runs."""
    from core.policy.apimodel import APIModel

    judge = APIModel(
        model_name="gpt-5.2",
        model_provider="openai",
        system_prompt=None,
    )
    logger.major(f"Judge model: {judge.model_name} (temperature={judge.temperature})")

    # Sort keys for deterministic ordering
    keys = sorted(matched_runs.keys())

    if max_questions is not None:
        keys = keys[:max_questions]
        logger.major(f"Limiting to {max_questions} (model, question) pairs")

    all_results = {}
    for i, (model_name, variant, q_idx) in enumerate(keys):
        logger.major(
            f"[{i + 1}/{len(keys)}] Processing {model_name} ({variant}) Q{q_idx:02d}..."
        )
        run_info = matched_runs[(model_name, variant, q_idx)]
        results = await verify_single_run(model_name, q_idx, run_info, judge)
        all_results[(model_name, variant, q_idx)] = results

    return all_results


# ============================================================================
# Step 5: Aggregate results
# ============================================================================


def recompute_metrics_from_graph(run_dir: Path) -> dict:
    """Recompute convergence/locality metrics from reasoning_graph.json.

    Calls compute_probability_weighted_metrics() directly instead of
    reading pre-stored values from summary.json.
    """
    graph_file = run_dir / "reasoning_graph.json"
    assert graph_file.exists(), f"Missing reasoning_graph.json: {run_dir}"

    with open(graph_file, "r") as f:
        graph_data = json.load(f)

    node_visits = {node["id"]: node["visits"] for node in graph_data["nodes"]}
    edge_visits = {
        (edge["source"], edge["target"]): edge["weight"] for edge in graph_data["edges"]
    }

    metrics = compute_probability_weighted_metrics(
        edge_visits, node_visits, gamma=0.985, n_iterations=100, validate=True
    )
    return metrics


def aggregate_results(
    all_results: dict, matched_runs: dict, recompute: bool = True
) -> pd.DataFrame:
    """Aggregate verification results and merge with convergence/locality metrics.

    If recompute=True, recomputes metrics from reasoning_graph.json using
    compute_probability_weighted_metrics() instead of reading summary.json.
    Only includes reasoning-only models (excludes response-only like GPT-5).
    """
    rows = []
    skipped_response_only = 0
    for (model_name, variant, q_idx), results in all_results.items():
        run_info = matched_runs[(model_name, variant, q_idx)]

        # Skip response-only models (no reasoning graph to compute metrics from)
        if variant == "response":
            skipped_response_only += 1
            continue

        n_correct = sum(1 for r in results if r["verdict"] == "correct")
        n_incorrect = sum(1 for r in results if r["verdict"] == "incorrect")
        n_unextractable = sum(1 for r in results if r["verdict"] == "unextractable")
        n_total = len(results)
        n_extractable = n_correct + n_incorrect

        correct_rate = n_correct / n_extractable if n_extractable > 0 else np.nan
        unextractable_rate = n_unextractable / n_total if n_total > 0 else np.nan

        if recompute:
            # Recompute metrics from reasoning_graph.json
            metrics = recompute_metrics_from_graph(run_info["run_dir"])
        else:
            # Read pre-stored metrics from summary.json
            with open(run_info["summary_file"], "r") as f:
                summary = json.load(f)
            metrics = summary["metrics"]

        rows.append(
            {
                "model": model_name,
                "q_idx": q_idx,
                "n_total": n_total,
                "n_correct": n_correct,
                "n_incorrect": n_incorrect,
                "n_unextractable": n_unextractable,
                "n_extractable": n_extractable,
                "correct_rate": correct_rate,
                "unextractable_rate": unextractable_rate,
                "convergence_log_linear": metrics["convergence_log_linear"],
                "locality_log_linear": metrics["locality_log_linear"],
                "problem_type": run_info["problem_type"],
            }
        )

    if skipped_response_only > 0:
        logger.major(
            f"Skipped {skipped_response_only} response-only (model, question) pairs"
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["model", "q_idx"]).reset_index(drop=True)
    return df


def print_summary_table(df: pd.DataFrame):
    """Print per-model summary statistics."""
    logger.major("\n" + "=" * 80)
    logger.major("PER-MODEL SUMMARY")
    logger.major("=" * 80)

    summary = (
        df.groupby("model")
        .agg(
            n_questions=("q_idx", "count"),
            mean_correct_rate=("correct_rate", "mean"),
            std_correct_rate=("correct_rate", "std"),
            median_correct_rate=("correct_rate", "median"),
            mean_unextractable_rate=("unextractable_rate", "mean"),
            total_correct=("n_correct", "sum"),
            total_incorrect=("n_incorrect", "sum"),
            total_unextractable=("n_unextractable", "sum"),
            total_trajectories=("n_total", "sum"),
        )
        .reset_index()
    )

    for _, row in summary.iterrows():
        display = MODEL_DISPLAY_NAMES.get(row["model"], row["model"])
        logger.major(f"\n  {display} ({row['model']})")
        logger.major(f"    Questions: {row['n_questions']}")
        logger.major(
            f"    Correct rate: {row['mean_correct_rate']:.3f} "
            f"+/- {row['std_correct_rate']:.3f} "
            f"(median: {row['median_correct_rate']:.3f})"
        )
        logger.major(f"    Unextractable rate: {row['mean_unextractable_rate']:.3f}")
        logger.major(
            f"    Total: {int(row['total_correct'])} correct, "
            f"{int(row['total_incorrect'])} incorrect, "
            f"{int(row['total_unextractable'])} unextractable "
            f"/ {int(row['total_trajectories'])} total"
        )

    # Also print raw DataFrame describe
    logger.major("\n" + "-" * 80)
    logger.major("DataFrame summary:")
    logger.major(str(df.describe()))
    logger.major("\n" + "-" * 80)
    logger.major("Full data:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 30)
    logger.major(str(df))


# ============================================================================
# Step 6: Regression
# ============================================================================


def run_regressions(df: pd.DataFrame) -> str:
    """Run OLS regressions and return formatted results.

    Uses log-linear metrics only. Runs:
      1FE: correct_rate ~ convergence_log_linear + locality_log_linear + C(model)
      2FE: correct_rate ~ convergence_log_linear + locality_log_linear + C(model) + C(q_idx)
      Pooled: correct_rate ~ convergence_log_linear + locality_log_linear
    """
    output_lines = []
    output_lines.append("\n" + "=" * 80)
    output_lines.append("OLS REGRESSION (reasoning-only models, recomputed metrics)")
    output_lines.append("=" * 80)

    # Filter to rows with valid correct_rate
    df_valid = df.dropna(subset=["correct_rate"]).copy()
    output_lines.append(
        f"\nUsing {len(df_valid)} data points "
        f"(dropped {len(df) - len(df_valid)} with no extractable answers)"
    )
    output_lines.append(f"Models: {sorted(df_valid['model'].unique().tolist())}")
    output_lines.append(f"Questions: {sorted(df_valid['q_idx'].unique().tolist())}")

    # Descriptive stats for regressors
    output_lines.append("\n" + "-" * 80)
    output_lines.append("Descriptive statistics for regressors:")
    output_lines.append("-" * 80)
    desc_cols = ["correct_rate", "convergence_log_linear", "locality_log_linear"]
    output_lines.append(str(df_valid[desc_cols].describe()))

    # Regression 1: 1FE (model fixed effects only)
    output_lines.append("\n" + "-" * 80)
    output_lines.append(
        "1FE: correct_rate ~ convergence_log_linear + locality_log_linear + C(model)"
    )
    output_lines.append("-" * 80)

    try:
        model_1fe = smf.ols(
            "correct_rate ~ convergence_log_linear + locality_log_linear + C(model)",
            data=df_valid,
        ).fit()
        output_lines.append(str(model_1fe.summary()))
    except Exception as e:
        output_lines.append(f"Regression failed: {e}")

    # Regression 2: 2FE (model + question fixed effects)
    output_lines.append("\n" + "-" * 80)
    output_lines.append(
        "2FE: correct_rate ~ convergence_log_linear + locality_log_linear "
        "+ C(model) + C(q_idx)"
    )
    output_lines.append("-" * 80)

    try:
        model_2fe = smf.ols(
            "correct_rate ~ convergence_log_linear + locality_log_linear "
            "+ C(model) + C(q_idx)",
            data=df_valid,
        ).fit()
        output_lines.append(str(model_2fe.summary()))
    except Exception as e:
        output_lines.append(f"Regression failed: {e}")

    # Regression 3: pooled (no fixed effects)
    output_lines.append("\n" + "-" * 80)
    output_lines.append(
        "Pooled: correct_rate ~ convergence_log_linear + locality_log_linear"
    )
    output_lines.append("-" * 80)

    try:
        model_pooled = smf.ols(
            "correct_rate ~ convergence_log_linear + locality_log_linear",
            data=df_valid,
        ).fit()
        output_lines.append(str(model_pooled.summary()))
    except Exception as e:
        output_lines.append(f"Regression failed: {e}")

    result_text = "\n".join(output_lines)
    logger.major(result_text)
    return result_text


# ============================================================================
# Step 7: Plots
# ============================================================================


def create_plots(df: pd.DataFrame, output_dir: Path):
    """Create scatter plots of correctness vs convergence/locality (log-linear only)."""
    df_valid = df.dropna(subset=["correct_rate"]).copy()

    if len(df_valid) == 0:
        logger.major("No valid data for plots, skipping")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    metrics_pairs = [
        ("convergence_log_linear", "Convergence (log-linear)"),
        ("locality_log_linear", "Locality (log-linear)"),
    ]

    for ax, (metric_col, metric_label) in zip(axes.flat, metrics_pairs):
        for model_name in sorted(df_valid["model"].unique()):
            mask = df_valid["model"] == model_name
            subset = df_valid[mask]
            color = MODEL_COLORS.get(model_name, "gray")
            display = MODEL_DISPLAY_NAMES.get(model_name, model_name)

            ax.scatter(
                subset[metric_col],
                subset["correct_rate"],
                color=color,
                label=display,
                alpha=0.7,
                s=50,
                edgecolor="white",
                linewidth=0.5,
            )

        # Add overall trend line
        x = df_valid[metric_col].values
        y = df_valid["correct_rate"].values
        valid_mask = np.isfinite(x) & np.isfinite(y)
        if valid_mask.sum() >= 3:
            z = np.polyfit(x[valid_mask], y[valid_mask], 1)
            p = np.poly1d(z)
            x_range = np.linspace(x[valid_mask].min(), x[valid_mask].max(), 100)
            ax.plot(x_range, p(x_range), "k--", alpha=0.4, linewidth=1.5)
            # Add correlation coefficient
            corr = np.corrcoef(x[valid_mask], y[valid_mask])[0, 1]
            ax.text(
                0.05,
                0.95,
                f"r = {corr:.3f}",
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

        ax.set_xlabel(metric_label)
        ax.set_ylabel("Correct Rate")
        ax.set_title(f"Correct Rate vs {metric_label}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        "HARDMath2 Correctness vs Convergence/Locality (reasoning-only models)",
        fontsize=14,
        y=1.02,
    )
    plt.tight_layout()

    png_path = output_dir / "hmath_correctness_vs_metrics.png"
    pdf_path = output_dir / "hmath_correctness_vs_metrics.pdf"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    logger.major(f"Saved plot: {png_path}")
    logger.major(f"Saved plot: {pdf_path}")
    plt.close()


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="HMath correctness verification & regression"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only discover runs and match ground truth, no API calls",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Limit number of (model, question) pairs to process",
    )
    args = parser.parse_args()

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load ground truth
    questions, gt_lookup = load_ground_truth()

    # Step 2: Discover runs
    runs = discover_hmath_runs()

    if not runs:
        logger.major("No hmath runs found. Exiting.")
        sys.exit(1)

    # Match ground truth
    matched_runs = match_ground_truth(runs, gt_lookup, questions)

    if args.dry_run:
        logger.major("\n" + "=" * 80)
        logger.major("DRY RUN: Showing matched runs (no API calls)")
        logger.major("=" * 80)
        for (model_name, variant, q_idx), info in sorted(matched_runs.items()):
            logger.major(
                f"  {model_name} ({variant}) Q{q_idx:02d}: "
                f"solution='{info['solution'][:60]}...' "
                f"type={info['problem_type']}"
            )
        logger.major(f"\nTotal: {len(matched_runs)} tuples ready for verification")
        return

    # Step 4: Run verification
    all_results = run_coroutine(
        run_verification(matched_runs, max_questions=args.max_questions)
    )

    # Step 5: Aggregate
    df = aggregate_results(all_results, matched_runs)
    print_summary_table(df)

    # Save aggregate results
    summary_path = OUTPUT_DIR / "hmath_correctness_summary.json"
    df.to_json(summary_path, orient="records", indent=2)
    logger.major(f"\nSaved aggregate results: {summary_path}")

    # Step 6: Regression
    regression_text = run_regressions(df)

    # Save regression output
    regression_path = OUTPUT_DIR / "hmath_regression_output.txt"
    with open(regression_path, "w") as f:
        f.write(regression_text)
    logger.major(f"Saved regression output: {regression_path}")

    # Step 7: Plots
    create_plots(df, OUTPUT_DIR)

    logger.major("\n" + "=" * 80)
    logger.major("HMath verification complete!")
    logger.major(f"Output directory: {OUTPUT_DIR}")
    logger.major("=" * 80)


if __name__ == "__main__":
    main()
