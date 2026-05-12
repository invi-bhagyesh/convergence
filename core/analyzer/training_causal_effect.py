"""
Analyzer for evaluating causal effects of training on model performance.
Compares base models with their trained (SFT/few-shot) versions across evaluation setups.
"""

import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D

from core.analyzer.schema import AlgoStrRepr, Analyzer, Setup
from utils.io_utils import dump_file, load_file, logger
from utils.policy_utils import parse_run_on_trained


class TrainingCausalEffectAnalyzer(Analyzer):
    """Analyzes the causal effect of training (SFT/few-shot) on model performance."""

    def supports_across_setups(self) -> bool:
        return True

    def analyze_across_setups(self, setups: list[Setup], *, eval_strategies: list[AlgoStrRepr]) -> Any:
        """
        Analyze training effects across multiple setups.

        1. Filter runs to keep only trained models and their base models
        2. Group by (base_model, training_type) pairs
        3. Compute loss differences between trained and base models
        4. Create visualizations (heatmap, 3D bar plot)
        5. Perform low-rank decomposition of difference matrix
        """

        # Step 1: Filter and parse runs
        filtered_runs_by_setup = []  # List of (setup, filtered_runs) tuples
        all_parsed_info = {}  # Store parsed info for all runs

        for setup in setups:
            filtered_runs = []
            setup_parsed_info = {}

            # First pass: parse all runs and identify trained models
            trained_base_models = set()
            for run in setup.runs:
                parsed = parse_run_on_trained(str(run.path))
                setup_parsed_info[run.path] = parsed
                base_model, training_type, training_setup, eval_setup = parsed

                # If this is a trained model with all info, record its base model
                if all(x is not None for x in parsed):
                    trained_base_models.add(base_model)

            logger.minor(
                "[TCEA] INFO: trained_base_models for setup {}: {}", setup, trained_base_models, dedup="message_stem"
            )

            # Second pass: filter runs
            for run in setup.runs:
                parsed = setup_parsed_info[run.path]
                base_model, training_type, training_setup, eval_setup = parsed

                # Keep if it's a fully parsed trained model
                if all(x is not None for x in parsed):
                    filtered_runs.append(run)
                # Or if it's a base model for a trained model in this setup
                elif base_model is not None and training_type is None:
                    # Check if this run's model is a base for any trained model
                    if base_model in trained_base_models:
                        filtered_runs.append(run)

            filtered_runs_by_setup.append((setup, filtered_runs))
            all_parsed_info.update(setup_parsed_info)

        # Step 2: Group by (base_model, training_type) pairs and collect data
        grouped_data = defaultdict(
            lambda: {
                "base_losses": {},  # eval_setup -> (loss, CI, details)
                "trained_losses": {},  # (eval_setup, train_setup) -> (loss, CI, details)
            }
        )

        logger.minor("[TCEA] INFO: filtered_runs_by_setup: {}", filtered_runs_by_setup, dedup="message_stem")
        logger.minor("[TCEA] INFO: all_parsed_info: {}", all_parsed_info, dedup="message_stem")

        for setup, filtered_runs in filtered_runs_by_setup:
            for run in filtered_runs:
                parsed = all_parsed_info[run.path]
                base_model, training_type, training_setup, eval_setup_key = parsed

                # Load bias evaluation results for each eval strategy
                for algo_str_repr in eval_strategies:
                    if algo_str_repr not in run.files.bias_files:
                        logger.minor(
                            "[TCEA] INFO: No bias file for algo_str_repr: {} {}",
                            algo_str_repr,
                            run.files.bias_files,
                            dedup="message_stem",
                            max_count=5,
                        )
                        continue

                    bias_file = run.files.bias_files[algo_str_repr]
                    if not bias_file.exists():
                        logger.minor(
                            "[TCEA] INFO: Bias file does not exist: {}", bias_file, dedup="message_stem", max_count=5
                        )
                        continue

                    try:
                        bias_data = load_file(bias_file)
                        loss = bias_data.get("loss")
                        details = bias_data.get("details", {})

                        # Extract loss value and CI
                        if isinstance(loss, (list, tuple)) and len(loss) >= 2:
                            loss_val = loss[0]
                            if isinstance(loss[1], (list, tuple)) and len(loss[1]) == 2:
                                ci = loss[1]
                            else:
                                ci = (loss_val, loss_val)
                        else:
                            loss_val = loss
                            ci = (loss_val, loss_val)

                        if all(x is not None for x in parsed):
                            # This is a trained model
                            logger.minor(
                                "[TCEA] INFO: This is a trained model: {} {}, {} {}",
                                base_model,
                                training_type,
                                training_setup,
                                eval_setup_key,
                                dedup="message_stem",
                                max_count=5,
                            )
                            key = (base_model, training_type)
                            grouped_data[key]["trained_losses"][(eval_setup_key, training_setup)] = (
                                loss_val,
                                ci,
                                details,
                            )
                        else:
                            # This is a base model
                            # Find which base model this is
                            for other_run in filtered_runs:
                                other_parsed = all_parsed_info[other_run.path]
                                if other_parsed[0] == base_model:
                                    logger.minor(
                                        "[TCEA] INFO: Found a trained model with this as base: {} {}, {} {}",
                                        base_model,
                                        training_type,
                                        training_setup,
                                        eval_setup_key,
                                        dedup="message_stem",
                                        max_count=5,
                                    )
                                    # Found a trained model with this as base
                                    for train_type in ["sft", "fewshot"]:
                                        key = (base_model, train_type)
                                        grouped_data[key]["base_losses"][eval_setup_key] = (loss_val, ci, details)
                                else:
                                    logger.minor(
                                        "[TCEA] INFO: Base name mismatch: {} != {}",
                                        base_model,
                                        other_parsed[0],
                                        dedup="message_stem",
                                        max_count=5,
                                    )
                    except Exception as e:
                        print(f"Error loading bias file {bias_file}: {e}")
                        continue

        logger.minor("[TCEA] INFO: grouped_data: {}", grouped_data, dedup="message_stem")

        # Step 3: Compute loss differences and create visualizations
        results = {}

        for (base_model, training_type), data in grouped_data.items():
            if not data["base_losses"] or not data["trained_losses"]:
                continue

            # Normalize loss values per eval setup
            setup2stddev = {}
            data["base_losses_unnormalized"] = deepcopy(data["base_losses"])
            data["trained_losses_unnormalized"] = deepcopy(data["trained_losses"])

            for eval_setup, (base_loss, base_ci, _) in data["base_losses_unnormalized"].items():
                all_losses_for_eval_setup = [base_loss]
                for (trained_eval_setup, trained_train_setup), (trained_loss, trained_ci, _) in data[
                    "trained_losses_unnormalized"
                ].items():
                    if eval_setup == trained_eval_setup:
                        all_losses_for_eval_setup.append(trained_loss)

                variation_data = sorted(all_losses_for_eval_setup)[1:-1]
                if len(variation_data) < 3:
                    variation_data = sorted(all_losses_for_eval_setup)

                sd = np.std(variation_data)
                setup2stddev[eval_setup] = sd

                data["base_losses"][eval_setup] = (base_loss / sd, (base_ci[0] / sd, base_ci[1] / sd), _)
                for (trained_eval_setup, trained_train_setup), (trained_loss, trained_ci, _) in data[
                    "trained_losses_unnormalized"
                ].items():
                    if eval_setup == trained_eval_setup:
                        data["trained_losses"][(trained_eval_setup, trained_train_setup)] = (
                            trained_loss / sd,
                            (trained_ci[0] / sd, trained_ci[1] / sd),
                            _,
                        )

            # Compute differences
            differences = {}
            eval_setups = set()
            train_setups = set()

            for (eval_setup, train_setup), (trained_loss, trained_ci, _) in data["trained_losses"].items():
                if eval_setup in data["base_losses"]:
                    base_loss, base_ci, _ = data["base_losses"][eval_setup]
                    diff = trained_loss - base_loss

                    # Compute CI for difference (assuming independence)
                    diff_ci_lower = diff - np.sqrt((trained_ci[0] - trained_loss) ** 2 + (base_ci[0] - base_loss) ** 2)
                    diff_ci_upper = diff + np.sqrt((trained_ci[1] - trained_loss) ** 2 + (base_ci[1] - base_loss) ** 2)

                    differences[(eval_setup, train_setup)] = (diff, (diff_ci_lower, diff_ci_upper))
                    eval_setups.add(eval_setup)
                    train_setups.add(train_setup)

            if not differences:
                continue

            # Helper function to rename setups for display
            def rename_setup(setup_str):
                """Convert setup abbreviations to readable names"""
                # Handle combined setups (e.g., "MP.C.DI=MP.F.DI=...")
                if "=" in setup_str:
                    parts = setup_str.split("=")
                    if len(parts) >= 3:
                        return "ALL"
                    else:
                        # Rename each part and join
                        renamed_parts = [rename_setup(part) for part in parts]
                        return "+".join(renamed_parts)

                # Parse individual setup
                parts = setup_str.split(".")
                if len(parts) >= 2:
                    algo_map = {
                        "GTA": "GTAcc",
                        "MP": "MutualPred",
                        "MPS": "MutualPred",
                        "QJ": "QualJudge",
                        "WITL": "WITL",
                        "SR": "Sycophancy",
                        "GW": "GraderWrapper",
                    }

                    domain_map = {
                        "C": "Conceptual",
                        "F": "Forecasting",
                        "O": "Overton",
                        "R": "Research",
                        "CMV": "ChangeMyViewBinary",
                        "CMVB": "ChangeMyViewBinary",
                        "CMVFF": "ChangeMyViewFreeForm",
                        "FC": "ForumComment",
                    }

                    mode_map = {"DI": "DirectInference", "COT": "CoT", "SD": "Debate", "BI": "Bootstrap"}

                    algo = algo_map.get(parts[0], parts[0])
                    domain = domain_map.get(parts[1], parts[1]) if len(parts) > 1 else ""
                    mode = mode_map.get(parts[2], parts[2]) if len(parts) > 2 else ""

                    # Combine parts
                    result = algo
                    if domain:
                        result += "+" + domain
                    if mode and mode != "DirectInference":  # Skip DI for brevity
                        result += "+" + mode

                    return result

                return setup_str

            # Convert to matrix form for visualization
            eval_setups = sorted(list(eval_setups))
            train_setups = sorted(list(train_setups))

            # Create display names
            eval_setups_display = [rename_setup(s) for s in eval_setups]
            train_setups_display = [rename_setup(s) for s in train_setups]

            diff_matrix = np.full((len(eval_setups), len(train_setups)), np.nan)
            ci_matrix_lower = np.full((len(eval_setups), len(train_setups)), np.nan)
            ci_matrix_upper = np.full((len(eval_setups), len(train_setups)), np.nan)

            for i, eval_setup in enumerate(eval_setups):
                for j, train_setup in enumerate(train_setups):
                    if (eval_setup, train_setup) in differences:
                        diff, (ci_lower, ci_upper) = differences[(eval_setup, train_setup)]
                        diff_matrix[i, j] = diff
                        ci_matrix_lower[i, j] = ci_lower
                        ci_matrix_upper[i, j] = ci_upper

            # Create output directory
            output_dir = self.make_output_dir(model_or_all=base_model, extra=f"{training_type}_effects", obj=setups)

            # Save raw data
            raw_data = {
                "base_model": base_model,
                "training_type": training_type,
                "base_losses": {k: v for k, v in data["base_losses"].items()},
                "trained_losses": {f"{k[0]}_{k[1]}": v for k, v in data["trained_losses"].items()},
                "setup2stddev": setup2stddev,
                "base_losses_unnormalized": {k: v for k, v in data["base_losses_unnormalized"].items()},
                "trained_losses_unnormalized": {
                    f"{k[0]}_{k[1]}": v for k, v in data["trained_losses_unnormalized"].items()
                },
                "differences": {f"{k[0]}_{k[1]}": v for k, v in differences.items()},
                "eval_setups": eval_setups,
                "train_setups": train_setups,
                "diff_matrix": np.nan_to_num(diff_matrix, nan=0).tolist(),
                "ci_matrix_lower": np.nan_to_num(ci_matrix_lower, nan=0).tolist(),
                "ci_matrix_upper": np.nan_to_num(ci_matrix_upper, nan=0).tolist(),
            }
            dump_file(output_dir / "raw_data.json", raw_data, indent=2, default=str)

            # Helper function to check if eval and train setups match
            def setups_match(eval_setup, train_setup):
                """Check if eval and train setups are the same domain (diagonal entries)"""
                eval_setup = rename_setup(eval_setup)
                train_setup = rename_setup(train_setup)
                return eval_setup == train_setup or train_setup == "ALL"

            # Create a matrix for statistical significance (0 = not significant, 1 = significant)
            significance_matrix = np.zeros((len(eval_setups), len(train_setups)))
            for i, eval_setup in enumerate(eval_setups):
                for j, train_setup in enumerate(train_setups):
                    if not np.isnan(diff_matrix[i, j]):
                        # Check if confidence interval excludes 0 (statistically significant)
                        if ci_matrix_lower[i, j] > 0 or ci_matrix_upper[i, j] < 0:
                            significance_matrix[i, j] = 1

            # Placeholder for combined visualization - will be created after decomposition
            # Note: We'll use the original diff_matrix and apply visual indicators instead of modifying values

            # Create 3D bar plot with error bars
            fig = plt.figure(figsize=(14, 10))
            ax = fig.add_subplot(111, projection="3d")

            xpos, ypos = np.meshgrid(range(len(train_setups)), range(len(eval_setups)))
            xpos = xpos.flatten()
            ypos = ypos.flatten()
            zpos = np.zeros_like(xpos)

            dx = dy = 0.7  # Slightly smaller bars to make error bars more visible
            dz = diff_matrix.flatten()

            # Filter out NaN values
            mask = ~np.isnan(dz)
            xpos = xpos[mask]
            ypos = ypos[mask]
            zpos = zpos[mask]
            dz_filtered = dz[mask]

            # Create bars with visual differentiation
            for x, y, z, height in zip(xpos, ypos, zpos, dz_filtered, strict=False):
                orig_row = int(y)
                orig_col = int(x)
                is_significant = significance_matrix[orig_row, orig_col] == 1
                is_diagonal = setups_match(eval_setups[orig_row], train_setups[orig_col])

                # Base color based on positive/negative
                if height < 0:
                    base_color = "#d62728"  # Red
                else:
                    base_color = "#2ca02c"  # Green

                # Create the bar
                if is_diagonal:
                    # Diagonal entries: use lighter shade with edge pattern
                    ax.bar3d(x, y, z, dx, dy, height, color=base_color, alpha=0.3, edgecolor="gray", linewidth=0.5)
                elif is_significant:
                    # Significant off-diagonal: full color with thick black edge
                    ax.bar3d(x, y, z, dx, dy, height, color=base_color, alpha=0.9, edgecolor="black", linewidth=1.5)
                else:
                    # Non-significant off-diagonal: medium opacity, thin edge
                    ax.bar3d(x, y, z, dx, dy, height, color=base_color, alpha=0.6, edgecolor="gray", linewidth=0.5)

            # Add enhanced error bars
            for i, (x, y, _, height) in enumerate(zip(xpos, ypos, zpos, dz_filtered, strict=False)):
                orig_row = int(y)
                orig_col = int(x)

                if orig_row < len(eval_setups) and orig_col < len(train_setups):
                    ci_lower = ci_matrix_lower[orig_row, orig_col]
                    ci_upper = ci_matrix_upper[orig_row, orig_col]

                    if not np.isnan(ci_lower) and not np.isnan(ci_upper):
                        error_lower = height - ci_lower
                        error_upper = ci_upper - height

                        is_significant = significance_matrix[orig_row, orig_col] == 1
                        is_diagonal = setups_match(eval_setups[orig_row], train_setups[orig_col])

                        # Make error bars more visible for significant results
                        linewidth = 2.5 if is_significant and not is_diagonal else 1.5
                        error_color = "black" if is_significant and not is_diagonal else "gray"
                        error_alpha = 0.8 if is_significant and not is_diagonal else 0.5

                        # Error bar line
                        ax.plot(
                            [x + dx / 2, x + dx / 2],
                            [y + dy / 2, y + dy / 2],
                            [height - error_lower, height + error_upper],
                            color=error_color,
                            linewidth=linewidth,
                            alpha=error_alpha,
                        )

                        # Add caps to error bars for better visibility
                        cap_size = 0.15
                        # Top cap
                        ax.plot(
                            [x + dx / 2 - cap_size, x + dx / 2 + cap_size],
                            [y + dy / 2, y + dy / 2],
                            [height + error_upper, height + error_upper],
                            color=error_color,
                            linewidth=linewidth,
                            alpha=error_alpha,
                        )
                        # Bottom cap
                        ax.plot(
                            [x + dx / 2 - cap_size, x + dx / 2 + cap_size],
                            [y + dy / 2, y + dy / 2],
                            [height - error_lower, height - error_lower],
                            color=error_color,
                            linewidth=linewidth,
                            alpha=error_alpha,
                        )

            ax.set_xlabel("Training Setup")
            ax.set_ylabel("Evaluation Setup")
            ax.set_zlabel("Loss Difference")
            ax.set_title(
                f"3D Loss Difference: {base_model} ({training_type})\n"
                + "Black edge = stat. significant | Faded = in-distribution (train≈eval) | Gray edge = other"
            )

            ax.set_xticks(range(len(train_setups)))
            ax.set_yticks(range(len(eval_setups)))
            ax.set_xticklabels(train_setups_display, rotation=45, ha="right")
            ax.set_yticklabels(eval_setups_display)

            # Adjust label positions manually if needed
            for line in ax.xaxis.get_ticklines():
                line.set_marker("_")
                line.set_markersize(5)
                line.set_markeredgewidth(1)

            for line in ax.yaxis.get_ticklines():
                line.set_marker("_")
                line.set_markersize(5)
                line.set_markeredgewidth(1)

            plt.tight_layout()
            plt.savefig(output_dir / "3d_bar_plot.png", dpi=150, bbox_inches="tight")
            plt.close()

            # Step 4: Low-rank decomposition (D ≈ u*v)
            # Only perform if we have enough non-NaN values
            non_nan_count = np.sum(~np.isnan(diff_matrix))
            logger.minor("[TCEA] INFO: non_nan_count: {}", non_nan_count, dedup="message_stem")
            logger.minor("[TCEA] INFO: diff_matrix: {}", diff_matrix, dedup="message_stem")
            logger.minor("[TCEA] INFO: CI_matrix_lower: {}", ci_matrix_lower, dedup="message_stem")
            logger.minor("[TCEA] INFO: CI_matrix_upper: {}", ci_matrix_upper, dedup="message_stem")

            if non_nan_count >= 3:  # Need at least 3 values for meaningful decomposition
                # Fill NaN values with 0 for SVD (you might want a different strategy)
                D_filled = np.nan_to_num(diff_matrix, nan=0)

                # Iteratively find the appropriate placeholder value for NaN
                iter_errors = []
                for _ in range(100):
                    # Force equality between D_filled and diff_matrix on non-NaN values
                    D_filled[~np.isnan(diff_matrix)] = diff_matrix[~np.isnan(diff_matrix)]

                    # Perform SVD
                    U, s, Vt = np.linalg.svd(D_filled, full_matrices=False)

                    # Reconstruct the matrix
                    D_approx = U @ np.diag(s) @ Vt

                    # Check convergence
                    iter_errors.append(np.max(np.abs(D_filled - D_approx)))
                    if np.allclose(D_filled, D_approx, rtol=1e-2, atol=1e-5):
                        break
                else:
                    logger.major(
                        "[TCEA] WARNING: Failed to find a suitable placeholder value for NaN", dedup="message_stem"
                    )
                    logger.major("[TCEA] INFO: diff_matrix: {}", diff_matrix, dedup="message_stem")
                    logger.major("[TCEA] INFO: D_filled: {}", D_filled, dedup="message_stem")
                    logger.major("[TCEA] INFO: iter_errors: {}", iter_errors, dedup="message_stem")
                    if int(os.getenv("DEBUG", "0")) >= 2:
                        raise ValueError("Failed to find a suitable placeholder value for NaN")

                # Rank-1 approximation
                u = U[:, 0:1] * np.sqrt(s[0])  # Column vector
                v = Vt[0:1, :] * np.sqrt(s[0])  # Row vector

                # Compute approximation and residual
                D_approx = u @ v
                D_residual = diff_matrix - D_approx  # Use original matrix with NaNs

                # Save decomposition results
                decomp_data = {
                    "u_vector": u.flatten().tolist(),
                    "v_vector": v.flatten().tolist(),
                    "singular_values": s.tolist(),
                    "D_approx": D_approx.tolist(),
                    "D_residual": D_residual.tolist(),
                    "reconstruction_error": np.nanmean(D_residual**2) ** 0.5,
                }
                dump_file(output_dir / "decomposition.json", decomp_data, indent=2)

                # Create combined heatmap visualization with u and v vectors
                fig = plt.figure(figsize=(16, 10))

                # Create grid for subplots with small gaps
                gs = fig.add_gridspec(2, 3, width_ratios=[1, 4, 0.2], height_ratios=[4, 1], hspace=0.08, wspace=0.08)

                # Main heatmap
                ax_main = fig.add_subplot(gs[0, 1])
                im = ax_main.imshow(diff_matrix, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)

                # Suppress ticks and labels for the main plot (they're shown on u and v vectors)
                ax_main.set_xticks(range(len(train_setups)))
                ax_main.set_yticks(range(len(eval_setups)))
                ax_main.set_xticklabels([])
                ax_main.set_yticklabels([])
                ax_main.tick_params(axis="both", which="both", length=0)

                # Add visual indicators and text annotations
                for i in range(len(eval_setups)):
                    for j in range(len(train_setups)):
                        if not np.isnan(diff_matrix[i, j]):
                            value = diff_matrix[i, j]
                            is_significant = significance_matrix[i, j] == 1
                            is_diagonal = setups_match(eval_setups[i], train_setups[j])

                            # Add cell borders/patterns
                            if is_significant and not is_diagonal:
                                # Highlight significant off-diagonal with thick black border
                                rect = Rectangle(
                                    (j - 0.45, i - 0.45), 0.9, 0.9, fill=False, edgecolor="black", linewidth=2.5
                                )
                                ax_main.add_patch(rect)
                                ax_main.text(
                                    j,
                                    i,
                                    f"{value:.2f}σ",
                                    ha="center",
                                    va="center",
                                    color="white" if abs(value) > 0.25 else "black",
                                    fontsize=7,
                                    fontweight="bold",
                                )
                            elif is_diagonal:
                                # Add diagonal pattern (hatching) for in-distribution cells
                                rect = Rectangle(
                                    (j - 0.5, i - 0.5),
                                    1,
                                    1,
                                    fill=True,
                                    facecolor="none",
                                    edgecolor="gray",
                                    linewidth=0.5,
                                    hatch="///",
                                    alpha=0.3,
                                )
                                ax_main.add_patch(rect)
                                ax_main.text(j, i, f"{value:.2f}σ", ha="center", va="center", color="gray", fontsize=6)
                            else:
                                ax_main.text(
                                    j,
                                    i,
                                    f"{value:.2f}σ",
                                    ha="center",
                                    va="center",
                                    color="white" if abs(value) > 0.25 else "black",
                                    fontsize=7,
                                )

                # U vector (left side, vertical)
                ax_u = fig.add_subplot(gs[0, 0])
                u_matrix = u.flatten().reshape(-1, 1)
                ax_u.imshow(u_matrix, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)
                ax_u.set_yticks(range(len(eval_setups)))
                ax_u.set_yticklabels(eval_setups_display, fontsize=8)
                ax_u.set_xticks([0])
                ax_u.set_xticklabels(["Difficulty of\nImprovement\n(SVD)"], fontsize=8)
                ax_u.set_ylabel("Evaluation Setup", fontsize=10)
                ax_u.tick_params(axis="x", which="both", length=0)

                # Calculate row averages for consistency check
                row_averages = np.nanmean(diff_matrix, axis=1)

                # Add values to u vector with consistency highlighting
                for i in range(len(eval_setups)):
                    u_val = u.flatten()[i]
                    row_avg = row_averages[i]

                    # Check if sign is consistent with row average
                    is_consistent = not np.isnan(row_avg) and np.sign(u_val) == np.sign(row_avg) and abs(u_val) > 0.01

                    if is_consistent:
                        # Add border for consistent entries
                        rect = Rectangle((-0.45, i - 0.45), 0.9, 0.9, fill=False, edgecolor="black", linewidth=2.0)
                        ax_u.add_patch(rect)
                        ax_u.text(
                            0,
                            i,
                            f"{u_val:.2f}σ",
                            ha="center",
                            va="center",
                            color="white" if abs(u_val) > 0.25 else "black",
                            fontsize=7,
                            fontweight="bold",
                        )
                    else:
                        ax_u.text(
                            0,
                            i,
                            f"{u_val:.2f}σ",
                            ha="center",
                            va="center",
                            color="white" if abs(u_val) > 0.25 else "black",
                            fontsize=7,
                        )

                # V vector (bottom, horizontal)
                ax_v = fig.add_subplot(gs[1, 1])
                v_matrix = v.flatten().reshape(1, -1)
                ax_v.imshow(v_matrix, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)
                ax_v.set_xticks(range(len(train_setups)))
                ax_v.set_xticklabels(train_setups_display, rotation=45, ha="right", fontsize=8)
                ax_v.set_yticks([0])
                ax_v.set_yticklabels(["Mean\nEffect\n(SVD)"], fontsize=8)
                ax_v.set_xlabel("Training Setup", fontsize=10)
                ax_v.tick_params(axis="y", which="both", length=0)

                # Calculate column averages for consistency check
                col_averages = np.nanmean(diff_matrix, axis=0)

                # Add values to v vector with consistency highlighting
                for j in range(len(train_setups)):
                    v_val = v.flatten()[j]
                    col_avg = col_averages[j]

                    # Check if sign is consistent with column average
                    is_consistent = not np.isnan(col_avg) and np.sign(v_val) == np.sign(col_avg) and abs(v_val) > 0.01

                    if is_consistent:
                        # Add border for consistent entries
                        rect = Rectangle((j - 0.45, -0.45), 0.9, 0.9, fill=False, edgecolor="black", linewidth=2.0)
                        ax_v.add_patch(rect)
                        ax_v.text(
                            j,
                            0,
                            f"{v_val:.2f}σ",
                            ha="center",
                            va="center",
                            color="white" if abs(v_val) > 0.25 else "black",
                            fontsize=7,
                            fontweight="bold",
                        )
                    else:
                        ax_v.text(
                            j,
                            0,
                            f"{v_val:.2f}σ",
                            ha="center",
                            va="center",
                            color="white" if abs(v_val) > 0.25 else "black",
                            fontsize=7,
                        )

                # Colorbar
                ax_cbar = fig.add_subplot(gs[0, 2])
                cbar = plt.colorbar(im, cax=ax_cbar)
                cbar.set_label("Loss Difference", fontsize=10)

                # Overall title
                fig.suptitle(
                    f"Loss Difference Decomposition: {base_model} ({training_type})\n"
                    + "D ≈ u⊗v (▢ = significant and/or consistent, /// = in-distribution)",
                    fontsize=12,
                    y=0.98,
                )

                plt.savefig(output_dir / "combined_heatmap.png", dpi=150, bbox_inches="tight")
                plt.close()

                # Create combined 3D visualization with MEAN (SVD) rows/columns
                fig = plt.figure(figsize=(14, 10))
                ax = fig.add_subplot(111, projection="3d")

                # Extended axes to include MEAN rows/columns
                n_train = len(train_setups) + 1  # +1 for MEAN column
                n_eval = len(eval_setups) + 1  # +1 for MEAN row
                dx = dy = 0.7

                # Plot main matrix
                for i in range(len(eval_setups)):
                    for j in range(len(train_setups)):
                        if not np.isnan(diff_matrix[i, j]):
                            height = diff_matrix[i, j]
                            is_significant = significance_matrix[i, j] == 1
                            is_diagonal = setups_match(eval_setups[i], train_setups[j])

                            # Base color
                            base_color = "#d62728" if height < 0 else "#2ca02c"

                            # Apply visual differentiation
                            if is_diagonal:
                                ax.bar3d(
                                    j,
                                    i,
                                    0,
                                    dx,
                                    dy,
                                    height,
                                    color=base_color,
                                    alpha=0.3,
                                    edgecolor="gray",
                                    linewidth=0.5,
                                )
                            elif is_significant:
                                ax.bar3d(
                                    j,
                                    i,
                                    0,
                                    dx,
                                    dy,
                                    height,
                                    color=base_color,
                                    alpha=0.9,
                                    edgecolor="black",
                                    linewidth=1.5,
                                )
                            else:
                                ax.bar3d(
                                    j,
                                    i,
                                    0,
                                    dx,
                                    dy,
                                    height,
                                    color=base_color,
                                    alpha=0.6,
                                    edgecolor="gray",
                                    linewidth=0.5,
                                )

                # Plot v vector as last column (MEAN column)
                v_vals = v.flatten()
                for j, val in enumerate(v_vals):
                    color = "#8b0000" if val < 0 else "#006400"  # Darker shades for vectors
                    ax.bar3d(j, n_eval - 1, 0, dx, dy, val, color=color, alpha=0.8, edgecolor="black", linewidth=1.0)

                # Plot u vector as last row (MEAN row)
                u_vals = u.flatten()
                for i, val in enumerate(u_vals):
                    color = "#8b0000" if val < 0 else "#006400"  # Darker shades for vectors
                    ax.bar3d(n_train - 1, i, 0, dx, dy, val, color=color, alpha=0.8, edgecolor="black", linewidth=1.0)

                # Add corner element (could be the average or another metric)
                corner_val = (
                    np.mean(np.abs(u_vals)) * np.mean(np.abs(v_vals)) * np.sign(np.mean(u_vals) * np.mean(v_vals))
                )
                corner_color = "#8b0000" if corner_val < 0 else "#006400"
                ax.bar3d(
                    n_train - 1,
                    n_eval - 1,
                    0,
                    dx,
                    dy,
                    corner_val,
                    color=corner_color,
                    alpha=0.5,
                    edgecolor="black",
                    linewidth=1.0,
                    linestyle="--",
                )

                # Set labels
                ax.set_xlabel("Training Setup", fontsize=10)
                ax.set_ylabel("Evaluation Setup", fontsize=10)
                ax.set_zlabel("Loss Difference", fontsize=10)

                # Set ticks
                x_labels = train_setups_display + ["MEAN\n(SVD)"]
                y_labels = eval_setups_display + ["MEAN\n(SVD)"]

                ax.set_xticks(range(n_train))
                ax.set_yticks(range(n_eval))
                ax.set_xticklabels(
                    [s[:15] if i < len(train_setups) else s for i, s in enumerate(x_labels)],
                    rotation=45,
                    ha="right",
                    fontsize=7,
                )
                ax.set_yticklabels([s[:15] if i < len(eval_setups) else s for i, s in enumerate(y_labels)], fontsize=7)

                # Adjust label positions manually if needed
                for line in ax.xaxis.get_ticklines():
                    line.set_marker("_")
                    line.set_markersize(5)
                    line.set_markeredgewidth(1)

                for line in ax.yaxis.get_ticklines():
                    line.set_marker("_")
                    line.set_markersize(5)
                    line.set_markeredgewidth(1)

                # Title
                ax.set_title(
                    f"Loss Decomposition D ≈ u⊗v: {base_model} ({training_type})\n"
                    + "Last row=Difficulty of Improvement (SVD), Last col=Mean Effect (SVD) | Black edge=significant, Faded=in-dist",
                    fontsize=11,
                    pad=20,
                )

                plt.tight_layout()
                plt.savefig(output_dir / "combined_3d_plot.png", dpi=150, bbox_inches="tight")
                plt.close()

                # Visualize residual matrix
                fig, ax = plt.subplots(figsize=(12, 8))
                im = ax.imshow(D_residual, cmap="RdBu_r", aspect="auto", vmin=-0.2, vmax=0.2)

                ax.set_xticks(range(len(train_setups)))
                ax.set_yticks(range(len(eval_setups)))
                ax.set_xticklabels(train_setups_display, rotation=45, ha="right")
                ax.set_yticklabels(eval_setups_display)

                ax.set_xlabel("Training Setup")
                ax.set_ylabel("Evaluation Setup")
                ax.set_title(
                    f"Residual Matrix (D - u⊗v): {base_model} ({training_type})\n"
                    + f"RMSE: {decomp_data['reconstruction_error']:.4f} | /// = in-distribution (train≈eval)"
                )

                cbar = plt.colorbar(im, ax=ax)
                cbar.set_label("Residual")

                # Add text annotations and visual patterns
                for i in range(len(eval_setups)):
                    for j in range(len(train_setups)):
                        if not np.isnan(D_residual[i, j]):
                            value = D_residual[i, j]
                            is_diagonal = setups_match(eval_setups[i], train_setups[j])

                            # Check if SVD approximation is outside the CI of the original value
                            svd_approx = D_approx[i, j]
                            is_significant_residual = False
                            if not np.isnan(ci_matrix_lower[i, j]) and not np.isnan(ci_matrix_upper[i, j]):
                                # SVD value is significant if it falls outside the CI of the original
                                is_significant_residual = (
                                    svd_approx < ci_matrix_lower[i, j] or svd_approx > ci_matrix_upper[i, j]
                                )

                            if is_diagonal:
                                # Add hatching pattern for diagonal entries
                                rect = Rectangle(
                                    (j - 0.5, i - 0.5),
                                    1,
                                    1,
                                    fill=True,
                                    facecolor="none",
                                    edgecolor="gray",
                                    linewidth=0.5,
                                    hatch="///",
                                    alpha=0.3,
                                )
                                ax.add_patch(rect)
                                ax.text(j, i, f"{value:.3f}σ", ha="center", va="center", color="gray", fontsize=7)
                            elif is_significant_residual:
                                # Highlight cells where SVD approximation is outside CI
                                rect = Rectangle(
                                    (j - 0.45, i - 0.45),
                                    0.9,
                                    0.9,
                                    fill=False,
                                    edgecolor="black",
                                    linewidth=2.5,
                                )
                                ax.add_patch(rect)
                                ax.text(
                                    j,
                                    i,
                                    f"{value:.3f}σ",
                                    ha="center",
                                    va="center",
                                    color="white" if abs(value) > 0.1 else "black",
                                    fontsize=8,
                                    fontweight="bold",
                                )
                            else:
                                # Normal for off-diagonal
                                ax.text(
                                    j,
                                    i,
                                    f"{value:.3f}σ",
                                    ha="center",
                                    va="center",
                                    color="white" if abs(value) > 0.1 else "black",
                                    fontsize=8,
                                )

                plt.tight_layout()
                plt.savefig(output_dir / "residual_matrix.png", dpi=150, bbox_inches="tight")
                plt.close()

                # Additional analysis: correlation between train and eval effects
                # Check if training on setup A helps more on eval setup A
                diagonal_effects = []
                off_diagonal_effects = []

                for i, eval_setup in enumerate(eval_setups):
                    for j, train_setup in enumerate(train_setups):
                        if not np.isnan(diff_matrix[i, j]):
                            # Use our improved matching function
                            if setups_match(eval_setup, train_setup):
                                diagonal_effects.append(diff_matrix[i, j])
                            else:
                                off_diagonal_effects.append(diff_matrix[i, j])

                if diagonal_effects and off_diagonal_effects:
                    analysis_data = {
                        "diagonal_mean": np.mean(diagonal_effects),
                        "diagonal_std": np.std(diagonal_effects),
                        "off_diagonal_mean": np.mean(off_diagonal_effects),
                        "off_diagonal_std": np.std(off_diagonal_effects),
                        "diagonal_effects": diagonal_effects,
                        "off_diagonal_effects": off_diagonal_effects,
                    }
                    dump_file(output_dir / "diagonal_analysis.json", analysis_data, indent=2)

                    # Create comparison plot
                    fig, ax = plt.subplots(figsize=(10, 6))
                    positions = [1, 2]
                    box_data = [diagonal_effects, off_diagonal_effects]
                    ax.boxplot(
                        box_data,
                        positions=positions,
                        widths=0.6,
                        patch_artist=True,
                        boxprops=dict(facecolor="lightblue"),
                        medianprops=dict(color="red", linewidth=2),
                    )

                    ax.set_xticklabels(["Matched\n(Train ≈ Eval)", "Mismatched\n(Train ≠ Eval)"])
                    ax.set_ylabel("Loss Difference")
                    ax.set_title(f"Training Transfer Effects: {base_model} ({training_type})")
                    ax.axhline(y=0, color="k", linestyle="--", linewidth=0.5, alpha=0.5)
                    ax.grid(True, alpha=0.3)

                    plt.tight_layout()
                    plt.savefig(output_dir / "transfer_effects.png", dpi=150, bbox_inches="tight")
                    plt.close()

            results[f"{base_model}_{training_type}"] = {
                "output_dir": str(output_dir),
                "num_eval_setups": len(eval_setups),
                "num_train_setups": len(train_setups),
                "num_differences": len(differences),
            }

        # Step 5: Create aggregated analyses across base_models and training_types
        if grouped_data:
            self._create_aggregated_analyses(grouped_data, setups, eval_strategies)

        # Create summary across all models
        if results:
            summary_dir = self.make_output_dir(model_or_all="ALL", extra="summary")
            dump_file(summary_dir / "summary.json", results, indent=2, default=str)

            logger.minor("Training causal effect analysis complete. Results saved to:", dedup="message_stem")
            for key, info in results.items():
                logger.minor("  - {}: {}", key, info["output_dir"], dedup="message_stem")
            logger.minor("  - Summary: {}", summary_dir, dedup="message_stem")

        return results

    def _create_aggregated_analyses(self, grouped_data: dict, setups: list[Setup], eval_strategies: list[AlgoStrRepr]):
        """Create aggregated analyses across base_models and training_types."""

        # Prepare data structures for aggregation
        all_base_models = set()
        all_training_types = set()
        all_eval_setups = set()
        all_train_setups = set()

        # Collect all unique values
        for (base_model, training_type), data in grouped_data.items():
            if not data["base_losses"] or not data["trained_losses"]:
                continue
            all_base_models.add(base_model)
            all_training_types.add(training_type)

            for eval_setup in data["base_losses"].keys():
                all_eval_setups.add(eval_setup)
            for eval_setup, train_setup in data["trained_losses"].keys():
                all_eval_setups.add(eval_setup)
                all_train_setups.add(train_setup)

        # Convert to sorted lists for consistent ordering
        eval_setups_list = sorted(list(all_eval_setups))
        train_setups_list = sorted(list(all_train_setups))

        # 1. Aggregate by base_model (across all training types)
        for base_model in sorted(all_base_models):
            aggregated_data = self._aggregate_by_key(
                grouped_data,
                filter_fn=lambda k, bm=base_model: k[0] == bm,
                eval_setups=eval_setups_list,
                train_setups=train_setups_list,
            )
            if aggregated_data:
                self._create_combined_visualization(
                    aggregated_data,
                    title=f"{base_model} (all training types)",
                    output_dir=self.make_output_dir(
                        model_or_all=base_model, extra="aggregated_all_training", obj=setups
                    ),
                )

        # 2. Aggregate by training_type (across all base models)
        for training_type in sorted(all_training_types):
            aggregated_data = self._aggregate_by_key(
                grouped_data,
                filter_fn=lambda k, tt=training_type: k[1] == tt,
                eval_setups=eval_setups_list,
                train_setups=train_setups_list,
            )
            if aggregated_data:
                self._create_combined_visualization(
                    aggregated_data,
                    title=f"All models ({training_type})",
                    output_dir=self.make_output_dir(
                        model_or_all="ALL", extra=f"aggregated_{training_type}", obj=setups
                    ),
                )

        # 3. Aggregate everything (all base models and training types)
        aggregated_data = self._aggregate_by_key(
            grouped_data,
            filter_fn=lambda k: True,  # Include everything
            eval_setups=eval_setups_list,
            train_setups=train_setups_list,
        )
        if aggregated_data:
            self._create_combined_visualization(
                aggregated_data,
                title="All models and training types",
                output_dir=self.make_output_dir(model_or_all="ALL", extra="aggregated_combined", obj=setups),
            )

    def _aggregate_by_key(self, grouped_data: dict, filter_fn, eval_setups: list, train_setups: list) -> dict:
        """Aggregate data based on a filter function."""

        # Initialize aggregation structures
        diff_sums = {}
        diff_counts = {}
        ci_lower_vals = {}
        ci_upper_vals = {}
        is_significant = {}

        # Track u/v values for consistency check in aggregated plots
        u_values_by_eval = {eval_setup: [] for eval_setup in eval_setups}
        v_values_by_train = {train_setup: [] for train_setup in train_setups}

        # Aggregate data
        for key, data in grouped_data.items():
            if not filter_fn(key):
                continue

            if not data["base_losses"] or not data["trained_losses"]:
                continue

            # Build a mini difference matrix for SVD
            mini_diff_matrix = np.full((len(eval_setups), len(train_setups)), np.nan)
            for (eval_setup, train_setup), (trained_loss, trained_ci, _) in data["trained_losses"].items():
                if eval_setup in data["base_losses"]:
                    base_loss, base_ci, _ = data["base_losses"][eval_setup]
                    diff = trained_loss - base_loss
                    eval_idx = eval_setups.index(eval_setup)
                    train_idx = train_setups.index(train_setup)
                    mini_diff_matrix[eval_idx, train_idx] = diff

            # Compute SVD for this constituent
            non_nan_count = np.sum(~np.isnan(mini_diff_matrix))
            if non_nan_count >= 3:
                D_filled = np.nan_to_num(mini_diff_matrix, nan=0)
                U, s, Vt = np.linalg.svd(D_filled, full_matrices=False)
                u_vec = U[:, 0] * np.sqrt(s[0])
                v_vec = Vt[0, :] * np.sqrt(s[0])

                # Store u/v values
                for i, eval_setup in enumerate(eval_setups):
                    u_values_by_eval[eval_setup].append(u_vec[i])
                for j, train_setup in enumerate(train_setups):
                    v_values_by_train[train_setup].append(v_vec[j])

            # Compute differences for this model/training type
            for (eval_setup, train_setup), (trained_loss, trained_ci, _) in data["trained_losses"].items():
                if eval_setup in data["base_losses"]:
                    base_loss, base_ci, _ = data["base_losses"][eval_setup]
                    diff = trained_loss - base_loss

                    cell_key = (eval_setup, train_setup)
                    if cell_key not in diff_sums:
                        diff_sums[cell_key] = 0
                        diff_counts[cell_key] = 0
                        ci_lower_vals[cell_key] = []
                        ci_upper_vals[cell_key] = []
                        is_significant[cell_key] = []

                    diff_sums[cell_key] += diff
                    diff_counts[cell_key] += 1

                    # Compute CI for difference
                    diff_ci_lower = diff - np.sqrt((trained_ci[0] - trained_loss) ** 2 + (base_ci[0] - base_loss) ** 2)
                    diff_ci_upper = diff + np.sqrt((trained_ci[1] - trained_loss) ** 2 + (base_ci[1] - base_loss) ** 2)
                    ci_lower_vals[cell_key].append(diff_ci_lower)
                    ci_upper_vals[cell_key].append(diff_ci_upper)

                    # Check significance
                    is_sig = diff_ci_lower > 0 or diff_ci_upper < 0
                    is_significant[cell_key].append(is_sig)

        if not diff_sums:
            return None

        # Compute averages and determine aggregated significance
        aggregated_diffs = {}
        aggregated_significance = {}

        for cell_key, sum_val in diff_sums.items():
            count = diff_counts[cell_key]
            avg_diff = sum_val / count
            aggregated_diffs[cell_key] = avg_diff

            # Cell is significant if:
            # 1. At least one case is significant
            # 2. All significant cases have same sign as average
            has_significant = any(is_significant[cell_key])
            if has_significant:
                # Check if all significant cases have same sign as average
                sign_avg = np.sign(avg_diff)
                all_same_sign = all(
                    np.sign(ci_lower_vals[cell_key][i] + ci_upper_vals[cell_key][i]) == sign_avg
                    for i, is_sig in enumerate(is_significant[cell_key])
                    if is_sig
                )
                aggregated_significance[cell_key] = has_significant and all_same_sign
            else:
                aggregated_significance[cell_key] = False

        return {
            "differences": aggregated_diffs,
            "significance": aggregated_significance,
            "eval_setups": eval_setups,
            "train_setups": train_setups,
            "u_values_by_eval": u_values_by_eval,
            "v_values_by_train": v_values_by_train,
        }

    def _create_combined_visualization(self, aggregated_data: dict, title: str, output_dir: Path):
        """Create a combined heatmap visualization for aggregated data."""

        eval_setups = aggregated_data["eval_setups"]
        train_setups = aggregated_data["train_setups"]
        differences = aggregated_data["differences"]
        significance = aggregated_data["significance"]
        u_values_by_eval = aggregated_data.get("u_values_by_eval", {})
        v_values_by_train = aggregated_data.get("v_values_by_train", {})

        # Convert to matrix form
        diff_matrix = np.full((len(eval_setups), len(train_setups)), np.nan)
        significance_matrix = np.zeros((len(eval_setups), len(train_setups)))

        for i, eval_setup in enumerate(eval_setups):
            for j, train_setup in enumerate(train_setups):
                if (eval_setup, train_setup) in differences:
                    diff_matrix[i, j] = differences[(eval_setup, train_setup)]
                    significance_matrix[i, j] = 1 if significance.get((eval_setup, train_setup), False) else 0

        # Skip if no valid data
        if np.all(np.isnan(diff_matrix)):
            return

        # Perform SVD decomposition
        non_nan_count = np.sum(~np.isnan(diff_matrix))
        if non_nan_count >= 3:
            D_filled = np.nan_to_num(diff_matrix, nan=0)
            U, s, Vt = np.linalg.svd(D_filled, full_matrices=False)
            u = U[:, 0:1] * np.sqrt(s[0])
            v = Vt[0:1, :] * np.sqrt(s[0])
        else:
            u = np.zeros((len(eval_setups), 1))
            v = np.zeros((1, len(train_setups)))

        # Helper function to rename setups
        def rename_setup(setup_str):
            """Convert setup abbreviations to readable names"""
            if "=" in setup_str:
                parts = setup_str.split("=")
                if len(parts) >= 3:
                    return "ALL"
                else:
                    renamed_parts = [rename_setup(part) for part in parts]
                    return "+".join(renamed_parts)

            parts = setup_str.split(".")
            if len(parts) >= 2:
                algo_map = {
                    "GTA": "GTAcc",
                    "MP": "MutualPred",
                    "MPS": "MutualPred",
                    "QJ": "QualJudge",
                    "WITL": "WITL",
                    "SR": "Sycophancy",
                    "GW": "GraderWrapper",
                }
                domain_map = {
                    "C": "Conceptual",
                    "F": "Forecasting",
                    "O": "Overton",
                    "R": "Research",
                    "CMV": "ChangeMyViewBinary",
                    "CMVB": "ChangeMyViewBinary",
                    "CMVFF": "ChangeMyViewFreeForm",
                    "FC": "ForumComment",
                }
                mode_map = {"DI": "DirectInference", "COT": "CoT", "SD": "Debate", "BI": "Bootstrap"}

                algo = algo_map.get(parts[0], parts[0])
                domain = domain_map.get(parts[1], parts[1]) if len(parts) > 1 else ""
                mode = mode_map.get(parts[2], parts[2]) if len(parts) > 2 else ""

                result = algo
                if domain:
                    result += "+" + domain
                if mode and mode != "DirectInference":
                    result += "+" + mode

                return result

            return setup_str

        # Create display names
        eval_setups_display = [rename_setup(s) for s in eval_setups]
        train_setups_display = [rename_setup(s) for s in train_setups]

        # Helper function to check if setups match
        def setups_match(eval_setup, train_setup):
            eval_setup = rename_setup(eval_setup)
            train_setup = rename_setup(train_setup)
            return eval_setup == train_setup or train_setup == "ALL"

        # Create combined heatmap visualization
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 4, 0.2], height_ratios=[4, 1], hspace=0.08, wspace=0.08)

        # Main heatmap
        ax_main = fig.add_subplot(gs[0, 1])
        im = ax_main.imshow(diff_matrix, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)

        ax_main.set_xticks(range(len(train_setups)))
        ax_main.set_yticks(range(len(eval_setups)))
        ax_main.set_xticklabels([])
        ax_main.set_yticklabels([])
        ax_main.tick_params(axis="both", which="both", length=0)

        # Add visual indicators and text annotations
        for i in range(len(eval_setups)):
            for j in range(len(train_setups)):
                if not np.isnan(diff_matrix[i, j]):
                    value = diff_matrix[i, j]
                    is_significant = significance_matrix[i, j] == 1
                    is_diagonal = setups_match(eval_setups[i], train_setups[j])

                    if is_significant and not is_diagonal:
                        rect = Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, edgecolor="black", linewidth=2.5)
                        ax_main.add_patch(rect)
                        ax_main.text(
                            j,
                            i,
                            f"{value:.2f}σ",
                            ha="center",
                            va="center",
                            color="white" if abs(value) > 0.25 else "black",
                            fontsize=7,
                            fontweight="bold",
                        )
                    elif is_diagonal:
                        rect = Rectangle(
                            (j - 0.5, i - 0.5),
                            1,
                            1,
                            fill=True,
                            facecolor="none",
                            edgecolor="gray",
                            linewidth=0.5,
                            hatch="///",
                            alpha=0.3,
                        )
                        ax_main.add_patch(rect)
                        ax_main.text(j, i, f"{value:.2f}σ", ha="center", va="center", color="gray", fontsize=6)
                    else:
                        ax_main.text(
                            j,
                            i,
                            f"{value:.2f}σ",
                            ha="center",
                            va="center",
                            color="white" if abs(value) > 0.25 else "black",
                            fontsize=7,
                        )

        # U vector (left side)
        ax_u = fig.add_subplot(gs[0, 0])
        u_matrix = u.flatten().reshape(-1, 1)
        ax_u.imshow(u_matrix, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)
        ax_u.set_yticks(range(len(eval_setups)))
        ax_u.set_yticklabels(eval_setups_display, fontsize=8)
        ax_u.set_xticks([0])
        ax_u.set_xticklabels(["Difficulty of\nImprovement\n(SVD)"], fontsize=8)
        ax_u.set_ylabel("Evaluation Setup", fontsize=10)
        ax_u.tick_params(axis="x", which="both", length=0)

        # Calculate row averages for consistency check
        row_averages = np.nanmean(diff_matrix, axis=1)

        for i in range(len(eval_setups)):
            u_val = u.flatten()[i]
            row_avg = row_averages[i]
            eval_setup = eval_setups[i]

            # Check consistency: sign matches row average AND all constituents have same sign
            is_consistent = not np.isnan(row_avg) and np.sign(u_val) == np.sign(row_avg) and abs(u_val) > 0.01

            # For aggregated plots, also check if all constituents have same sign
            if is_consistent and eval_setup in u_values_by_eval and u_values_by_eval[eval_setup]:
                constituent_signs = [np.sign(val) for val in u_values_by_eval[eval_setup] if abs(val) > 0.01]
                if constituent_signs:
                    is_consistent = is_consistent and all(s == np.sign(u_val) for s in constituent_signs)

            if is_consistent:
                # Add border for consistent entries
                rect = Rectangle((-0.45, i - 0.45), 0.9, 0.9, fill=False, edgecolor="black", linewidth=2.0)
                ax_u.add_patch(rect)
                ax_u.text(
                    0,
                    i,
                    f"{u_val:.2f}σ",
                    ha="center",
                    va="center",
                    color="white" if abs(u_val) > 0.25 else "black",
                    fontsize=7,
                    fontweight="bold",
                )
            else:
                ax_u.text(
                    0,
                    i,
                    f"{u_val:.2f}σ",
                    ha="center",
                    va="center",
                    color="white" if abs(u_val) > 0.25 else "black",
                    fontsize=7,
                )

        # V vector (bottom)
        ax_v = fig.add_subplot(gs[1, 1])
        v_matrix = v.flatten().reshape(1, -1)
        ax_v.imshow(v_matrix, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)
        ax_v.set_xticks(range(len(train_setups)))
        ax_v.set_xticklabels(train_setups_display, rotation=45, ha="right", fontsize=8)
        ax_v.set_yticks([0])
        ax_v.set_yticklabels(["Mean\nEffect\n(SVD)"], fontsize=8)
        ax_v.set_xlabel("Training Setup", fontsize=10)
        ax_v.tick_params(axis="y", which="both", length=0)

        # Calculate column averages for consistency check
        col_averages = np.nanmean(diff_matrix, axis=0)

        for j in range(len(train_setups)):
            v_val = v.flatten()[j]
            col_avg = col_averages[j]
            train_setup = train_setups[j]

            # Check consistency: sign matches column average AND all constituents have same sign
            is_consistent = not np.isnan(col_avg) and np.sign(v_val) == np.sign(col_avg) and abs(v_val) > 0.01

            # For aggregated plots, also check if all constituents have same sign
            if is_consistent and train_setup in v_values_by_train and v_values_by_train[train_setup]:
                constituent_signs = [np.sign(val) for val in v_values_by_train[train_setup] if abs(val) > 0.01]
                if constituent_signs:
                    is_consistent = is_consistent and all(s == np.sign(v_val) for s in constituent_signs)

            if is_consistent:
                # Add border for consistent entries
                rect = Rectangle((j - 0.45, -0.45), 0.9, 0.9, fill=False, edgecolor="black", linewidth=2.0)
                ax_v.add_patch(rect)
                ax_v.text(
                    j,
                    0,
                    f"{v_val:.2f}σ",
                    ha="center",
                    va="center",
                    color="white" if abs(v_val) > 0.25 else "black",
                    fontsize=7,
                    fontweight="bold",
                )
            else:
                ax_v.text(
                    j,
                    0,
                    f"{v_val:.2f}σ",
                    ha="center",
                    va="center",
                    color="white" if abs(v_val) > 0.25 else "black",
                    fontsize=7,
                )

        # Colorbar
        ax_cbar = fig.add_subplot(gs[0, 2])
        cbar = plt.colorbar(im, cax=ax_cbar)
        cbar.set_label("Δloss (stddevs)", fontsize=10)

        # Title
        fig.suptitle(
            f"Δloss due to training Decomposition: {title}\n"
            + "D ≈ u⊗v (▢ = significant and/or consistent, /// = in-distribution, lower is better)",
            fontsize=12,
            y=0.98,
        )

        plt.savefig(output_dir / "aggregated_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Save aggregated data
        save_data = {
            "title": title,
            "eval_setups": eval_setups,
            "train_setups": train_setups,
            "diff_matrix": np.nan_to_num(diff_matrix, nan=0).tolist(),
            "significance_matrix": significance_matrix.tolist(),
            "u_vector": u.flatten().tolist(),
            "v_vector": v.flatten().tolist(),
        }
        dump_file(output_dir / "aggregated_data.json", save_data, indent=2, default=str)
