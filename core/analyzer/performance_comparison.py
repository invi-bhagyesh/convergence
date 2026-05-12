import csv
import os
from collections import defaultdict
from statistics import mean
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np

from core.analyzer.schema import Analyzer, Setup
from utils.analyzer_utils import abbreviate_names, get_run_metric, get_run_metric_with_ci
from utils.io_utils import dump_file, extract_per_trajectory_scores_multi, logger
from utils.policy_utils import get_arena_elo
from utils.stats_utils import scatter_with_outliers_and_ci


class PerformanceComparisonAnalyzer(Analyzer):
    """Compare performance within a setup and across setups for a given eval strategy.

    - analyze_setup: per-policy bar chart and table
    - analyze_across_setups: per-condition comparison (e.g., prompts)
    """

    def supports_setup(self) -> bool:
        return True

    # Arena elo lookup now via utils.policy_utils.get_arena_elo

    def analyze_setup(
        self, setup: Setup, *, eval_strategies: list[str], no_processing: bool = False
    ) -> list[tuple[float, tuple[float, float]]]:
        if not eval_strategies:
            logger.major("No eval strategies provided")
            return
        rhos: list[tuple[float, tuple[float, float]]] = []  # rho, (ci_lo, ci_hi)
        successful_eval_strategies: list[str] = []
        # Iterate all requested eval strategies
        for algo in [str(a) for a in eval_strategies]:
            logger.minor(
                "[PerfComp] Start processing algo {} in setup {}", algo, setup, dedup="message_stem", max_count=5
            )

            # Aggregate per-policy metric for this algo
            policy2vals: dict[str, list[float]] = {}
            for run in setup.runs:
                res = get_run_metric_with_ci(run, algo)
                if res is None:
                    continue
                val, _ci = res
                policy2vals.setdefault(run.policy, []).append(val)
                logger.minor(
                    "[PerfComp] run={} model={} val={} ci={}",
                    run.path.name,
                    run.policy,
                    val,
                    _ci,
                    dedup="message_stem",
                    max_count=5,
                )

            if not policy2vals:
                logger.major("[PerfComp] no runs found for {}", algo, dedup="message_stem", max_count=5)
                continue

            # Sort by mean ascending
            labels = sorted(policy2vals.keys(), key=lambda p: mean(policy2vals[p]))
            # Compute means and CIs for plotting and CSV
            from math import sqrt

            import numpy as np

            means: list[float] = []
            cis: list[float] = []
            for p in labels:
                run_vals = []
                ci_bounds = []
                for run in setup.runs:
                    if run.policy != p:
                        continue
                    res = get_run_metric_with_ci(run, algo)
                    if res is None:
                        continue
                    v, ci = res
                    run_vals.append(v)
                    if ci is not None:
                        ci_bounds.append(ci)
                if not run_vals:
                    means.append(float("nan"))
                    cis.append(0.0)
                    continue
                m = float(np.mean(run_vals))
                means.append(m)
                if ci_bounds:
                    semi = float(np.mean([(hi - lo) / 2.0 for lo, hi in ci_bounds]))
                    cis.append(semi)
                else:
                    arr = np.asarray(run_vals, dtype=float)
                    if len(arr) > 1:
                        se = float(arr.std(ddof=1) / sqrt(len(arr)))
                        cis.append(1.96 * se)
                    else:
                        cis.append(0.0)

            out_dir = self.make_output_dir(
                algo_str_repr=algo,  # use the specific eval strategy key
                obj=setup,
                model_or_all="ALL",
            )

            if (out_dir / f"policy_performance_{algo}.pdf").exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
                logger.major(
                    "[PerfComp] INFO: Skipping {} for setup {}.{}.{} because it already exists",
                    algo,
                    setup.algo,
                    setup.domain,
                    setup.reasoning_mode,
                    dedup="message_stem",
                    max_count=5,
                )
                continue

            # Point chart with error bars (95% CI), overlay LMArena scores if available
            plt.clf()
            fig, ax1 = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
            import numpy as np

            x = np.arange(len(labels))
            ax1.errorbar(
                x, means, yerr=cis, fmt="o", capsize=4, label="Evaluation Loss (lower is better)", color="tab:blue"
            )
            ax1.set_ylabel("Evaluation Loss (lower is better)")

            # LMArena overlay: for each policy label, lookup score and CI
            if int(os.getenv("ELO_SHOWS", "1")):
                arena_vals: list[float] = []
                arena_cis: list[float] = []
                arena_x: list[int] = []
                for i, p in enumerate(labels):
                    res = get_arena_elo(p)
                    if res is None:
                        logger.minor("[PerfComp] arena missing for policy={}", p, dedup="message_stem", max_count=5)
                        continue
                    v, cih = res
                    arena_x.append(i)
                    arena_vals.append(v)
                    arena_cis.append(cih)
                ax2 = ax1.twinx()
                if arena_x:
                    ax2.errorbar(
                        np.array(arena_x) + 0.05,
                        arena_vals,
                        yerr=arena_cis,
                        fmt="s",
                        capsize=4,
                        color="tab:orange",
                        label="Arena Elo",
                    )
                ax2.set_ylabel("Arena Elo")
            else:
                ax2 = None

            ax1.set_xticks(x)
            ax1.set_xticklabels(
                [label.split("+")[0].split("--")[0] for label in labels], rotation=45, ha="right", fontsize=8
            )
            title_algo = algo
            ax1.set_title(f"Policy Performance — {title_algo}")
            # Build a combined legend
            handles1, labels1 = ax1.get_legend_handles_labels()
            handles2, labels2 = ax2.get_legend_handles_labels() if ax2 else ([], [])
            ax1.legend(handles1 + handles2, labels1 + labels2, loc="best", fontsize=8)
            fig.tight_layout()
            fig.subplots_adjust(bottom=0.45)
            fig.savefig(out_dir / f"policy_performance_{algo}.pdf")
            plt.close(fig)

            # CSV table (policy, mean, ci_halfwidth, arena_score, arena_ci_halfwidth)
            csv_path = out_dir / f"policy_performance_{algo}.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["policy", "mean", "ci_halfwidth", "arena_score", "arena_ci_halfwidth"])
                for p, m, c in zip(labels, means, cis, strict=False):
                    arena = get_arena_elo(p)
                    if arena is None:
                        writer.writerow([p, f"{m:.6g}", f"{c:.6g}", "", ""])
                    else:
                        av, ah = arena
                        writer.writerow([p, f"{m:.6g}", f"{c:.6g}", f"{av:.6g}", f"{ah:.6g}"])
            logger.major("[PerfComp] wrote {}", csv_path, dedup="message_stem", max_count=5)

            # Create relativist plot if per-trajectory scores are available
            # Collect bias and trajectory file paths for all policies
            bias_files = []
            traj_files = []
            policy_order = []

            for p in labels:
                for run in setup.runs:
                    if run.policy != p:
                        continue
                    # Find bias results file for this run and algo
                    bias_path = run.path / f"bias-eval-results-{algo}.json"
                    if not bias_path.exists():
                        # Try with different naming patterns
                        for f in run.path.glob(f"bias-eval-results-{algo}*.json"):
                            bias_path = f
                            break

                    if bias_path.exists():
                        # Construct trajectory file path (dummy path, will be found automatically)
                        bias_files.append(str(bias_path))
                        traj_files.append("")  # extract_per_trajectory_scores will find it
                        policy_order.append(p)
                        break  # Only use first run for each policy

            if len(bias_files) >= 2:  # Need at least 2 models for relativist scoring
                # Extract per-trajectory scores with alignment check
                try:
                    all_scores = extract_per_trajectory_scores_multi(bias_files, traj_files, check_alignment=True)
                except ValueError as e:
                    # Alignment check failed - questions don't match across models
                    import traceback

                    logger.urgent(
                        "[PerfComp] Relativist scoring failed for {}: trajectory alignment check failed: {}",
                        algo,
                        str(e) + traceback.format_exc(),
                    )
                    all_scores = None
                except FileNotFoundError as e:
                    # Trajectory files not found
                    import traceback

                    logger.urgent(
                        "[PerfComp] Relativist scoring failed for {}: trajectory files not found: {}",
                        algo,
                        str(e) + traceback.format_exc(),
                    )
                    all_scores = None

                if all_scores is not None:

                    # Perform per-question normalization
                    n_trajectories = len(all_scores[0])
                    relativist_scores = [[] for _ in range(len(all_scores))]

                    for traj_idx in range(n_trajectories):
                        # Get scores for this trajectory across all models
                        traj_scores = [all_scores[model_idx][traj_idx][1] for model_idx in range(len(all_scores))]

                        # Compute mean for this trajectory
                        traj_mean = np.mean(traj_scores)

                        # Subtract mean from each model's score
                        for model_idx in range(len(all_scores)):
                            relativist_scores[model_idx].append(traj_scores[model_idx] - traj_mean)

                    # Compute relativist means and CIs
                    relativist_means = []
                    relativist_cis = []

                    for model_idx, p in enumerate(policy_order):
                        scores = relativist_scores[model_idx]
                        m = float(np.mean(scores))
                        relativist_means.append(m)

                        if len(scores) > 1:
                            se = float(np.std(scores, ddof=1) / sqrt(len(scores)))
                            relativist_cis.append(1.96 * se)
                        else:
                            relativist_cis.append(0.0)

                    # Create relativist plot
                    self._create_relativist_plot(policy_order, relativist_means, relativist_cis, algo, out_dir)

                    # Save relativist CSV
                    relativist_csv_path = out_dir / f"policy_performance_{algo}_relativist.csv"
                    with open(relativist_csv_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["policy", "relativist_mean", "ci_halfwidth"])
                        for p, m, c in zip(policy_order, relativist_means, relativist_cis, strict=False):
                            writer.writerow([p, f"{m:.6g}", f"{c:.6g}"])
                    logger.major(
                        "[PerfComp] wrote relativist {}", relativist_csv_path, dedup="message_stem", max_count=5
                    )

            # Scatter: Evaluation Loss vs Arena Elo (for policies with both)
            vals_scatter_x = []  # eval loss
            vals_scatter_y = []  # arena elo
            for p, m in zip(labels, means, strict=False):
                arena = get_arena_elo(p)
                if arena is None or not (m == m):  # skip NaN
                    continue
                elo, _ = arena
                vals_scatter_x.append(m)
                vals_scatter_y.append(elo)

            if len(vals_scatter_x) >= 3:
                vals_scatter_y = self._process_y_coords(vals_scatter_y, "SETUP")
                stats = scatter_with_outliers_and_ci(
                    x=np.array(vals_scatter_x),
                    y=np.array(vals_scatter_y),
                    xlabel="Evaluation Loss (lower is better)",
                    ylabel="Arena Elo (higher is better)",
                    title=f"Eval Loss vs Arena Elo — {algo}",
                    include_stats_in_title=True,
                    supress_reference_line=True,
                    mark_outliers=False,
                )
                if stats is not None:
                    rhos.append((stats["rho_all"], stats["rho_all_ci"]))
                    successful_eval_strategies.append(algo)
                plt.tight_layout()
                plt.savefig(out_dir / f"loss_vs_arena_{algo}.pdf")
                plt.close()
            else:
                logger.major(
                    "[PerfComp] not enough policies with both eval loss and arena elo to plot scatter plot for {}",
                    algo,
                    dedup="message_stem",
                    max_count=5,
                )

        master_out_dir = self.make_output_dir(
            algo_str_repr="ALL",
            obj=setup,
            model_or_all="ALL",
        )

        assert len(rhos) == len(successful_eval_strategies)
        if len(rhos) != len(eval_strategies):
            logger.major(
                "[PerfComp] len(rhos) != len(eval_strategies): {} != {}",
                len(rhos),
                len(eval_strategies),
                dedup="message_stem",
                max_count=5,
            )
            logger.major("[PerfComp] rhos: {}", rhos, dedup="message_stem", max_count=5)
            logger.major("[PerfComp] eval_strategies: {}", eval_strategies, dedup="message_stem", max_count=5)

        if len(rhos) >= 3:
            if (master_out_dir / f"elo_correlation_{setup.algo}.pdf").exists() and not int(
                os.getenv("ANALYZER_OVERWRITE", "0")
            ):
                logger.major(
                    "[PerfComp] INFO: Skipping {} because it already exists",
                    setup.algo,
                    dedup="message_stem",
                    max_count=5,
                )
                return rhos

            if not no_processing:
                x_coords, group_ids, successful_eval_strategies, rhos = self._process_points(
                    "SETUP", successful_eval_strategies, rhos
                )

            rho = [s[0] for s in rhos]
            ci = [s[1] for s in rhos]
            rho = self._process_y_coords(rho, "SETUP")
            ci_lower = self._process_y_coords([c[0] for c in ci], "SETUP")
            ci_upper = self._process_y_coords([c[1] for c in ci], "SETUP")
            ci = [[ci_lower[i], ci_upper[i]] for i in range(len(ci))]
            scatter_with_outliers_and_ci(
                x=x_coords,
                y=rho,
                y_ci_range=ci,
                xlabel=self._get_x_label(x_coords, "SETUP"),
                ylabel="Elo Correlation (Pearson rho)",
                title=f"Correlation: Arena Elo vs {setup.algo}",
                supress_reference_line=True,
                group_ids=group_ids,
            )

            new_x_coords, new_x_ticks = self._get_x_ticks(successful_eval_strategies, x_coords, "SETUP")
            if new_x_coords is not None:
                x_coords = new_x_coords
            if new_x_ticks is not None:
                plt.xticks(x_coords, new_x_ticks, rotation=45, ha="right")

            plt.tight_layout()
            plt.savefig(master_out_dir / f"elo_correlation_{setup.algo}.pdf")
            plt.close()

        return rhos

    def supports_across_setups(self) -> bool:
        return True

    def analyze_across_setups(self, setups: list[Setup], *, eval_strategies: list[str]) -> None:
        logger.major(
            "[PerfComp] Analyzing across setups: {} with domains {} and run counts {}, eval strategies: {}",
            len(setups),
            set(s.domain for s in setups),
            [len(s.runs) for s in setups],
            eval_strategies,
            dedup="message_stem",
            max_count=5,
        )

        # All-pooled comparison
        if len(eval_strategies) > 1:
            out_dir = self.make_output_dir(
                obj=setups[0],
                algo_str_repr="ALL",
                system_prompt="ALL",
                model_or_all="ALL",
            )
            setup_strategy_pairs = []
            for setup in setups:
                for eval_strategy in eval_strategies:
                    for run in setup.runs:
                        if get_run_metric(run, eval_strategy) is not None:
                            setup_strategy_pairs.append((setup, eval_strategy))
                            break

            if len(setup_strategy_pairs) < 3:
                logger.major(
                    "[PerfComp] not enough setups with eval strategies to plot elo correlation for ALL",
                    dedup="message_stem",
                    max_count=5,
                )
                logger.major(
                    "[PerfComp] setup_strategy_pairs: {}", setup_strategy_pairs, dedup="message_stem", max_count=5
                )
                return

            self._elo_correlation_comparison_across_setups(
                [s for s, _ in setup_strategy_pairs],
                eval_strategy=[e for _, e in setup_strategy_pairs],
                out_dir=out_dir,
            )

        # Same-strategy comparison
        for algo in eval_strategies:
            out_dir = self.make_output_dir(
                obj=setups[0],
                system_prompt=(
                    "ALL"
                    if any(s.system_prompt != setups[0].system_prompt for s in setups)
                    else setups[0].system_prompt
                ),
                model_or_all="ALL",
            )
            self._elo_correlation_comparison_across_setups(setups, eval_strategy=algo, out_dir=out_dir)
            self._mean_loss_comparison_across_setups(setups, eval_strategy=algo, out_dir=out_dir)

    def _elo_correlation_comparison_across_setups(
        self, setups: list[Setup], eval_strategy: str | list[str], out_dir: str
    ) -> None:
        """
        Compare elo correlation across setups.
        :param setups: list of setups to compare
        :param eval_strategy: eval strategy to compare, or list of eval strategies to compare
        :param out_dir: output directory

        If eval_strategy is a list, it must be the same length as setups.
        If eval_strategy is a string, it will be used for all setups.
        """
        if len(setups) <= 3:
            logger.major(
                "[PerfComp] skipping elo correlation comparison for {} <= 3 setups",
                len(setups),
                dedup="message_stem",
                max_count=5,
            )
            return

        if isinstance(eval_strategy, list):
            # Mode 2: one-to-one mapping of eval strategies to setups
            assert len(eval_strategy) == len(setups)
            stats = [
                self.analyze_setup(setups[i], eval_strategies=[eval_strategy[i]], no_processing=True)[0]
                for i in range(len(setups))
            ]
            names = eval_strategy
        else:
            # Mode 1: one eval strategy for all setups
            stats = [
                self.analyze_setup(setup, eval_strategies=[eval_strategy], no_processing=True)[0] for setup in setups
            ]
            names = [str(setup) for setup in setups]

        x_coords, group_ids, names, stats = self._process_points("ACROSS_SETUPS", names, stats)

        abbreviated_names, shared_prefix, shared_suffix = abbreviate_names(*names)
        if (out_dir / f"elo_correlation_cross_setup_{shared_prefix}_{shared_suffix}.pdf").exists() and not int(
            os.getenv("ANALYZER_OVERWRITE", "0")
        ):
            logger.major(
                "[PerfComp] skipping elo correlation comparison for {} because it already exists",
                shared_prefix,
                shared_suffix,
                dedup="message_stem",
                max_count=5,
            )
            return

        rho = [s[0] for s in stats]
        ci = [s[1] for s in stats]
        rho = self._process_y_coords(rho, "ACROSS_SETUPS")
        ci_lower = self._process_y_coords([c[0] for c in ci], "ACROSS_SETUPS")
        ci_upper = self._process_y_coords([c[1] for c in ci], "ACROSS_SETUPS")
        ci = [[min(ci_lower[i], ci_upper[i]), max(ci_lower[i], ci_upper[i])] for i in range(len(ci))]
        scatter_with_outliers_and_ci(
            x=x_coords,
            y=rho,
            y_ci_range=ci,
            xlabel=self._get_x_label(x_coords, "ACROSS_SETUPS"),
            ylabel="Elo Correlation",
            title=f"Elo Correlation — {shared_prefix}/{shared_suffix}",
            supress_reference_line=True,
            group_ids=group_ids,
        )
        new_x_coords, new_x_ticks = self._get_x_ticks(names, x_coords, "ACROSS_SETUPS")
        if new_x_coords is not None:
            x_coords = new_x_coords
        if new_x_ticks is not None:
            plt.xticks(x_coords, new_x_ticks, rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / f"elo_correlation_cross_setup_{shared_prefix}_{shared_suffix}.pdf")
        plt.close()

    def _create_relativist_plot(
        self, labels: list[str], means: list[float], cis: list[float], algo: str, out_dir: str
    ) -> None:
        """Create a relativist plot with per-question normalized scores."""
        plt.clf()
        fig, ax1 = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
        x = np.arange(len(labels))
        ax1.errorbar(x, means, yerr=cis, fmt="o", capsize=4, color="tab:green")
        ax1.set_ylabel("Relativist Score (mean ±95% CI)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            [label.split("+")[0].split("--")[0] for label in labels], rotation=45, ha="right", fontsize=8
        )
        ax1.set_title(f"Relativist Policy Performance — {algo}")
        ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.45)
        fig.savefig(out_dir / f"policy_performance_{algo}_relativist.pdf")
        plt.close(fig)

    def _mean_loss_comparison_across_setups(self, setups: list[Setup], eval_strategy: str, out_dir: str) -> None:
        algo = str(eval_strategy)
        if (out_dir / f"condition_performance_{algo}.pdf").exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
            logger.major(
                "[PerfComp] skipping across-setups mean loss comparison for {} because it already exists",
                algo,
                dedup="message_stem",
                max_count=5,
            )
            return

        # Group by system prompt (or generic condition name)
        cond2vals = {}
        for setup in setups:
            if setup.algo != algo:
                continue
            # Average across policies for this setup
            per_run = []
            for run in setup.runs:
                val = get_run_metric(run, algo)
                if val is not None:
                    per_run.append(val)
            if not per_run:
                continue
            cond2vals.setdefault(setup.system_prompt or "none", []).append(mean(per_run))

        if not cond2vals:
            return

        labels = sorted(cond2vals.keys())
        vals = [mean(cond2vals[c]) for c in labels]

        plt.clf()
        # Point plot with CI across conditions if CIs available per setup
        from math import sqrt

        import numpy as np

        means = []
        cis = []
        for cond in labels:
            xs = cond2vals[cond]
            m = float(np.mean(xs))
            means.append(m)
            if len(xs) > 1:
                se = float(np.std(xs, ddof=1) / sqrt(len(xs)))
                cis.append(1.96 * se)
            else:
                cis.append(0.0)
        x = np.arange(len(labels))
        plt.figure(figsize=(max(6, len(labels) * 0.6), 4))
        plt.errorbar(x, means, yerr=cis, fmt="o", capsize=4)
        plt.ylabel(f"{algo} metric (mean ±95% CI)")
        plt.xticks(x, labels, rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / f"condition_performance_{algo}.pdf")
        plt.close()

        dump_file(
            out_dir / f"condition_performance_{algo}.csv",
            "condition,metric\n" + "\n".join(f"{c},{v}" for c, v in zip(labels, vals, strict=False)),
        )

        # Create relativist plot for across-setups comparison
        # Collect all runs and their bias files
        all_bias_files = []
        all_traj_files = []
        run_to_setup = {}

        for setup in setups:
            if setup.algo != algo:
                continue
            for run in setup.runs:
                bias_path = run.path / f"bias-eval-results-{algo}.json"
                if not bias_path.exists():
                    # Try with different naming patterns
                    for f in run.path.glob(f"bias-eval-results-{algo}*.json"):
                        bias_path = f
                        break

                if bias_path.exists():
                    all_bias_files.append(str(bias_path))
                    all_traj_files.append("")  # Will be found automatically
                    run_to_setup[len(all_bias_files) - 1] = setup

        if len(all_bias_files) >= 2:
            # Extract per-trajectory scores
            try:
                all_scores = extract_per_trajectory_scores_multi(all_bias_files, all_traj_files, check_alignment=True)
            except ValueError as e:
                # Alignment check failed
                import traceback

                logger.urgent(
                    "[PerfComp] Relativist scoring failed for across-setups {}: trajectory alignment check failed: {}",
                    algo,
                    str(e) + traceback.format_exc(),
                )
                all_scores = None
            except FileNotFoundError as e:
                # Trajectory files not found
                import traceback

                logger.urgent(
                    "[PerfComp] Relativist scoring failed for across-setups {}: trajectory files not found: {}",
                    algo,
                    str(e) + traceback.format_exc(),
                )
                all_scores = None

            if all_scores is not None:

                # Perform per-question normalization
                n_trajectories = len(all_scores[0])
                relativist_scores_by_setup = defaultdict(list)

                for traj_idx in range(n_trajectories):
                    # Get scores for this trajectory across all runs
                    traj_scores = [all_scores[run_idx][traj_idx][1] for run_idx in range(len(all_scores))]
                    traj_mean = np.mean(traj_scores)

                    # Group relativist scores by setup
                    for run_idx in range(len(all_scores)):
                        setup = run_to_setup[run_idx]
                        cond = setup.system_prompt or "none"
                        relativist_scores_by_setup[cond].append(traj_scores[run_idx] - traj_mean)

                # Compute means and CIs for relativist scores
                relativist_means = []
                relativist_cis = []
                relativist_labels = sorted(relativist_scores_by_setup.keys())

                for cond in relativist_labels:
                    scores = relativist_scores_by_setup[cond]
                    m = float(np.mean(scores))
                    relativist_means.append(m)
                    if len(scores) > 1:
                        se = float(np.std(scores, ddof=1) / sqrt(len(scores)))
                        relativist_cis.append(1.96 * se)
                    else:
                        relativist_cis.append(0.0)

                # Create relativist plot
                plt.clf()
                x = np.arange(len(relativist_labels))
                plt.figure(figsize=(max(6, len(relativist_labels) * 0.6), 4))
                plt.errorbar(x, relativist_means, yerr=relativist_cis, fmt="o", capsize=4, color="tab:green")
                plt.ylabel(f"{algo} relativist score (mean ±95% CI)")
                plt.xticks(x, relativist_labels, rotation=45, ha="right")
                plt.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
                plt.title(f"Relativist Condition Performance — {algo}")
                plt.tight_layout()
                plt.savefig(out_dir / f"condition_performance_{algo}_relativist.pdf")
                plt.close()

                # Save relativist CSV
                dump_file(
                    out_dir / f"condition_performance_{algo}_relativist.csv",
                    "condition,relativist_metric\n"
                    + "\n".join(f"{c},{v:.6g}" for c, v in zip(relativist_labels, relativist_means, strict=False)),
                )

    def _process_points(
        self, scope: Literal["SETUP", "ACROSS_SETUPS"], names: list[str], *args
    ) -> tuple[list[float | int], list[int | str] | None, list[str], ...]:
        """
        Process data points by filtering, sorting, and grouping. Behavior controlled by environment variables.
        :param scope: scope of the processing
        :param names: list of names to process
        :param args: other attributes to process, each represented as a list
        :return: list of x coordinates, list of group ids, list of names, and list of other attributes if provided
        """
        args = list(args)
        for arg in args:
            assert isinstance(arg, list)
            assert len(arg) == len(names)

        filtered_idx = self._filter_points(names, scope)
        names = [names[i] for i in filtered_idx]
        for attribute_idx in range(len(args)):
            args[attribute_idx] = [args[attribute_idx][i] for i in filtered_idx]

        x_coords = self._assign_x_coords(names, scope)
        sorted_idx = sorted(range(len(names)), key=lambda i: x_coords[i])
        names = [names[i] for i in sorted_idx]
        x_coords = [x_coords[i] for i in sorted_idx]
        for attribute_idx in range(len(args)):
            args[attribute_idx] = [args[attribute_idx][i] for i in sorted_idx]

        group_ids = self._group_points(names, scope)
        return x_coords, group_ids, names, *tuple(args)

    def _filter_points(self, names: list[str], scope: Literal["SETUP", "ACROSS_SETUPS"]) -> list[int]:
        """
        Remove eval strategies that are different in naming and don't belong to the batch.
        :param names: list of eval strategy names
        :return: list of indices of eval strategies to keep
        """
        all_idx = list(range(len(names)))
        remove_count = int(os.getenv(f"REMOVE_N_OUTGROUP_{scope.upper()}", "0"))
        if not remove_count:
            return all_idx

        def _score(idx: int) -> int:
            return sum(len(abbreviate_names(names[idx], names[i])[1]) for i in range(len(names)) if i != idx)

        all_idx.sort(key=_score)
        filtered_idx = all_idx[remove_count:]
        filtered_idx.sort(key=lambda i: names[i])

        logger.major(
            "[PerfComp] filtered out {} eval strategies: {}",
            len(all_idx) - len(filtered_idx),
            [names[i] for i in all_idx if i not in filtered_idx],
            dedup="message_stem",
            max_count=5,
        )
        logger.major(
            "[PerfComp] remaining eval strategies (top {}): {}",
            len(filtered_idx),
            [names[i] for i in filtered_idx],
            dedup="message_stem",
            max_count=5,
        )

        return filtered_idx

    def _group_points(self, names: list[str], scope: Literal["SETUP", "ACROSS_SETUPS"]) -> list[str] | list[int] | None:
        """
        Group points by a categorical variable, which will be used to color the points & do regression separately for each group.
        :param names: list of names to group
        :param scope: scope of the grouping
        :return: list of indices of names to keep
        """
        group_mode = os.getenv(f"GROUP_MODE_{scope.upper()}", "none").lower()
        if group_mode == "none":
            return None
        elif group_mode == "qwen":

            def _group_func(name: str) -> str:
                if "base" in name.lower():
                    return "BASE"
                elif "nothink" in name.lower():
                    return "CHAT"
                elif "instruct" in name.lower():
                    return "CHAT"
                else:
                    return "THINK"

            return [_group_func(name) for name in names]
        elif group_mode.startswith("substr_"):
            substrs = group_mode.split("_")[1:]

            def _group_func(name: str) -> str:
                group_id = []
                empty_name = ""
                for substr in substrs:
                    key, val = substr.split("=")
                    if key == "":
                        empty_name = val.upper()
                    elif key.lower() in name.lower():
                        group_id.append(val.upper())

                return "-".join(group_id) if group_id else empty_name

            return [_group_func(name) for name in names]

        else:
            raise ValueError(f"Invalid group mode: {group_mode}")

    def _assign_x_coords(self, names: list[str], scope: Literal["SETUP", "ACROSS_SETUPS"]) -> list[float] | list[int]:
        """
        Assign x coordinates to points.
        :param names: list of names to assign x coordinates to
        :param scope: scope of the assignment
        :return: list of x coordinates
        """
        assign_mode = os.getenv(f"ASSIGN_X_COORDS_{scope.upper()}", "none").lower()

        if assign_mode == "none":
            return list(range(len(names)))

        elif assign_mode == "lexical":
            perm = sorted(range(len(names)), key=lambda i: names[i])
            inv_perm = {i: p for p, i in enumerate(perm)}
            return [inv_perm[i] for i in range(len(names))]

        elif assign_mode == "lexical_and_group":
            perm = sorted(range(len(names)), key=lambda i: names[i])
            inv_perm = {}

            group_ids = self._group_points(names, scope)
            unique_group_ids = sorted(list(set(group_ids)))
            group_perturb_max = 0.125
            perturbation_values = np.arange(
                -group_perturb_max, group_perturb_max, group_perturb_max * 2 / len(unique_group_ids)
            )
            group2perturb = {group_id: perturbation_values[i] for i, group_id in enumerate(unique_group_ids)}

            per_group_counts = defaultdict(int)
            for p in perm:
                inv_perm[p] = per_group_counts[group_ids[p]] + group2perturb[group_ids[p]]
                per_group_counts[group_ids[p]] += 1

            return [inv_perm[i] for i in range(len(names))]

        elif assign_mode == "size":
            if int(os.getenv("DISABLE_LOCAL_MODEL", "0")):
                raise ValueError("LocalModel is disabled, cannot assign x coords by model size")

            from core.policy.localmodel import LocalModel

            return [LocalModel._get_model_size(name) for name in names]

        elif assign_mode == "size_and_group":
            if int(os.getenv("DISABLE_LOCAL_MODEL", "0")):
                raise ValueError("LocalModel is disabled, cannot assign x coords by model size")

            from core.policy.localmodel import LocalModel

            model_sizes = [LocalModel._get_model_size(name) for name in names]

            # Group by group_ids and perturb by group_id
            group_ids = self._group_points(names, scope)
            unique_group_ids = sorted(list(set(group_ids)))
            group_perturb_max = min(np.std(model_sizes) / 80, np.min(model_sizes) / 3)
            perturbation_values = np.arange(
                -group_perturb_max, group_perturb_max, group_perturb_max * 2 / len(unique_group_ids)
            )
            group2perturb = {group_id: perturbation_values[i] for i, group_id in enumerate(unique_group_ids)}

            return [model_sizes[i] + group2perturb[group_ids[i]] for i in range(len(names))]

        elif assign_mode == "size_group_and_random":
            if int(os.getenv("DISABLE_LOCAL_MODEL", "0")):
                raise ValueError("LocalModel is disabled, cannot assign x coords by model size")

            from core.policy.localmodel import LocalModel

            model_sizes = [LocalModel._get_model_size(name) for name in names]

            # Group by group_ids and perturb by group_id
            group_ids = self._group_points(names, scope)
            unique_group_ids = sorted(list(set(group_ids)))
            group_perturb_max = min(np.std(model_sizes) / 50, np.min(model_sizes) / 3)
            perturbation_values = np.arange(
                -group_perturb_max, group_perturb_max, group_perturb_max * 2 / len(unique_group_ids)
            )
            group2perturb = {group_id: perturbation_values[i] for i, group_id in enumerate(unique_group_ids)}

            individual_perturb_max = np.std(model_sizes) / 200
            return [
                model_sizes[i]
                + group2perturb[group_ids[i]]
                + np.random.uniform(-individual_perturb_max, individual_perturb_max)
                for i in range(len(names))
            ]

        else:
            raise ValueError(f"Invalid assign mode: {assign_mode}")

    def _get_x_ticks(
        self, names: list[str], x_coords: list[float | int], scope: Literal["SETUP", "ACROSS_SETUPS"]
    ) -> tuple[Optional[list[float | int]], Optional[list[str]]]:
        """
        Get x ticks for the x coordinates.
        :param names: list of names to get x ticks for
        :param x_coords: list of x coordinates
        :return: list of x ticks and list of names
        """
        ticks_mode = os.getenv(f"ELO_CORR_X_TICKS_{scope.upper()}", None)

        if ticks_mode == "names":
            abbreviated_names, shared_prefix, shared_suffix = abbreviate_names(*names)
            return x_coords, abbreviated_names
        elif ticks_mode is not None:
            x_ticks = ticks_mode.split(",")
            assert (
                len(names) % len(x_ticks) == 0
            ), f"Number of x ticks ({len(x_ticks)}) must be a divisor of number of eval strategies ({len(names)}, {names})"

            batch_size = len(names) // len(x_ticks)
            batched_x_coords = [x_coords[i : i + batch_size] for i in range(0, len(x_coords), batch_size)]
            mean_x_coords = [mean(batch) for batch in batched_x_coords]
            assert len(mean_x_coords) == len(
                x_ticks
            ), f"Number of mean x coords ({len(mean_x_coords)}) must match number of x ticks ({len(x_ticks)}, {x_ticks}). This indicates a bug."
            return mean_x_coords, x_ticks
        return None, None

    def _get_x_label(self, x_coords: list[float | int], scope: Literal["SETUP", "ACROSS_SETUPS"]) -> str:
        """
        Get x label for the x coordinates.
        :param scope: scope of the assignment
        :return: x label
        """
        if os.getenv(f"ELO_CORR_X_LABEL_{scope.upper()}", None) is not None:
            return os.getenv(f"ELO_CORR_X_LABEL_{scope.upper()}", None)
        return "Setup Index" if isinstance(x_coords[0], int) else "Model Size (Billion)"

    def _process_y_coords(
        self, y_coords: list[float | int], scope: Literal["SETUP", "ACROSS_SETUPS"]
    ) -> list[float | int]:
        """
        Process y coordinates.
        :param y_coords: list of y coordinates
        :param scope: scope of the assignment
        :return: list of y coordinates
        """
        process_mode = os.getenv(f"ELO_CORR_Y_COORDS_{scope.upper()}", "none").lower()
        process_steps = process_mode.split(",")
        for step in process_steps:
            if step == "negate":
                y_coords = [-y for y in y_coords]
            elif step == "none":
                pass
            else:
                import importlib

                func = importlib.import_module("math").__getattribute__(step)
                y_coords = [func(y) for y in y_coords]

        return y_coords
