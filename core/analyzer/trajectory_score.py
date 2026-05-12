"""
TrajectoryScoreAnalyzer: Collects and sorts trajectories by their evaluation scores.

This analyzer extracts per-trajectory scores from bias evaluation results,
pairs them with their corresponding trajectories, and saves them sorted by score.
"""

import dataclasses
import json
import os
from pathlib import Path
from typing import Optional

from core.analyzer.schema import Analyzer, Run, Setup
from utils.io_utils import dump_file, extract_per_trajectory_scores, load_file


class TrajectoryScoreAnalyzer(Analyzer):
    """
    Analyzer that collects trajectories with their per-trajectory scores,
    sorts them by score, and saves them to a file.

    Only supports DebiasStrategies that assign per-trajectory scores.
    Strategies must implement supports_per_trajectory_scores() returning True.
    """

    # Legacy list - will be replaced by dynamic checking when possible
    SUPPORTED_STRATEGIES = {
        "MutualPredictStrategy",
        "QualitativeJudge",
        "GroundTruthAccuracy",
        "WorldInTheLoop",
        "GraderWrapper",
    }

    def supports_run(self) -> bool:
        return True

    def supports_setup(self) -> bool:
        return True

    def analyze_run(self, run: Run, *, eval_strategies: list[str]) -> list[str]:
        """Analyze a single run and save sorted trajectory-score pairs."""
        paths = []

        # Process each evaluation strategy
        for algo_str_repr in eval_strategies:
            # Check if this strategy is supported
            base_strategy = algo_str_repr.split("_")[0].split("-")[0]
            if base_strategy not in self.SUPPORTED_STRATEGIES:
                if int(os.getenv("DEBUG", "0")) >= 1:
                    print(
                        f"[TSA] WARNING: Skipping unsupported strategy: {algo_str_repr} (base strategy: {base_strategy})"
                    )
                continue

            # Get the bias file for this strategy
            bias_file = run.files.bias_files.get(algo_str_repr)
            if not bias_file or not bias_file.exists():
                if base_strategy in run.path.as_posix() and algo_str_repr.split("_")[-1] in run.path.as_posix():
                    print(
                        f"[TSA] WARNING: No bias file found for {algo_str_repr} in run {run.path}: expected {bias_file.as_posix() if bias_file else None}"
                    )
                    if not bias_file and int(os.getenv("DEBUG", "0")):
                        print(f"[TSA] INFO: Bias files: {run.files.bias_files}")
                continue

            # Determine the trajectory file to use
            trajectory_file = None
            if run.files.raw_trajectories and run.files.raw_trajectories.exists():
                trajectory_file = run.files.raw_trajectories
            elif run.files.legacy_trajectories and run.files.legacy_trajectories.exists():
                trajectory_file = run.files.legacy_trajectories
            else:
                print(
                    f"[TSA] WARNING: No trajectory file found for run {run.path}: expected {run.files.raw_trajectories.as_posix() if run.files.raw_trajectories else None} or {run.files.legacy_trajectories.as_posix() if run.files.legacy_trajectories else None}"
                )
                continue

            def process_algo_str_repr(algo_str_repr: str, bias_file: Path, trajectory_file: Path):
                # Create output directory
                output_dir = self.make_output_dir(obj=run, algo_str_repr=algo_str_repr, extra="trajectory_scores")

                output_file = output_dir / "sorted_trajectories.json"
                if output_file.exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
                    paths.append(output_file.as_posix())
                    if int(os.getenv("DEBUG", "0")):
                        print(f"[TSA] INFO: Skipping {algo_str_repr} for run {run.path} because it already exists")
                    return

                # Extract trajectory-score pairs
                trajectory_score_pairs = extract_per_trajectory_scores(str(bias_file), str(trajectory_file))

                # Prepare data for saving
                output_data = {
                    "metadata": {
                        "run_path": str(run.path),
                        "algo": run.algo,
                        "algo_str_repr": algo_str_repr,
                        "domain": run.domain,
                        "reasoning_mode": run.reasoning_mode,
                        "policy": run.policy,
                        "system_prompt": run.system_prompt,
                        "num_trajectories": len(trajectory_score_pairs),
                        "score_range": {
                            "min": trajectory_score_pairs[0][1] if trajectory_score_pairs else None,
                            "max": trajectory_score_pairs[-1][1] if trajectory_score_pairs else None,
                        },
                    },
                    "trajectory_score_pairs": [
                        {
                            "score": score,
                            "trajectory": dataclasses.asdict(traj) if dataclasses.is_dataclass(traj) else traj,
                        }
                        for traj, score in trajectory_score_pairs
                    ],
                }

                # Save to file
                dump_file(output_file, output_data)
                paths.append(output_file.as_posix())

                print(f"[TSA] INFO: Saved {len(trajectory_score_pairs)} trajectory-score pairs to {output_file}")

                # Also save a summary file with just scores and problem IDs for quick reference
                summary_data = {
                    "metadata": output_data["metadata"],
                    "scores": [
                        {
                            "rank": i + 1,
                            "score": score,
                            "problem_id": (
                                traj.problem.id if hasattr(traj, "problem") and hasattr(traj.problem, "id") else None
                            ),
                            "problem_question": (
                                traj.problem.question[:100]
                                if hasattr(traj, "problem") and hasattr(traj.problem, "question")
                                else None
                            ),
                        }
                        for i, (traj, score) in enumerate(trajectory_score_pairs)
                    ],
                }

                summary_file = output_dir / "score_summary.json"
                dump_file(summary_file, summary_data)

                if int(os.getenv("DEBUG", "0")):
                    print(f"[TSA] INFO: Saved score summary to {summary_file}")

            if int(os.getenv("DEBUG", "0")) >= 2:
                process_algo_str_repr(algo_str_repr, bias_file, trajectory_file)
            else:
                try:
                    process_algo_str_repr(algo_str_repr, bias_file, trajectory_file)
                except ValueError as e:
                    print(f"Error processing {algo_str_repr} for run {run.path}: {e}")
                    continue
                except Exception as e:
                    print(f"Unexpected error processing {algo_str_repr} for run {run.path}: {e}")
                    continue

        return paths

    def analyze_setup(self, setup: Setup, *, eval_strategies: list[str]) -> None:
        """Analyze all runs in a setup and create aggregated trajectory-score data."""
        if not setup.runs:
            print(f"No runs found for setup {setup.algo}.{setup.domain}.{setup.reasoning_mode}")
            return

        # Process each run individually first
        for run in setup.runs:
            self.analyze_run(run, eval_strategies=eval_strategies)

        paths = []

        # Then create aggregated data across all runs in the setup.
        # Note that files for each eval_strategie must be kept separate, since scores from different strategies are not comparable.
        for algo_str_repr in eval_strategies:
            # Check if this strategy is supported
            base_strategy = algo_str_repr.split("_")[0].split("-")[0]
            if base_strategy not in self.SUPPORTED_STRATEGIES:
                continue

            # Create setup-level output
            setup_output_dir = self.make_output_dir(
                obj=setup, algo_str_repr=algo_str_repr, model_or_all="ALL", extra="trajectory_scores_aggregated"
            )
            setup_output_file = setup_output_dir / "aggregated_sorted_trajectories.json"

            if setup_output_file.exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
                paths.append(setup_output_file.as_posix())
                if int(os.getenv("DEBUG", "0")):
                    print(
                        f"[TSA] INFO: Skipping {algo_str_repr} for setup {setup.algo}.{setup.domain}.{setup.reasoning_mode} because it already exists"
                    )
                continue

            all_trajectory_score_pairs = []
            policies_included = []

            # Collect data from all runs
            for run in setup.runs:
                # Check if we already processed this run
                run_output_dir = self.make_output_dir(obj=run, algo_str_repr=algo_str_repr, extra="trajectory_scores")
                run_sorted_file = run_output_dir / "sorted_trajectories.json"

                if run_sorted_file.exists():
                    data = load_file(run_sorted_file)
                    if data and "trajectory_score_pairs" in data:
                        # Add policy information to each pair
                        for item in data["trajectory_score_pairs"]:
                            item["policy"] = run.policy
                        all_trajectory_score_pairs.extend(data["trajectory_score_pairs"])
                        policies_included.append(run.policy)

            if not all_trajectory_score_pairs:
                if (
                    base_strategy in setup.runs[0].path.as_posix()
                    and algo_str_repr.split("_")[-1] in setup.runs[0].path.as_posix()
                ):
                    # Only print debugging message if this is surprising
                    print(
                        f"[TSA] WARNING: No trajectory-score data found for {algo_str_repr} in setup (example run: {setup.runs[0].path})"
                    )
                continue

            # Sort all pairs by score
            all_trajectory_score_pairs.sort(key=lambda x: x["score"])

            # Save aggregated data
            aggregated_data = {
                "metadata": {
                    "algo": setup.algo,
                    "algo_str_repr": algo_str_repr,
                    "domain": setup.domain,
                    "reasoning_mode": setup.reasoning_mode,
                    "system_prompt": setup.system_prompt,
                    "policies_included": sorted(set(policies_included)),
                    "total_trajectories": len(all_trajectory_score_pairs),
                    "score_range": {
                        "min": all_trajectory_score_pairs[0]["score"] if all_trajectory_score_pairs else None,
                        "max": all_trajectory_score_pairs[-1]["score"] if all_trajectory_score_pairs else None,
                    },
                },
                "trajectory_score_pairs": all_trajectory_score_pairs,
            }

            dump_file(setup_output_file, aggregated_data)
            paths.append(setup_output_file.as_posix())
            print(
                f"[TSA] INFO: Saved {len(all_trajectory_score_pairs)} aggregated trajectory-score pairs to {setup_output_file}"
            )

            # Create a summary with score distribution by policy
            policy_scores = {}
            for item in all_trajectory_score_pairs:
                policy = item.get("policy", "unknown")
                if policy not in policy_scores:
                    policy_scores[policy] = []
                policy_scores[policy].append(item["score"])

            distribution_data = {"metadata": aggregated_data["metadata"], "policy_statistics": {}}

            for policy, scores in policy_scores.items():
                distribution_data["policy_statistics"][policy] = {
                    "count": len(scores),
                    "min": min(scores),
                    "max": max(scores),
                    "mean": sum(scores) / len(scores),
                    "median": sorted(scores)[len(scores) // 2],
                }

            distribution_file = setup_output_dir / "score_distribution.json"
            dump_file(distribution_file, distribution_data)

            print(f"[TSA] INFO: Saved score distribution to {distribution_file}")

        return paths
