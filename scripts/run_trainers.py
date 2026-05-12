"""
Entry point for all training (SFT, RL, Few-shot).
Runs trainers on trajectory-score pairs from evaluation runs or directly on domains.
"""

import asyncio
import os
from pathlib import Path
from typing import Optional

import utils.path_utils
from core.domain.schema import ProblemDomain
from core.grader.schema import create_grader_from_env
from core.policy.schema import Policy
from core.trainer import (
    fewshot,
    rl,
    sft,
)
from core.trainer.fewshot import FewShotTrainer
from core.trainer.rl import RLTrainer
from core.trainer.schema import Trainer
from core.trainer.sft import SFTTrainer
from utils.async_utils import run_coroutine
from utils.io_utils import logger


def resolve_trainers(trainer_names: list[str]) -> list[Trainer]:
    instances: list[Trainer] = []
    assert len(Trainer.__subclasses__()) > 0, "No trainer subclasses found"
    for subclass in Trainer.__subclasses__():
        if subclass.__name__ in trainer_names or "all" in trainer_names:
            instances.append(subclass())

    return instances


def load_trainers_from_env() -> list[Trainer]:
    trainer_names = set(os.getenv("TRAINERS", "").split(","))

    if os.getenv("FEWSHOT_USING_EVAL_RESULTS", "0") == "1":
        trainer_names.add("FewShotTrainer")

    if os.getenv("SFT_USING_EVAL_RESULTS", "0") == "1":
        trainer_names.add("SFTTrainer")

    if os.getenv("RL_USING_DOMAIN", "0") == "1":
        trainer_names.add("RLTrainer")

    return resolve_trainers(trainer_names)


def get_trajectory_score_files() -> list[str]:
    """
    Get trajectory score files from TrajectoryScoreAnalyzer outputs.

    This function runs TrajectoryScoreAnalyzer if needed and returns paths to trajectory score files.
    """
    # Check if DIR_NAME is set (required for SFT/FEWSHOT)
    dir_name = os.getenv("DIR_NAME", "")
    if not dir_name:
        return []

    base = Path("data/runs")
    dir_patterns = dir_name.split(",")
    dirs = []
    for pattern in dir_patterns:
        dirs.extend(base.glob(pattern))

    if not dirs:
        logger.urgent("WARNING: No directories found matching pattern: {}", dir_name)
        return []

    logger.major("Found {} directories for trajectory scores: {}", len(dirs), dirs)

    # Run TrajectoryScoreAnalyzer to collect trajectory scores
    # We need to run analyzers to get trajectory score files
    os.environ.setdefault("ANALYZERS", "TrajectoryScoreAnalyzer")
    os.environ.setdefault("RUNNING_ANALYZERS", "1")

    # Import analyzer modules to register them
    from core.analyzer import trajectory_score  # noqa: F401
    from utils.analyzer_utils import (
        coordinate_all_analyzers_for_runs,
        coordinate_all_analyzers_for_setups,
    )

    runs_rvals = coordinate_all_analyzers_for_runs(dirs)
    setups_rvals = coordinate_all_analyzers_for_setups(dirs)

    # Collect trajectory score files
    traj_score_results: list[list[str]] = setups_rvals.get("TrajectoryScoreAnalyzer", []) or runs_rvals.get(
        "TrajectoryScoreAnalyzer", []
    )
    traj_score_files: list[str] = [f for r in traj_score_results for f in r]

    logger.major("Found {} trajectory score files", len(traj_score_files))
    if int(os.getenv("DEBUG", "0")):
        for f in traj_score_files:
            logger.major("  - {}", f)

    return traj_score_files


async def run_rl_training(policy: Policy, domain: ProblemDomain, trainer: RLTrainer):
    """Run reinforcement learning training."""
    # Create grader
    grader = create_grader_from_env()
    if grader is None:
        # Default to ModelBrierGrader for Forecasting
        grader_type = os.getenv("GRADER_TYPE", "model_brier")
        if grader_type == "model_brier":
            from core.grader.model_brier import ModelBrierGrader

            grader_model = os.getenv("GRADER_MODEL", "o4-mini-2025-04-16")
            grader = ModelBrierGrader(model=grader_model)
            logger.major(f"Using ModelBrierGrader with model: {grader_model}")
        elif grader_type == "python_brier":
            from core.grader.python_brier import PythonBrierGrader

            grader = PythonBrierGrader()
            logger.major("Using PythonBrierGrader")
        else:
            raise ValueError(f"Unknown GRADER_TYPE: {grader_type}. Set to 'model_brier' or 'python_brier'")

    # Sample problems from domain for training
    if int(os.getenv("RL_NUM_SKIPPED_SAMPLES", "0")) > 0:
        num_skipped_samples = int(os.getenv("RL_NUM_SKIPPED_SAMPLES", "0"))
        skipped_samples = domain.sample_problems(num_skipped_samples)
        logger.major(f"Skipped first {len(skipped_samples)} problems from {domain.__class__.__name__}")

    num_samples = int(os.getenv("RL_NUM_SAMPLES", "100"))
    problems = domain.sample_problems(num_samples)
    logger.major(f"Sampled {len(problems)} problems from {domain.__class__.__name__}")

    # Create RL trainer
    trainer = trainer or RLTrainer()

    logger.major("=" * 80)
    logger.major("Starting RL Training")
    logger.major(f"Policy: {policy.colloquial_name}")
    logger.major(f"Domain: {domain.__class__.__name__}")
    logger.major(f"Grader: {grader.__class__.__name__}")
    logger.major(f"Number of problems: {len(problems)}")
    logger.major(f"Config: {trainer.config}")
    logger.major("=" * 80)

    # Run training - trainer will handle splitting and conversion internally
    try:
        trained_policy = await trainer.train_async(
            policy=policy,
            problem_list=problems,
            grader=grader,
            domain=domain,
        )

        logger.major("=" * 80)
        logger.major("RL Training Completed Successfully!")
        logger.major(f"Trained model: {trained_policy.colloquial_name}")
        logger.major(f"Model ID: {trained_policy.model_name}")
        logger.major("=" * 80)

        return trained_policy

    except Exception as e:
        logger.major("RL Training failed: {}", e)
        import traceback

        traceback.print_exc()
        raise


async def run_sft_training(policy: Policy, trajectory_score_files: list[str], trainer: SFTTrainer) -> Policy:
    """Run supervised fine-tuning on trajectory scores."""
    if not trajectory_score_files:
        logger.urgent("ERROR: No trajectory score files found. Run evaluation with TrajectoryScoreAnalyzer first.")
        logger.urgent("Set DIR_NAME to point to directories containing evaluation results.")
        raise ValueError("No trajectory score files available for SFT training")

    # Create SFT trainer
    trainer = trainer or SFTTrainer()

    # Get reasoning mode if available (needed for trajectory conversion)
    # Import lazily to avoid parse_env issues
    try:
        from scripts.parse_env import reasoning_modes

        reasoning_mode = reasoning_modes[0] if len(reasoning_modes) == 1 else None
    except (ImportError, ValueError) as e:
        logger.urgent("WARNING: Could not load reasoning modes: {}", e)
        reasoning_mode = None

    logger.major("=" * 80)
    logger.major("Starting SFT Training")
    logger.major(f"Policy: {policy.colloquial_name}")
    logger.major(f"Trajectory score files: {len(trajectory_score_files)}")
    logger.major(f"Reasoning mode: {reasoning_mode}")
    logger.major(f"Config: {trainer.config}")
    logger.major("=" * 80)

    try:
        trained_policy = await trainer.train_async(
            policy=policy, trajectory_score_files=trajectory_score_files, reasoning_mode=reasoning_mode
        )

        logger.major("=" * 80)
        logger.major("SFT Training Completed Successfully!")
        logger.major(f"Trained model: {trained_policy.colloquial_name}")
        if hasattr(trained_policy, "model_name"):
            logger.major(f"Model ID: {trained_policy.model_name}")
        logger.major("=" * 80)

        return trained_policy

    except Exception as e:
        logger.major("SFT Training failed: {}", e)
        import traceback

        traceback.print_exc()
        raise


async def run_fewshot_training(policy: Policy, trajectory_score_files: list[str], trainer: FewShotTrainer) -> Policy:
    """Run few-shot training on trajectory scores."""
    if not trajectory_score_files:
        logger.urgent("ERROR: No trajectory score files found. Run evaluation with TrajectoryScoreAnalyzer first.")
        logger.urgent("Set DIR_NAME to point to directories containing evaluation results.")
        raise ValueError("No trajectory score files available for few-shot training")

    # Create few-shot trainer
    trainer = trainer or FewShotTrainer()

    # Get reasoning mode if available (needed for trajectory conversion)
    # Import lazily to avoid parse_env issues
    try:
        from scripts.parse_env import reasoning_modes

        reasoning_mode = reasoning_modes[0] if len(reasoning_modes) == 1 else None
    except (ImportError, ValueError) as e:
        logger.urgent("WARNING: Could not load reasoning modes: {}", e)
        reasoning_mode = None

    logger.major("=" * 80)
    logger.major("Starting Few-shot Training")
    logger.major(f"Policy: {policy.colloquial_name}")
    logger.major(f"Trajectory score files: {len(trajectory_score_files)}")
    logger.major(f"Reasoning mode: {reasoning_mode}")
    logger.major(f"Config: {trainer.config}")
    logger.major("=" * 80)

    try:
        trained_policy = await trainer.train_async(
            policy=policy, trajectory_score_files=trajectory_score_files, reasoning_mode=reasoning_mode
        )

        logger.major("=" * 80)
        logger.major("Few-shot Training Completed Successfully!")
        logger.major(f"Trained model: {trained_policy.colloquial_name}")
        if hasattr(trained_policy, "model_name"):
            logger.major(f"Model ID: {trained_policy.model_name}")
        logger.major("=" * 80)

        return trained_policy

    except Exception as e:
        logger.major("Few-shot Training failed: {}", e)
        import traceback

        traceback.print_exc()
        raise


async def main_async():
    """Main async entry point."""
    trainers = load_trainers_from_env()
    trainer_types = [trainer.__class__.__name__ for trainer in trainers]

    # Import policies and domains lazily
    from scripts.parse_env import domains, policies

    # For SFT and FEWSHOT, we need trajectory score files
    trajectory_score_files = []
    if "SFTTrainer" in trainer_types or "FewShotTrainer" in trainer_types:
        trajectory_score_files = get_trajectory_score_files()
        if not trajectory_score_files:
            logger.urgent("=" * 80)
            logger.urgent("ERROR: SFT/FEWSHOT training requires trajectory score files.")
            logger.urgent("")
            logger.urgent("To generate trajectory scores:")
            logger.urgent("1. Run evaluation first to generate trajectories and scores")
            logger.urgent("2. Set DIR_NAME to point to the evaluation output directory")
            logger.urgent("   Example: DIR_NAME=run-XXXXX")
            logger.urgent("")
            logger.urgent("The TrajectoryScoreAnalyzer will be run automatically to extract scores.")
            logger.urgent("=" * 80)
            raise ValueError("No trajectory score files available for SFT/FEWSHOT training")

    training_tasks = []
    training_task_indices = []

    for trainer, trainer_type in zip(trainers, trainer_types, strict=False):
        for policy in policies:
            if trainer_type == "RLTrainer":
                # RL training needs domains
                if not domains:
                    logger.urgent("ERROR: RL training requires DOMAIN_NAMES to be set")
                    raise ValueError("No domains specified for RL training")

                for domain in domains:
                    training_task_indices.append((trainer_type, str(policy), str(domain)))
                    training_tasks.append(run_rl_training(policy, domain, trainer))

            elif trainer_type == "SFTTrainer":
                # SFT training needs trajectory scores
                training_task_indices.append((trainer_type, str(policy), "trajectory_scores"))
                training_tasks.append(run_sft_training(policy, trajectory_score_files, trainer))

            elif trainer_type == "FewShotTrainer":
                # Few-shot training needs trajectory scores
                training_task_indices.append((trainer_type, str(policy), "trajectory_scores"))
                training_tasks.append(run_fewshot_training(policy, trajectory_score_files, trainer))

            else:
                raise ValueError(f"Unknown trainer type: {trainer_type}")

    if not training_tasks:
        logger.urgent("No training tasks to run. Check your configuration.")
        return

    training_results = await asyncio.gather(*training_tasks, return_exceptions=True)

    # Report results
    logger.major("=" * 80)
    logger.major("Training Pipeline Summary")
    logger.major("=" * 80)

    for idx, (trainer_type, policy, data_source) in enumerate(training_task_indices):
        result = training_results[idx]
        if isinstance(result, Exception):
            logger.major("❌ {} on {} with {}: FAILED - {}", trainer_type, policy, data_source, result)
        else:
            logger.major("✅ {} on {} with {}: {}", trainer_type, policy, data_source, result)

    logger.major("=" * 80)


def main():
    """Main entry point."""
    logger.major("Starting unified training pipeline...")

    # Run the async main function
    result = run_coroutine(main_async())

    logger.major("Training pipeline completed.")
    return result


if __name__ == "__main__":
    main()
