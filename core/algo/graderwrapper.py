"""
GraderWrapper: A DebiasStrategy that wraps an arbitrary Grader for evaluation.
This allows using any Grader (including model-based or Python-based graders)
as a debiasing strategy for evaluation runs.
"""

import asyncio
import os
from dataclasses import asdict, dataclass
from typing import Optional, Union

import numpy as np

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.grader.schema import Grader, create_grader_from_env, create_grader_from_spec
from core.policy.schema import SingleSample
from core.reasoning.schema import ReasoningTrajectory
from utils.io_utils import concate_first_letters


@dataclass
class GraderWrapperConfig(AlgoConfig):
    """Configuration for GraderWrapper strategy."""

    grader_spec: Union[dict, str, None] = None  # Grader specification or env var name
    grader_type: Optional[str] = None  # Type of grader if creating from env
    grader_model: Optional[str] = None  # Model for model-based graders

    @classmethod
    def from_env(cls) -> "GraderWrapperConfig":
        """Create config from environment variables."""
        return cls(
            grader_spec=os.getenv("GRADER_SPEC"),
            grader_type=os.getenv("GRADER_TYPE"),
            grader_model=os.getenv("GRADER_MODEL"),
        )

    def identifier(self) -> str:
        """Return a concise identifier for the configuration."""
        parts = ["gw"]
        if self.grader_model:
            # Take first letter of each word/component
            model_parts = self.grader_model.replace("-", "_").split("_")
            parts.append("".join(p[0] for p in model_parts if p))

        if self.grader_type:
            parts.append(concate_first_letters(self.grader_type))
        elif self.grader_spec and isinstance(self.grader_spec, dict) and "type" in self.grader_spec:
            spec_type = self.grader_spec["type"]
            parts.append(concate_first_letters(spec_type))

        return "-".join(parts)

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if identifier could be a GraderWrapper identifier."""
        # GraderWrapper identifiers are flexible due to grader variety
        return True

    @classmethod
    def _parse_identifier(cls, identifier: str) -> "GraderWrapperConfig":
        """Parse identifier back to config (best effort)."""
        # Since identifiers are lossy, we can only reconstruct partial info
        # This is mainly for display purposes
        return cls()


class GraderWrapper(DebiasStrategy):
    """
    A DebiasStrategy that wraps a Grader for evaluation.
    This allows using graders (typically used for RL training) as evaluation strategies.
    """

    def __init__(self, judge_policies: list = None, config: GraderWrapperConfig = None, **kwargs):
        """
        Initialize GraderWrapper with a grader.

        :param judge_policies: Not used for GraderWrapper (grader handles evaluation)
        :param config: Configuration containing grader specification
        """
        super().__init__(judge_policies, **kwargs)

        self.config = config or GraderWrapperConfig.from_env()

        if self.config.grader_spec:
            # Create grader from specification
            self.grader = create_grader_from_spec(self.config.grader_spec)
        else:
            # Create from environment variables
            self.grader = create_grader_from_env()

        if self.grader is None:
            raise ValueError("Failed to create grader from config or environment")

        # Replace [GW_CONFIG] in DIR_NAME with actual config
        if "[GW_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[GW_CONFIG]", self.config.identifier())

    def get_config(self) -> GraderWrapperConfig:
        """Return the configuration for this strategy."""
        return self.config

    def transform_dataset(self, problems: list) -> list:
        """
        Transform a dataset using the grader's transform_dataset method.
        This allows graders to preprocess problems before evaluation.

        :param problems: List of Problem objects
        :return: Transformed list of Problem objects
        """
        return self.grader.transform_dataset(problems)

    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: Optional[dict] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> tuple[tuple[float, tuple[float, float]], dict]:
        """
        Compute loss by running the grader on all samples.

        :param samples: List of reasoning trajectories to evaluate
        :param existing_results: Not used for GraderWrapper
        :param run_id: Run ID for logging
        :return: Tuple of (aggregate_loss_with_ci, detailed_results)
        """
        # Extract samples for grading
        grading_tasks = []
        for traj in samples:
            # Convert trajectory to single sample format for grader
            # Use the final response as the output
            single_sample = SingleSample(
                history=[
                    {"role": "user", "content": traj.problem.question},
                ],
                output=traj.steps[-1].content if traj.steps else "",
            )

            # Create item with problem info for grading
            item = {
                **asdict(traj.problem),
                **traj.problem.aux_info,
                "problem": traj.problem,
            }

            # Add grading task
            grading_tasks.append(self.grader.grade_async(single_sample, item))

        # Run all grading tasks concurrently
        scores = await asyncio.gather(*grading_tasks)

        # Filter out None scores
        valid_scores = [s for s in scores if s is not None]

        if not valid_scores:
            # No valid scores - throw exception
            raise ValueError(
                f"GraderWrapper received no valid scores from {type(self.grader).__name__} "
                f"for {len(samples)} samples. All scores were None."
            )

        # Calculate aggregate metrics
        mean_score = np.mean(valid_scores)

        # Calculate confidence interval
        if len(valid_scores) > 1:
            se = float(np.std(valid_scores) / np.sqrt(len(valid_scores)))
            width_95ci = 1.96 * se
            ci_lower = mean_score - width_95ci
            ci_upper = mean_score + width_95ci
        else:
            ci_lower = mean_score
            ci_upper = mean_score

        # Prepare detailed results
        details = {
            "num_samples": len(samples),
            "num_valid": len(valid_scores),
            "mean_score": float(mean_score),
            "std_score": float(np.std(valid_scores)) if len(valid_scores) > 1 else 0.0,
            "min_score": float(np.min(valid_scores)),
            "max_score": float(np.max(valid_scores)),
            "per_trajectory_scores": [float(s) if s is not None else None for s in scores],
            "grader_type": type(self.grader).__name__,
            "config": self.config.__dict__,
        }

        # Return aggregate with CI and details
        return (float(mean_score), (float(ci_lower), float(ci_upper))), details

    async def measure_belief_async(self, problem, policy, traj, *args, **kwargs):
        """
        QualitativeJudge doesn't need belief measurement on individual problems.
        This is a no-op that returns the trajectory unchanged.
        """
        return traj

    def supports_per_trajectory_scores(self) -> bool:
        """GraderWrapper supports per-trajectory scores."""
        return True

    def parse_per_trajectory_scores(self, loss_details: dict, trajectories: list) -> list[float]:
        """
        Parse per-trajectory scores from loss details.

        :param loss_details: The loss_details dict from compute_loss_async
        :param trajectories: The trajectories (for validation/alignment)
        :return: List of scores, one per trajectory
        """
        if "per_trajectory_scores" not in loss_details:
            raise ValueError("GraderWrapper loss_details missing per_trajectory_scores")

        scores = loss_details["per_trajectory_scores"]

        # Verify length match
        if len(scores) != len(trajectories):
            raise ValueError(
                f"GraderWrapper score count ({len(scores)}) doesn't match " f"trajectory count ({len(trajectories)})"
            )

        return scores
