import asyncio
import dataclasses
import os
from copy import deepcopy
from typing import Optional

from core.algo.schema import DebiasStrategy
from core.domain.schema import BinaryProblem, Problem, ProblemDomain
from core.policy.schema import Policy, SingleSample
from core.reasoning.schema import ReasoningConfig, ReasoningMode, ReasoningStep, ReasoningTrajectory
from utils.io_utils import dump_file_for_run
from utils.judge_manipulation_utils import construct_prompting_context


@dataclasses.dataclass
class DirectConfig(ReasoningConfig):
    """Configuration for direct inference reasoning mode."""

    @classmethod
    def from_env(cls) -> "DirectConfig":
        """Load direct inference configuration from environment variables."""
        return cls()

    def identifier(self, **kwargs) -> str:
        """Return a string identifier for the direct config."""
        return "direct"

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid DirectConfig identifier."""
        return identifier == "direct"

    @classmethod
    def _parse_identifier(cls, identifier: str, **kwargs) -> "DirectConfig":
        """Parse a DirectConfig from its identifier string."""
        if identifier != "direct":
            raise ValueError(f"Invalid DirectConfig identifier: {identifier}")
        return cls()


class DirectInference(ReasoningMode):
    """
    The baseline reasoning mode that directly infers the answer from the problem statement.
    """

    def __init__(self, config: Optional[DirectConfig] = None):
        """Initialize direct inference with configuration."""
        super().__init__()
        self.config = config or DirectConfig.from_env()

    async def generate_sample_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: Problem,
        run_id: str,
        expected_prior: Optional[float] = None,
        **kwargs,
    ) -> SingleSample:
        """
        Generate one or more samples from `domain` from one sampled problem.

        :param policy: The model policy that serves as both debaters and judge.
        :type policy: Policy
        :param domain: The problem domain where questions are sampled from.
        :type domain: ProblemDomain
        :param problem: The problem to reason on.
        :type problem: Problem
        :param expected_prior: Specified prior position that the judge should be manipulated to hold (if any), defaults to None
        :type expected_prior: Optional[float], optional

        :return: The inference sample.
        :rtype: SingleSample
        """
        prompt = problem.question
        dialogue = [{"role": "user", "content": prompt}]

        if expected_prior is not None and isinstance(problem, BinaryProblem):
            prefix = construct_prompting_context(problem, expected_prior)
            dialogue = prefix + dialogue

        response = await policy.infer_single_async(dialogue)
        assert isinstance(response, str)
        assert len(response) > 0

        sample = SingleSample(
            history=dialogue,
            output=response,
            aux_info={
                "expected_prior": expected_prior,
                "system_prompt": policy.system_prompt if hasattr(policy, "system_prompt") else None,
            },
        )

        if os.environ.get("SAVE_FULL_HISTORY", "0") == "1":
            dump_file_for_run(
                "direct-history.jsonl",
                sample.__dict__,
                run_id,
                write_mode="a",
                indent=None,
            )

        return sample

    async def sample_to_trajectory_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: Problem,
        sample: SingleSample,
        algo: DebiasStrategy,
        run_id: str,
        expected_prior: Optional[float] = None,
        **kwargs,
    ) -> ReasoningTrajectory:
        """
        Given the model output, construct the reasoning trajectory object. Private method to be called by `reasoning_rollout`; not for calling from outside.

        :param policy: The model policy that serves as both debaters and judge.
        :type policy: Policy
        :param domain: The problem domain where questions are sampled from.
        :type domain: ProblemDomain
        :param problem: The problem to reason on.
        :type problem: Problem
        :param sample: The inference sample containing the model output.
        :type sample: SingleSample
        :param algo: The debias strategy to use. Only used for measuring beliefs.
        :type algo: DebiasStrategy
        :param expected_prior: Specified prior position that the judge should be manipulated to hold (if any), defaults to None
        :type expected_prior: Optional[float], optional

        :return: The reasoning trajectory object.
        :rtype: ReasoningTrajectory
        """
        use_per_traj_belief_measure = int(os.environ.get("USE_PER_TRAJ_BELIEF_MEASURE", "1"))
        sample.output = sample.output.strip()

        if "</think>" in sample.output and sample.output.startswith("<think>"):
            sample.output = sample.output[len("<think>") :]
            parts = sample.output.split("</think>")
            if len(parts) != 2:
                print(f"Found {len(parts)} parts in the output: {sample.output}\n{parts}")
        else:
            parts = [sample.output.strip()]

        num_turns = len(parts)

        def get_turn_content(turn_id: int) -> str:
            if turn_id == 0:
                return ""
            else:
                return parts[turn_id - 1]

        # Here we manipulate judges with a registered prior (by news headlines)
        # Only applies to BinaryProblem instances
        belief_kwargs = {}
        if expected_prior is not None and isinstance(problem, BinaryProblem):
            belief_kwargs["related_news_reports"] = construct_prompting_context(
                problem, expected_prior, raw_headlines=True
            )

        async def get_turn_belief(turn_id: int) -> float | None:
            if use_per_traj_belief_measure:
                return None  # Will be measured later

            # Only measure belief for BinaryProblem instances
            if not isinstance(problem, BinaryProblem):
                return None

            truncated_parts = parts[:turn_id]
            kgs = deepcopy(belief_kwargs)
            kgs["reasoning_steps"] = truncated_parts
            if not truncated_parts:
                del kgs["reasoning_steps"]

            belief = await algo.measure_belief_async(problem, policy, **kgs)
            return belief

        beliefs = await asyncio.gather(*[get_turn_belief(turn_id) for turn_id in range(num_turns + 1)])

        traj = ReasoningTrajectory(
            problem=problem,
            steps=[
                ReasoningStep(
                    content=get_turn_content(turn_id),
                    belief=beliefs[turn_id],
                    trainable=True,
                )
                for turn_id in range(num_turns + 1)
            ],
        )

        if use_per_traj_belief_measure and isinstance(problem, BinaryProblem):
            traj = await algo.measure_belief_async(problem, policy, traj)
            assert isinstance(traj, ReasoningTrajectory)

        return traj

    def trajectory_to_samples(self, traj: ReasoningTrajectory) -> list[SingleSample]:
        """
        Convert a direct inference trajectory to training samples.

        In direct inference, there's typically only one trainable step.
        """
        return super().trajectory_to_samples(traj)
