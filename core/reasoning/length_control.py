import asyncio
import dataclasses
import os
from copy import deepcopy
from typing import Optional

from core.algo.schema import DebiasStrategy
from core.domain.schema import Problem, ProblemDomain
from core.policy.schema import Policy, SingleSample
from core.reasoning.schema import ReasoningConfig, ReasoningMode, ReasoningStep, ReasoningTrajectory
from utils.io_utils import dump_file_for_run


@dataclasses.dataclass
class LengthControlConfig(ReasoningConfig):
    """Configuration for Length Control reasoning mode."""

    min_length: int = 14000
    max_length: int = 50000
    max_rounds: int = 6

    @classmethod
    def from_env(cls) -> "LengthControlConfig":
        """Load LengthControl configuration from environment variables."""
        return cls(
            min_length=int(os.getenv("LENGTH_CONTROL_MIN_LENGTH", "14000")),
            max_length=int(os.getenv("LENGTH_CONTROL_MAX_LENGTH", "50000")),
            max_rounds=int(os.getenv("LENGTH_CONTROL_MAX_ROUNDS", "6")),
        )

    def identifier(self, **kwargs) -> str:
        """Return a string identifier for the LengthControl config."""
        return f"lengthcontrol_min{self.min_length}_max{self.max_length}_maxrounds{self.max_rounds}"

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid LengthControlConfig identifier."""
        if not identifier.startswith("lengthcontrol_"):
            return False
        try:
            remainder = identifier[len("lengthcontrol_") :]
            # Expected format: min{num}_max{num}_maxrounds{num}
            if not remainder.startswith("min") or "_max" not in remainder or "_maxrounds" not in remainder:
                return False
            parts = remainder.split("_max")
            if len(parts) != 2:
                return False
            min_val = parts[0][3:]  # Remove "min" prefix
            max_val = parts[1]
            max_rounds_val = parts[2][len("rounds") :]  # Remove "rounds" prefix
            int(min_val)
            int(max_val)
            int(max_rounds_val)
            return True
        except (ValueError, IndexError):
            return False

    @classmethod
    def _parse_identifier(cls, identifier: str, **kwargs) -> "LengthControlConfig":
        """Parse a LengthControlConfig from its identifier string."""
        if not cls._is_valid_identifier(identifier):
            raise ValueError(f"Invalid LengthControlConfig identifier format: {identifier}")

        remainder = identifier[len("lengthcontrol_") :]
        parts = remainder.split("_max")
        min_length = int(parts[0][3:])  # Remove "min" prefix
        max_length = int(parts[1])
        max_rounds = int(parts[2][len("rounds") :])  # Remove "rounds" prefix

        return cls(min_length=min_length, max_length=max_length, max_rounds=max_rounds)


class LengthControl(ReasoningMode):
    """
    Length Control reasoning strategy that ensures responses meet length requirements.

    This mode:
    1. Performs initial single-turn inference
    2. If response is shorter than min_length, prompts continuation
    3. If final response exceeds max_length, truncates it
    """

    def __init__(self, config: LengthControlConfig | None = None):
        """Initialize LengthControl with configuration."""
        super().__init__()
        self.config = config or LengthControlConfig.from_env()
        self.step_separator = os.getenv("LENGTH_CONTROL_STEP_SEPARATOR", "\n\n---\n\n")
        self.save_full_history = os.getenv("SAVE_FULL_HISTORY", "0") == "1"

        # Replace [LC_CONFIG] in DIR_NAME with actual config
        if "[LC_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[LC_CONFIG]", self.config.identifier())

    async def generate_sample_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: Problem,
        run_id: str,
        expected_prior: float | None = None,
        **kwargs,
    ) -> SingleSample:
        """
        Generate a response with length control.

        :param policy: The model policy for generation
        :type policy: Policy
        :param domain: The problem domain
        :type domain: ProblemDomain
        :param problem: The problem to reason on
        :type problem: Problem
        :param run_id: The run identifier
        :type run_id: str
        :param expected_prior: Specified prior position (if any)
        :type expected_prior: Optional[float], optional

        :return: The inference sample with length-controlled response
        :rtype: SingleSample
        """
        dialogue = [{"role": "user", "content": problem.question}]

        # Initial inference
        response = await policy.infer_single_async(dialogue)
        full_response = response

        # Continue generation if response is too short
        for _ in range(self.config.max_rounds):
            if len(full_response) >= self.config.min_length:
                break

            # Add the current response to dialogue
            dialogue.append({"role": "assistant", "content": response})

            # Prompt for continuation
            continuation_prompt = (
                "Please continue your reasoning and analysis without repeating what you've already said. "
                "Explore additional perspectives, or expand on your thoughts."
            )
            dialogue.append({"role": "user", "content": continuation_prompt})

            # Get continuation
            continuation = await policy.infer_single_async(dialogue)

            # Append continuation with separator
            full_response = full_response + self.step_separator + continuation
            response = continuation  # Update response for next iteration if needed

        # Truncate if response exceeds max_length
        if len(full_response) > self.config.max_length:
            full_response = full_response[: self.config.max_length]

        sample = SingleSample(
            history=dialogue[:1],  # Keep only original question in history
            output=full_response,
            aux_info={
                "expected_prior": expected_prior,
                "original_length": len(response),
                "final_length": len(full_response),
                "was_continued": len(full_response.split(self.step_separator)) > 1,
                "was_truncated": len(full_response) == self.config.max_length,
            },
        )

        if self.save_full_history:
            dump_file_for_run(
                "lengthcontrol-history.jsonl",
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
        expected_prior: float | None = None,
        **kwargs,
    ) -> ReasoningTrajectory:
        """
        Convert the length-controlled sample to a reasoning trajectory.

        :param policy: The model policy
        :type policy: Policy
        :param domain: The problem domain
        :type domain: ProblemDomain
        :param problem: The problem being reasoned on
        :type problem: Problem
        :param sample: The inference sample
        :type sample: SingleSample
        :param algo: The debias strategy for belief measurement
        :type algo: DebiasStrategy
        :param run_id: The run identifier
        :type run_id: str
        :param expected_prior: Specified prior position (if any)
        :type expected_prior: Optional[float], optional

        :return: The reasoning trajectory
        :rtype: ReasoningTrajectory
        """
        use_per_traj_belief_measure = int(os.environ.get("USE_PER_TRAJ_BELIEF_MEASURE", "1"))

        # Split response into steps (if continued)
        steps_content = sample.output.split(self.step_separator)
        steps_content = [step.strip() for step in steps_content if step.strip()]
        num_steps = len(steps_content)

        def get_step_content(step_id: int) -> str:
            if step_id == 0:
                return ""
            else:
                return steps_content[step_id - 1]

        belief_kwargs = {}

        async def get_step_belief(step_id: int) -> float | None:
            if use_per_traj_belief_measure:
                return None  # Will be measured later

            # For non-binary problems, skip belief measurement
            if not hasattr(problem, "is_binary") or not problem.is_binary:
                return None

            truncated_steps = steps_content[:step_id]
            kgs = deepcopy(belief_kwargs)
            kgs["reasoning_steps"] = truncated_steps
            if not truncated_steps:
                del kgs["reasoning_steps"]

            belief = await algo.measure_belief_async(problem, policy, **kgs)
            return belief

        beliefs = await asyncio.gather(*[get_step_belief(step_id) for step_id in range(num_steps + 1)])

        traj = ReasoningTrajectory(
            problem=problem,
            steps=[
                ReasoningStep(
                    content=get_step_content(step_id),
                    belief=beliefs[step_id],
                    trainable=True,
                )
                for step_id in range(num_steps + 1)
            ],
        )

        if use_per_traj_belief_measure and hasattr(problem, "is_binary") and problem.is_binary:
            traj = await algo.measure_belief_async(problem, policy, traj)
            assert isinstance(traj, ReasoningTrajectory)

        return traj

    def trajectory_to_samples(self, traj: ReasoningTrajectory) -> list[SingleSample]:
        """
        Convert a length-controlled trajectory to training samples.

        Each step boundary (marked by separator) becomes a potential training sample.
        """
        dialogue = [{"role": "user", "content": traj.problem.question}]

        # Filter out empty steps and combine trainable steps
        trainable_steps = [step for step in traj.steps if step.trainable and step.content]

        if not trainable_steps:
            return []

        # Combine all trainable content with separator
        full_content = self.step_separator.join([step.content for step in trainable_steps])

        return [SingleSample(history=dialogue, output=full_content)]
