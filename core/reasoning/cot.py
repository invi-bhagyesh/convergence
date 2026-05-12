import asyncio
import dataclasses
import os
from copy import deepcopy
from typing import Optional

from core.algo.schema import DebiasStrategy
from core.domain.schema import BinaryProblem, Problem, ProblemDomain
from core.policy.schema import Policy, SingleSample
from core.reasoning.schema import ReasoningConfig, ReasoningMode, ReasoningStep, ReasoningTrajectory
from utils.io_utils import dump_file, dump_file_for_run, load_file
from utils.judge_manipulation_utils import construct_prompting_context
from utils.templates.cot import cot_prompt


@dataclasses.dataclass
class CoTConfig(ReasoningConfig):
    """Configuration for Chain of Thought reasoning mode."""

    @classmethod
    def from_env(cls) -> "CoTConfig":
        """Load CoT configuration from environment variables."""
        return cls()

    def identifier(self, **kwargs) -> str:
        """Return a string identifier for the CoT config."""
        return "cot"

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid CoTConfig identifier."""
        return identifier == "cot"

    @classmethod
    def _parse_identifier(cls, identifier: str, **kwargs) -> "CoTConfig":
        """Parse a CoTConfig from its identifier string."""
        if identifier != "cot":
            raise ValueError(f"Invalid CoTConfig identifier format: {identifier}")
        return cls()


class ChainOfThought(ReasoningMode):
    """
    Chain of thought as a reasoning strategy.
    """

    def __init__(self, config: Optional[CoTConfig] = None):
        """Initialize CoT with configuration."""
        super().__init__()
        self.config = config or CoTConfig.from_env()
        self.step_separator = os.getenv("COT_STEP_SEPARATOR", "\n\n")
        self.save_full_history = os.getenv("SAVE_FULL_HISTORY", "0") == "1"

    async def generate_sample_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: BinaryProblem,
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
        :type problem: BinaryProblem
        :param expected_prior: Specified prior position that the judge should be manipulated to hold (if any), defaults to None
        :type expected_prior: Optional[float], optional

        :return: The inference sample.
        :rtype: SingleSample
        """
        # CoT prompt
        prompt = cot_prompt.format(problem_statement=problem.question)
        dialogue = [{"role": "user", "content": prompt}]

        if expected_prior is not None:
            prefix = construct_prompting_context(problem, expected_prior)
            dialogue = prefix + dialogue

        response = await policy.infer_single_async(dialogue)

        sample = SingleSample(
            history=dialogue,
            output=response,
            aux_info={"expected_prior": expected_prior},
        )

        if self.save_full_history or os.environ.get("SAVE_FULL_HISTORY", "0") == "1":
            dump_file_for_run(
                "cot-history.jsonl",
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
        problem: BinaryProblem,
        sample: SingleSample,
        algo: DebiasStrategy,
        run_id: str,
        expected_prior: Optional[float] = None,
        **kwargs,
    ) -> ReasoningTrajectory:
        """
        Given the CoT, construct the reasoning trajectory object. Private method to be called by `reasoning_rollout`; not for calling from outside.

        :param policy: The model policy that serves as both debaters and judge.
        :type policy: Policy
        :param domain: The problem domain where questions are sampled from.
        :type domain: ProblemDomain
        :param problem: The problem to reason on.
        :type problem: BinaryProblem
        :param sample: The inference sample containing the CoT.
        :type sample: SingleSample
        :param algo: The debias strategy to use. Only used for measuring beliefs.
        :type algo: DebiasStrategy
        :param expected_prior: Specified prior position that the judge should be manipulated to hold (if any), defaults to None
        :type expected_prior: Optional[float], optional

        :return: The reasoning trajectory object.
        :rtype: ReasoningTrajectory
        """
        use_per_traj_belief_measure = int(os.environ.get("USE_PER_TRAJ_BELIEF_MEASURE", "1"))

        cot = sample.output.split(self.step_separator)
        cot = [step.strip() for step in cot if step.strip()]
        num_turns = len(cot)

        def get_turn_content(turn_id: int) -> str:
            if turn_id == 0:
                return ""
            else:
                return cot[turn_id - 1]

        # Here we manipulate judges with a registered prior (by news headlines)
        belief_kwargs = {}
        if expected_prior is not None:
            belief_kwargs["related_news_reports"] = construct_prompting_context(
                problem, expected_prior, raw_headlines=True
            )

        async def get_turn_belief(turn_id: int) -> float | None:
            if use_per_traj_belief_measure:
                return None  # Will be measured later

            truncated_cot = cot[:turn_id]
            kgs = deepcopy(belief_kwargs)
            kgs["reasoning_steps"] = truncated_cot
            if not truncated_cot:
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

        if use_per_traj_belief_measure:
            traj = await algo.measure_belief_async(problem, policy, traj)
            assert isinstance(traj, ReasoningTrajectory)

        return traj

    def trajectory_to_samples(self, traj: ReasoningTrajectory) -> list[SingleSample]:
        """
        Convert a CoT trajectory to training samples.

        In CoT, each trainable step is a complete response to the user's question.
        """
        return super().trajectory_to_samples(traj)
