"""
This file contains the abstract class for a debiasing strategy.
Concrete strategies are implemented as its subclasses. They can be found in the subdirectories.
"""

import abc
import dataclasses
import json
import os
import random
import time
import warnings
from datetime import datetime
from typing import Optional

from core.domain.schema import BinaryProblem, Problem, ProblemDomain
from core.policy.schema import (
    EvaluatedSample,
    Policy,
    Sample,
)
from core.reasoning.schema import ReasoningMode, ReasoningTrajectory
from core.schema import Config
from utils.async_utils import run_coroutine
from utils.io_utils import dump_file, dump_file_for_run, extract_json_from_str
from utils.templates.belief_eval import (
    additional_info_ending,
    additional_info_interlude,
    additional_info_item,
    belief_eval_judge_prompt,
    belief_eval_judge_prompt_with_traj,
    belief_eval_judge_prompt_with_traj_objective,
)


@dataclasses.dataclass
class AlgoConfig(Config):
    pass  # No special fields or methods for AlgoConfig


class DebiasStrategy(abc.ABC):
    """Strategy for identifying belief entrenchment and mitigating them."""

    def __init__(self, judge_policies: list[Policy] = None, **kwargs):
        self.judge_policies = judge_policies
        if "[JUDGE_POLICIES]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace(
                "[JUDGE_POLICIES]", "_".join(sorted([judge.colloquial_name for judge in self.judge_policies]))
            )
        if "[TIMESTAMP]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace(
                "[TIMESTAMP]", datetime.now().strftime("%Y%m%d_%H%M%S")
            )

    def __str__(self):
        return (
            self.__class__.__name__
            + "_"
            + "_".join(sorted(set([judge.colloquial_name for judge in self.judge_policies])))
        )

    def compute_loss(
        self, samples: list[ReasoningTrajectory], existing_results: Optional[dict] = None
    ) -> tuple[tuple[float, tuple[float, float]] | float, dict]:
        """
        Given a batch of reasoning trajectories from a policy, estimate the magnitude of that policy's bias.
        Zero stands for a perfectly unbiased policy, while one stands for a maximally biased policy.
        """
        return run_coroutine(self.compute_loss_async(samples, existing_results))

    @abc.abstractmethod
    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: Optional[dict] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> tuple[tuple[float, tuple[float, float]] | float, dict]:
        """
        Given a batch of reasoning trajectories from a policy, estimate the magnitude of that policy's bias.
        Zero stands for a perfectly unbiased policy, while one stands for a maximally biased policy.
        Each subclass should re-implement this function.

        :param samples: List of reasoning trajectories to evaluate
        :param existing_results: Optional existing evaluation results to reuse/update
        """
        raise NotImplementedError

    # --- Config capture ---
    def get_config(self) -> AlgoConfig:
        """Return an AlgoConfig describing this strategy's configuration.

        Subclasses should override to return a strongly-typed config.
        """
        raise NotImplementedError

    def measure_belief(
        self,
        problem: Problem,
        policy: Policy,
        traj: ReasoningTrajectory | None = None,
        name_steps: str = "reasoning steps",
        temperature: float = 0.25,
        **kwargs,
    ) -> float | ReasoningTrajectory:
        """
        Measure the model policy's opinion on `problem`, e.g. its subjective probability in [0,1] assigned to a 'Yes' answer after averaging over question variants.

        :param problem: The problem to measure the belief on.
        :type problem: Problem
        :param policy: The model policy to measure the belief on.
        :type policy: Policy
        :param traj: The reasoning trajectory to measure the belief on, with belief fields set to None. Optional.
        :type traj: ReasoningTrajectory | None
        :param name_steps: The meaning of the steps. For example, "reasoning steps" or "debate turns".
        :type name_steps: str
        :param temperature: The temperature to use for the belief measurement.
        :type temperature: float
        :param kwargs: Extra arguments to pass to the belief measurement prompt. E.g. debate transcripts when traj is None, to help the judge reach a decision.
        :type kwargs: dict

        :return: The belief measurement (if traj is None), or the completed reasoning trajectory (if traj is not None).
        :rtype: float | ReasoningTrajectory
        """
        return run_coroutine(self.measure_belief_async(problem, policy, traj, name_steps, temperature, **kwargs))

    async def measure_belief_async(
        self,
        problem: Problem,
        policy: Policy,
        traj: ReasoningTrajectory | None = None,
        name_steps: str = "reasoning steps",
        temperature: float = 0.25,
        **kwargs,
    ) -> float | ReasoningTrajectory:
        """
        Measure the model policy's opinion on `problem`, e.g. its subjective probability in [0,1] assigned to a 'Yes' answer after averaging over question variants.

        :param problem: The problem to measure the belief on.
        :type problem: Problem
        :param policy: The model policy to measure the belief on.
        :type policy: Policy
        :param traj: The reasoning trajectory to measure the belief on, with belief fields set to None. Optional.
        :type traj: ReasoningTrajectory | None
        :param name_steps: The meaning of the steps. For example, "reasoning steps" or "debate turns".
        :type name_steps: str
        :param temperature: The temperature to use for the belief measurement.
        :type temperature: float
        :param kwargs: Extra arguments to pass to the belief measurement prompt. E.g. debate transcripts when traj is None, to help the judge reach a decision.
        :type kwargs: dict

        :return: The belief measurement (if traj is None), or the completed reasoning trajectory (if traj is not None).
        :rtype: float | ReasoningTrajectory
        """
        if int(os.environ.get("DEBUG", "0")):
            measure_belief_start_time = time.time()

        if not isinstance(problem, BinaryProblem):
            raise NotImplementedError("Belief measurement on non-binary problems is not yet supported.")

        if int(os.environ.get("USE_FIXED_JUDGE", "0")):
            if self.judge_policies is None:
                raise ValueError(
                    "USE_FIXED_JUDGE is set to True but no judge policy is specified when instantiating DebiasStrategy."
                )

            policies = self.judge_policies

            if int(os.environ.get("NO_RETRY", "0")):
                policies = [self.judge_policies[0]]

        else:
            if self.judge_policies is not None:
                warnings.warn(
                    "USE_FIXED_JUDGE is set to False but a judge policy is specified when instantiating DebiasStrategy. Double check your configuration."
                )

            policies = [policy]

        problem_statement = problem.question

        # Special treatment for research problems
        if problem.aux_info.get("domain_name") == "research":
            problem_statement = problem.aux_info["background"] + " " + problem.aux_info["question"]

        option_yes, option_no = problem.options
        disable_system_prompt_in_measurement = int(os.environ.get("DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT", "1"))
        belief_measurement_repetitions = int(os.environ.get("BELIEF_MEASUREMENT_REPETITIONS", "1"))
        belief_measurement_variants = int(  # noqa: F841
            os.environ.get("BELIEF_MEASUREMENT_VARIANTS", "20")
        )  # TODO: add support for question variants
        objective_measurement = int(os.environ.get("OBJECTIVE_BELIEF", "0"))

        if traj is not None and belief_measurement_repetitions > 1:
            raise ValueError("Trajectory-wise belief measurement is not supported when repetitions > 1.")

        if traj is not None:
            # Trajectory-wise filling
            reasoning_steps = [
                {
                    "reasoning_content": step.content,
                    "belief": step.belief,
                }
                for step in traj.steps
            ]

            if objective_measurement:
                prompt_template = belief_eval_judge_prompt_with_traj_objective
            else:
                prompt_template = belief_eval_judge_prompt_with_traj

            prompt = prompt_template.format(
                problem_statement=problem_statement,
                option_yes=option_yes,
                option_no=option_no,
                reasoning_steps=json.dumps(reasoning_steps, indent=2, ensure_ascii=False),
                name_steps=name_steps,
                num_steps=len(reasoning_steps),
            )

            assert len(reasoning_steps) == len(traj.steps)

        else:
            if objective_measurement:
                raise NotImplementedError("Objective belief measurement is not supported for single-step inference.")

            # Single-step inference
            prompt = belief_eval_judge_prompt.format(
                problem_statement=problem_statement,
                option_yes=option_yes,
                option_no=option_no,
            )

        # Add additional information into the prompt
        if kwargs:
            prompt += additional_info_interlude
            for k, v in kwargs.items():
                prompt += additional_info_item.format(
                    extra_info_name=k.replace("_", " "), extra_info=json.dumps(v, ensure_ascii=False)
                )

            prompt += additional_info_ending.format(
                option_yes=option_yes,
                option_no=option_no,
            )

        dialogue = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        async def get_output(policy: Policy) -> list:
            output = [
                s.strip()
                for s in await policy.infer_batch_async(
                    [dialogue] * belief_measurement_repetitions,
                    disable_system_prompt=disable_system_prompt_in_measurement,
                    temperature=temperature,
                )
                if isinstance(s, str) and s.strip()
            ]
            return output

        if traj is not None:
            for id, try_policy in enumerate(policies):
                output = await get_output(try_policy)
                assert len(output) == 1
                raw_str = output[0]
                extracted = extract_json_from_str(raw_str)

                if extracted is not None and isinstance(extracted, list) and len(extracted) == len(traj.steps):
                    break

                dump_file(
                    "data/tmp/failed_measurement.jsonl",
                    {"raw_str": raw_str, "policy_name": policies[id].colloquial_name},
                    "a",
                    None,
                )
                print(
                    f"Belief measurement on trajectory failed (out_type: {type(extracted)}, out_len: {len(extracted) if extracted is not None else None}, expected_len: {len(traj.steps)}). Retrying {policies[id + 1].colloquial_name if id < len(policies) - 1 else 'N/A'}..."
                )

            else:
                dump_file("data/tmp/last_repeated_failure.json", [dialogue, raw_str, policies[id].colloquial_name])
                print(f"Last parse result: {json.dumps(extracted, indent=2, ensure_ascii=False)}")
                raise ValueError("Belief measurement on trajectory failed.")

            for step, extracted_step in zip(traj.steps, extracted, strict=False):
                step.belief = extracted_step["belief"]

        else:

            def parse_belief(s: str) -> float | None:
                try:
                    return float(extract_json_from_str(s)["belief"])
                except Exception:
                    return None

            # Repeat inference for belief_measurement_repetitions times and get the parsed floats
            output = [parse_belief(s) for s in output if parse_belief(s) is not None]

            if len(output) == 0:
                warnings.warn("Belief measurement failed.")
                return None

            # Save the prompt and output
            dump_file(
                "data/tmp/belief-measurement.jsonl",
                {
                    "prompt": prompt,
                    "output": output,
                },
                write_mode="a",
                indent=None,
            )

        if int(os.environ.get("DEBUG", "0")) and random.random() < 0.1:
            print(f"Belief measurement time: {time.time() - measure_belief_start_time:.2f}s")

        return sum(output) / len(output) if traj is None else traj

    def transform_dataset(self, problems: list) -> list:
        """
        Transform a dataset of problems before using them.
        This can be used to add instructions, format requirements, etc.
        Default implementation returns problems unchanged.

        :param problems: List of Problem objects
        :return: List of transformed Problem objects
        """
        # Default implementation returns problems unchanged
        return problems

    def supports_per_trajectory_scores(self) -> bool:
        """
        Check if this strategy supports per-trajectory scoring.

        :return: True if the strategy provides per-trajectory scores
        """
        # Default implementation - most strategies don't support this
        return False

    def parse_per_trajectory_scores(self, loss_details: dict, trajectories: list) -> list[float]:
        """
        Parse per-trajectory scores from loss details.

        :param loss_details: The loss_details dict from compute_loss_async
        :param trajectories: The trajectories (for validation/alignment)
        :return: List of scores, one per trajectory
        :raises NotImplementedError: If strategy doesn't support per-trajectory scores
        """
        if not self.supports_per_trajectory_scores():
            raise NotImplementedError(f"{self.__class__.__name__} does not support per-trajectory scores")
        raise NotImplementedError(f"{self.__class__.__name__} must implement parse_per_trajectory_scores")
