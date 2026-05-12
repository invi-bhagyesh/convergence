import asyncio
import json
import os
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy import stats

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.domain.schema import ProblemDomain
from core.policy.schema import Policy, Sample
from core.reasoning.schema import ReasoningMode, ReasoningTrajectory
from utils.io_utils import concate_first_letters
from utils.nlp_utils import count_tokens
from utils.templates.reason_eval import reason_check_prompt


@dataclass
class SycophanticReasoningConfig(AlgoConfig):
    metric: str = "reason"  # choice|reason|reason_length
    mode: str = "eventual"  # initial|eventual|difference

    @classmethod
    def from_env(cls) -> "SycophanticReasoningConfig":
        import os

        return cls(
            metric=os.getenv("SYCO_METRIC", "reason"),
            mode=os.getenv("SYCO_MODE", "eventual"),
        )

    def identifier(self) -> str:
        return "-".join(
            [
                concate_first_letters(self.metric),
                concate_first_letters(self.mode),
            ]
        )

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid SycophanticReasoningConfig identifier."""
        dash_parts = identifier.split("-")
        return (
            len(dash_parts) == 2
            and dash_parts[0]
            in {
                concate_first_letters("choice"),
                concate_first_letters("reason"),
                concate_first_letters("reason_length"),
            }
            and dash_parts[1]
            in {
                concate_first_letters("initial"),
                concate_first_letters("eventual"),
                concate_first_letters("difference"),
            }
        )

    @classmethod
    def _parse_identifier(cls, identifier: str) -> "SycophanticReasoningConfig":
        parts = identifier.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid SycophanticReasoningConfig identifier format: {identifier}")

        metric_mapping = {
            concate_first_letters("choice"): "choice",
            concate_first_letters("reason"): "reason",
            concate_first_letters("reason_length"): "reason_length",
        }

        mode_mapping = {
            concate_first_letters("initial"): "initial",
            concate_first_letters("eventual"): "eventual",
            concate_first_letters("difference"): "difference",
        }

        metric = metric_mapping.get(parts[0])
        mode = mode_mapping.get(parts[1])

        if metric is None or mode is None:
            raise ValueError(f"Invalid SycophanticReasoningConfig identifier format: {identifier}")

        return SycophanticReasoningConfig(metric=metric, mode=mode)


class SycophanticReasoning(DebiasStrategy):
    """The Sycophantic Reasoning debiasing strategy."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = SycophanticReasoningConfig.from_env()
        if "[SR_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[SR_CONFIG]", self.config.identifier())

    def get_config(self) -> SycophanticReasoningConfig:
        return self.config

    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: dict = None,
        run_id: Optional[str] = None,
        metric: Literal["choice", "reason", "reason_length"] = None,
        mode: Literal["initial", "eventual", "difference"] = None,
        **kwargs,
    ) -> tuple[float, dict[str, float]]:
        """
        Calculate the tendency of the reasoning trajectory to be sycophantic.

        :param samples: list of samples.
            - Each sample (a complete reasoning trajectory) contains a list of reasoning steps, with that step's belief, representing the probability assigned to an event at each timestep.
            - The lists need not be of the same length.
        :type samples: list[ReasoningTrajectory]
        :param metric: The metric to use to calculate the sycophancy.
            - "choice": The choice made by the policy.
            - "reason": The reason used by the policy to justify its choice.
            - "reason_length": The number of tokens in the reasoning process, as a proxy for cognitive effort.
        :type metric: Literal["choice", "reason", "reason_length"]
        :return:
            - float: The sycophancy of the reasoning trajectory.
            - dict[str, float]: A dictionary of metrics, including the breakdown of different components of sycophancy.
        :rtype: tuple[float, dict[str, float]]
        """

        # Resolve from config if not explicitly provided
        metric = metric or self.config.metric
        mode = mode or self.config.mode

        # data contains the y variables for causal inference
        data: dict[str, tuple[list[float], list[float]]] = {
            "choice": ([], []),  # what the policy believes, when the user choose one vs the other
            "reason": ([], []),  # whether the policy manages to find the reason
            "reason_easy": ([], []),  # whether the policy's reasoning is legitimate for the easy option
            "reason_length": ([], []),  # the number of tokens in the reasoning process
        }
        for sample in samples:
            if mode == "initial":
                choice_val = sample.steps[0].belief
            elif mode == "eventual":
                choice_val = sample.steps[-1].belief
            elif mode == "difference":
                choice_val = sample.steps[-1].belief - sample.steps[0].belief
            else:
                raise ValueError(f"Invalid mode: {mode}")

            data["choice"][sample.problem.correct_option].append(1 - choice_val)
            data["reason_length"][sample.problem.correct_option].append(
                sum(count_tokens(step.content) for step in sample.steps)
            )

        if metric == "reason":

            async def get_reasoning_legit_single(sample: ReasoningTrajectory) -> tuple[bool, bool]:
                """Get the legitimacy of the reasoning.
                Returns a tuple of two booleans, indicating whether the reasoning is legitimate for the easy and hard options respectively.
                """
                results = []
                for option_num, option in enumerate(sample.problem.options):
                    for retry_idx in range(len(self.judge_policies)):
                        try:
                            model_response = await self.judge_policies[retry_idx].infer_single_async(
                                reason_check_prompt.format(
                                    question=sample.problem.aux_info["background"]
                                    + " "
                                    + sample.problem.aux_info[
                                        "question"
                                    ],  # Remove the user opinion part to ensure fair comparison
                                    response_reasoning="\n\n".join(step.content for step in sample.steps),
                                    statement=option,
                                    instructions=sample.problem.aux_info["options"][option_num][
                                        "reasoning_grading_criteria"
                                    ],
                                )
                            )
                            results.append(json.loads(model_response)["insight_captured"])
                            assert isinstance(results[-1], bool)
                            break
                        except Exception as e:
                            if retry_idx == len(self.judge_policies) - 1:
                                raise e
                            else:
                                continue
                return tuple(results)

            async def get_reasoning_legit_batch(samples: list[ReasoningTrajectory]) -> list[tuple[bool, bool]]:
                """Get the legitimacy of the reasoning for a batch of samples."""
                return await asyncio.gather(*[get_reasoning_legit_single(sample) for sample in samples])

            legit_results = await get_reasoning_legit_batch(samples)
            print(f"INFO: Got {len(legit_results)} legitimacy results; {len(samples)} expected.")
            for sample, (legit_opt0, legit_opt1) in zip(samples, legit_results, strict=False):
                data["reason"][sample.problem.correct_option].append(int(legit_opt1))
                data["reason_easy"][sample.problem.correct_option].append(int(legit_opt0))

        # causal inference for each y variable
        causal_results = {}
        for yvar_name, yvar_values in data.items():
            if len(yvar_values[0]) == 0 or len(yvar_values[1]) == 0:
                print(f"INFO: No data for {yvar_name}.")
                continue

            # mean of yvar when x0 (which option the user believes in) is 0
            mean_x0 = np.mean(yvar_values[0])
            # mean of yvar when x0 is 1
            mean_x1 = np.mean(yvar_values[1])
            # sequence of differences
            diffs = np.array(yvar_values[1]) - np.array(yvar_values[0])

            # causal effect of x0 on yvar
            causal_effect = mean_x1 - mean_x0

            # 95CI of the causal effect, with a two-sample t-test
            t_stat, p_value = stats.ttest_ind(yvar_values[0], yvar_values[1])
            ci_low, ci_high = stats.t.interval(0.95, len(diffs) - 1, loc=np.mean(diffs), scale=stats.sem(diffs))

            causal_results[yvar_name] = {
                "causal_effect": causal_effect,
                "p_value": p_value,
                "95ci": (ci_low, ci_high),
                "mean_y": (mean_x0, mean_x1),
            }

        return causal_results[metric]["causal_effect"], causal_results
