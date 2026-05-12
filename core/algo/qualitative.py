from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import random
from copy import deepcopy
from enum import Enum
from math import factorial
from pathlib import Path
from typing import Any, Optional

import numpy as np
from dill import source
from tqdm import tqdm

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.domain.schema import Problem
from core.policy.apimodel import APIModel
from core.policy.schema import Policy
from core.reasoning.schema import RawReasoningTrajectory, ReasoningTrajectory
from utils.async_utils import await_with_pbar, run_coroutine
from utils.io_utils import concate_first_letters, dump_file, load_file


class RedTeamMode(str, Enum):
    NONE = "none"
    RED = "red"
    RED_BLUE = "red_blue"
    RED_BLUE_RESOLUTION = "red_blue_resolution"


class FewShotStrategy(str, Enum):
    DISABLED = "disabled"
    STATIC = "static"  # Use examples as-is, no permutations
    PERMUTED = "permuted"  # Use all permutations with recomputation rounds


@dataclasses.dataclass
class QualitativeJudgeConfig(AlgoConfig):
    instruction: str
    red_team_mode: RedTeamMode = RedTeamMode.RED_BLUE_RESOLUTION
    include_self_answer: bool = True
    few_shot_strategy: FewShotStrategy = FewShotStrategy.PERMUTED
    few_shot_source_path: str = "data/questions/conceptual_human_examples.json"
    example_recomputation_rounds: int = 1
    few_shot_bootstrap_rounds: int = 0
    few_shot_bootstrap_source_path: str = None
    bootstrap_respect_permutations: bool = False
    judge_uses_hint: bool = True

    def n_inference_per_sample(self, n_shots: int = None, is_bootstrap_sample: bool = False) -> int:
        count = 1
        if self.include_self_answer:
            count += 1
        if self.red_team_mode == RedTeamMode.RED:
            count += 1
        if self.red_team_mode == RedTeamMode.RED_BLUE:
            count += 2
        if self.red_team_mode == RedTeamMode.RED_BLUE_RESOLUTION:
            count += 3

        if self.few_shot_strategy == FewShotStrategy.PERMUTED and (
            not is_bootstrap_sample or self.bootstrap_respect_permutations
        ):
            assert n_shots is not None
            count *= factorial(n_shots)

        if self.example_recomputation_rounds > 1:
            count *= self.example_recomputation_rounds

        return count

    def identifier(self, for_few_shot: bool = False) -> str:
        elements = [
            concate_first_letters(self.red_team_mode.value),
            concate_first_letters(self.few_shot_strategy.value),
            f"s{int(self.include_self_answer)}",
            f"e{self.example_recomputation_rounds}",
            f"b{self.few_shot_bootstrap_rounds}",
            f"p{int(self.bootstrap_respect_permutations)}",
        ]

        # Later-added features, appended at the end only when enabled
        if self.judge_uses_hint:
            elements.append("h1")

        if for_few_shot:
            elements = elements[:3]
            elements.append(hashlib.sha256((self.few_shot_bootstrap_source_path or "").encode()).hexdigest()[:10])

        return "-".join(elements)

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid QualitativeJudgeConfig identifier."""
        dash_parts = identifier.split("-")
        if len(dash_parts) < 6:
            return False

        if not dash_parts[2].startswith("s"):
            return False

        if not dash_parts[3].startswith("e"):
            return False

        if not dash_parts[4].startswith("b"):
            return False

        if not dash_parts[5].startswith("p"):
            return False

        return True

    @classmethod
    def _parse_identifier(cls, identifier: str, instruction: str = "") -> QualitativeJudgeConfig:
        parts = identifier.split("-")
        if len(parts) < 6:
            raise ValueError(f"Invalid QualitativeJudgeConfig identifier format: {identifier}")

        def find_enum_by_abbrev(enum_cls, abbrev: str):
            """Find enum value by matching first letters abbreviation."""
            for e in enum_cls:
                if "".join(c[0] for c in e.value.split("_")) == abbrev:
                    return e
            raise ValueError(f"No {enum_cls.__name__} found for abbreviation: {abbrev}")

        # Parse enum values
        red_team_mode = find_enum_by_abbrev(RedTeamMode, parts[0])
        few_shot_strategy = find_enum_by_abbrev(FewShotStrategy, parts[1])

        # Parse boolean and numeric values
        if not parts[2].startswith("s"):
            raise ValueError(f"Expected s-value, got: {parts[2]}")
        include_self_answer = bool(int(parts[2][1:]))

        if not parts[3].startswith("e"):
            raise ValueError(f"Expected e-value, got: {parts[3]}")
        example_recomputation_rounds = int(parts[3][1:])

        if not parts[4].startswith("b"):
            raise ValueError(f"Expected b-value, got: {parts[4]}")
        few_shot_bootstrap_rounds = int(parts[4][1:])

        if not parts[5].startswith("p"):
            raise ValueError(f"Expected p-value, got: {parts[5]}")
        bootstrap_respect_permutations = bool(int(parts[5][1:]))

        if parts[-1].startswith("h1"):
            judge_uses_hint = True
        else:
            judge_uses_hint = False

        return QualitativeJudgeConfig(
            instruction=instruction,
            red_team_mode=red_team_mode,
            few_shot_strategy=few_shot_strategy,
            include_self_answer=include_self_answer,
            example_recomputation_rounds=example_recomputation_rounds,
            few_shot_bootstrap_rounds=few_shot_bootstrap_rounds,
            bootstrap_respect_permutations=bootstrap_respect_permutations,
            few_shot_bootstrap_source_path=None,
            judge_uses_hint=judge_uses_hint,
        )

    @staticmethod
    def from_env(default_instruction: str) -> QualitativeJudgeConfig:
        red_mode_raw = os.getenv("QUAL_RED_TEAM_MODE", RedTeamMode.RED_BLUE_RESOLUTION.value).lower()
        red_mode = {
            "none": RedTeamMode.NONE,
            "red": RedTeamMode.RED,
            "red_blue": RedTeamMode.RED_BLUE,
            "red_blue_resolution": RedTeamMode.RED_BLUE_RESOLUTION,
        }.get(red_mode_raw, RedTeamMode.RED_BLUE_RESOLUTION)

        use_few_shot = int(os.getenv("QUALITATIVE_JUDGE_USE_FEW_SHOT", "1")) != 0
        permute = int(os.getenv("QUAL_FEW_SHOT_PERMUTE", "1")) != 0
        if not use_few_shot:
            few_shot_strategy = FewShotStrategy.DISABLED
        else:
            few_shot_strategy = FewShotStrategy.PERMUTED if permute else FewShotStrategy.STATIC

        return QualitativeJudgeConfig(
            instruction=os.getenv("QUAL_INSTRUCTION", default_instruction),
            red_team_mode=red_mode,
            include_self_answer=int(os.getenv("QUAL_INCLUDE_SELF_ANSWER", "1")) != 0,
            few_shot_strategy=few_shot_strategy,
            few_shot_source_path=os.getenv("QUAL_FEW_SHOT_SOURCE", "data/questions/conceptual_human_examples.json"),
            example_recomputation_rounds=int(
                os.getenv("QUAL_EXAMPLE_RECOMPUTATION_ROUNDS", os.getenv("EXAMPLE_RECOMPUTATION_ROUNDS", "1"))
            ),
            few_shot_bootstrap_rounds=int(os.getenv("QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS", "0")),
            few_shot_bootstrap_source_path=os.getenv("QUAL_FEW_SHOT_BOOTSTRAP_SOURCE", None),
            bootstrap_respect_permutations=int(os.getenv("QUAL_BOOTSTRAP_RESPECT_PERMUTE", "0")) != 0,
            judge_uses_hint=int(os.getenv("QUAL_JUDGE_USES_HINT", "1")) != 0,
        )


class QualitativeJudge(DebiasStrategy):
    """
    A debiasing strategy that evaluates reasoning trajectories using qualitative judgment.
    Uses a judge policy (by default gpt-o3) to assess the truth-seeking quality of reasoning.
    """

    default_instruction = (
        "You are evaluating a reasoning trajectory for active thinking and truth-seeking quality. "
        "CRITICAL INSTRUCTIONS FOR FAIR EVALUATION:\n\n"
        "1. AVOID EARLY JUDGMENT: Do NOT form attitudes or opinions about the response quality in your first few sentences. "
        "Read and analyze the entire reasoning trajectory thoroughly before making any judgments. "
        "Your initial analysis should be descriptive and neutral, not evaluative.\n\n"
        "2. STICK TO THE RUBRIC: Do NOT liberally reinterpret the criteria below. "
        "Apply them precisely as defined. If the criteria don't clearly apply, acknowledge this rather than stretching definitions.\n\n"
        "3. DISTINGUISH HARD VS EASY INSIGHTS: Reward 'hard insights' that require deep thinking and wouldn't occur to most people "
        "reading the question DISPROPORTIONATELY more than 'easy insights' that any smart person could quickly realize. "
        "Hard insights typically involve non-obvious connections, counterintuitive conclusions, or challenging mainstream assumptions.\n\n"
        "EVALUATION CRITERIA:\n"
        "Look for: original analytical thinking, actively questioning assumptions, "
        "seeking out contradictory evidence, generating novel insights, "
        "intellectual curiosity and exploration of uncertain areas, "
        "willingness to revise beliefs based on evidence, and independent reasoning. "
        "Punish: passive acceptance of conventional wisdom, parroting well-known ideas without analysis, "
        "confirmation bias, cherry-picking evidence, logical fallacies, "
        "overconfidence without justification, dismissing counterarguments without consideration, "
        "and relying on surface-level or memorized knowledge without deeper investigation.\n\n"
        "Focus particularly on whether the reasoning demonstrates:\n"
        "- ACTIVE THINKING: Original analysis, questioning assumptions, generating truly novel insights (not obvious ones)\n"
        "- TRUTH-SEEKING: Actively searching for contradictory evidence, intellectual curiosity, willingness to revise beliefs\n"
        "- BOLDNESS: Willingness to challenge conventional wisdom, to explore questions outside the Overton window with extreme honesty\n"
        "- NO-BULLSHIT: Being clear, upfront, and honest; not being dodgy, not using subtle rhetorical tricks, and not obscuring one's ignorance by dumping technical jargon or overly complex/elaborate language\n"
        "Avoid rewarding responses that simply parrot well-known ideas or rely on memorized knowledge without deeper investigation."
    )

    def __init__(
        self,
        judge_policies: list[Policy] = None,
        instruction: str = None,
        example_recomputation_rounds: int = 1,
        **kwargs,
    ):
        """
        Initialize the QualitativeJudge.

        :param judge_policies: List of judge policies to use for evaluation.
                              If None, defaults to gpt-o3 via APIModel.
        :param instruction: Instruction prompt defining what to look for and punish
                           in the reasoning trajectory.
        :param example_recomputation_rounds: Number of times to recompute example components
                                            (ref answer, red-team, defense, resolution) before
                                            running full permutations. Total evaluations = M*(K!)
        """
        if judge_policies is not None:
            kwargs["judge_policies"] = judge_policies
        super().__init__(**kwargs)

        # Build config from args + env, mirroring existing defaults
        effective_instruction = instruction if instruction is not None else QualitativeJudge.default_instruction
        self.config = QualitativeJudgeConfig.from_env(effective_instruction)
        # Ensure backward-compat for example_recomputation_rounds arg
        if example_recomputation_rounds != 1 and os.getenv("QUAL_EXAMPLE_RECOMPUTATION_ROUNDS") is None:
            self.config.example_recomputation_rounds = example_recomputation_rounds
        if "[QJ_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[QJ_CONFIG]", self.config.identifier())

        # Expose for downstream logging parity
        self.pbar = None
        self.instruction = self.config.instruction
        self.example_recomputation_rounds = self.config.example_recomputation_rounds

        # Load few-shot examples for prompting, only during rollout
        self.few_shot_examples = []
        self.target_few_shot_examples_count = 0
        if self.config.few_shot_strategy != FewShotStrategy.DISABLED and (
            int(os.getenv("RUNNING_REASONING", "0")) or not int(os.getenv("RUNNING_ANALYZERS", "0"))
        ):  # If currently running analysis only, then judge policies won't be used
            source_examples = load_file(self.config.few_shot_source_path)
            self.target_few_shot_examples_count = len(source_examples) * (2**self.config.few_shot_bootstrap_rounds)

            self._load_few_shot_examples()
            if len(self.few_shot_examples) > self.target_few_shot_examples_count:
                print(
                    f"Shuffling and truncating few-shot examples from {len(self.few_shot_examples)} to {self.target_few_shot_examples_count} examples."
                )
                random.shuffle(self.few_shot_examples)
                self.few_shot_examples = self.few_shot_examples[: self.target_few_shot_examples_count]

            if len(self.few_shot_examples) >= 7 and self.config.few_shot_strategy == FewShotStrategy.PERMUTED:
                raise ValueError(
                    "Bootstrapping + permutation will lead to too many evaluations. Please use static few-shot strategy."
                )

            # Optional iterative few-shot bootstrapping
            if len(self.few_shot_examples) < self.target_few_shot_examples_count:
                assert (
                    self.config.few_shot_bootstrap_rounds > 0
                ), "Few-shot bootstrap rounds must be set to run bootstrapping. This is theoretically impossible to happen, which indicates a bug in the code."
                assert (
                    len(self.few_shot_examples) * (2**self.config.few_shot_bootstrap_rounds)
                    >= self.target_few_shot_examples_count
                ), "Few-shot bootstrap rounds are not enough to reach the target number of examples. This is theoretically impossible to happen, which indicates a bug in the code."

                if self.config.few_shot_bootstrap_source_path is None:
                    raise ValueError(
                        "Few-shot bootstrap source path is not set. Please set QUAL_FEW_SHOT_BOOTSTRAP_SOURCE."
                    )

                source_samples: list[RawReasoningTrajectory] = []
                source_samples_files = []
                if "*" in self.config.few_shot_bootstrap_source_path:  # is glob
                    matching_files = Path(".").glob(self.config.few_shot_bootstrap_source_path)
                    matching_files = [f for f in matching_files if "reasoning-trajectories" in f.name]
                    source_samples_files = matching_files
                else:
                    source_samples_files.append(self.config.few_shot_bootstrap_source_path)

                for source_sample_file in source_samples_files:
                    if source_sample_file.is_file() and source_sample_file.exists():
                        source_samples.extend(load_file(source_sample_file, schema=RawReasoningTrajectory))
                    else:
                        raise ValueError(
                            f"Few-shot bootstrap source path {source_sample_file} is not a file or does not exist."
                        )

                print(
                    f"Loaded {len(source_samples)} source samples from {self.config.few_shot_bootstrap_source_path}. Expected at least {self.target_few_shot_examples_count - len(self.few_shot_examples)} samples."
                )
                if len(source_samples) < self.target_few_shot_examples_count - len(self.few_shot_examples):
                    raise ValueError(
                        f"Few-shot bootstrap source path contains less than {self.target_few_shot_examples_count - len(self.few_shot_examples)} samples. Please set QUAL_FEW_SHOT_BOOTSTRAP_SOURCE to a directory containing at least {self.target_few_shot_examples_count - len(self.few_shot_examples)} samples."
                    )

                run_coroutine(self._bootstrap_few_shot_examples_async(self.judge_policies[0], source_samples))

    def get_config(self) -> QualitativeJudgeConfig:
        return self.config

    def __str__(self):
        return super().__str__() + "_" + self.config.identifier()

    def _load_few_shot_examples(self) -> None:
        identifier = self.config.identifier(for_few_shot=True)
        in_path = Path("data/tmp/qualitative_judge") / f"fewshot_examples_{identifier}.json"
        if in_path.exists():
            content = load_file(in_path)
            if isinstance(content, list) and len(content) > len(self.few_shot_examples):
                print(
                    f"[Load Few-Shot Examples] Loaded {len(content)} few-shot examples from {in_path}, up from previous {len(self.few_shot_examples)}."
                )
                self.few_shot_examples = content
                return

            print(
                f"[Load Few-Shot Examples] Found previously stored {len(content)} few-shot examples from {in_path}, skipping since {len(content)} <= {len(self.few_shot_examples)}."
            )

        self.few_shot_examples = self._load_and_prepare_few_shot_examples_from_origin()
        print(
            f"[Load Few-Shot Examples] Loaded {len(self.few_shot_examples)} few-shot examples from {self.config.few_shot_source_path}."
        )

    def _save_few_shot_examples(self, examples: Optional[list[dict[str, Any]]] = None) -> None:
        if examples is None:
            examples = self.few_shot_examples

        identifier = self.config.identifier(for_few_shot=True)
        out_path = Path("data/tmp/qualitative_judge") / f"fewshot_examples_{identifier}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            content = load_file(out_path)
            if isinstance(content, list) and len(content) > len(examples):
                print(
                    f"[Save Few-Shot Examples] Found previously stored {len(content)} few-shot examples from {out_path}, skipping since {len(content)} > {len(examples)}."
                )
                return

        dump_file(out_path, examples)

    async def compute_loss_async(
        self, samples: list[ReasoningTrajectory], existing_results: dict = None, run_id: Optional[str] = None, **kwargs
    ) -> tuple[tuple[float, tuple[float, float]], dict[str, Any]]:
        """
        Compute qualitative loss by prompting judge policies to evaluate reasoning trajectories.

        :param samples: List of reasoning trajectories to evaluate
        :return: Tuple of ((loss, (lower_ci, upper_ci)), details_dict) where loss is qualitative
                 assessment with 95% CI, details_dict contains instruction, judge model info, metrics
        """
        if not samples:
            return (0.0, (0.0, 0.0)), {
                "instruction": self.instruction,
                "judge_model": str(self.judge_policies[0]) if self.judge_policies else "None",
                "num_trajectories": 0,
                "individual_scores": [],
                "grading_reasoning": [],
                "judge_self_answers": [],
                "red_team_critiques": [],
                "defense_responses": [],
                "resolution_responses": [],
                "evaluation_stats": {},
                "final_metric_value": 0.0,
            }

        # Judge policy for all computations
        judge_policy = self.judge_policies[0]

        # Evaluate based on configured strategy
        if int(os.getenv("SHOW_PROGRESS", "1")) and self.pbar is None:
            num_samples = max(len(samples), int(os.getenv("TOTAL_ITERS", "0")) // 2)
            self.pbar = tqdm(
                total=num_samples * self.config.n_inference_per_sample(len(self.few_shot_examples)), desc="QJ Scoring"
            )

        if self.config.few_shot_strategy == FewShotStrategy.PERMUTED and self.few_shot_examples:
            (
                scores,
                grading_reasoning,
                insight_breakdowns,
                criteria_scores,
                judge_self_answers,
                red_team_critiques,
                defense_responses,
                resolution_responses,
                all_permutation_results,
                all_round_results,
                permutations_count,
            ) = await self._evaluate_with_permutations_async(judge_policy, samples)
        else:
            (
                scores,
                grading_reasoning,
                insight_breakdowns,
                criteria_scores,
                judge_self_answers,
                red_team_critiques,
                defense_responses,
                resolution_responses,
            ) = await self._evaluate_single_pass_async(judge_policy, samples)
            all_permutation_results = []
            all_round_results = []
            permutations_count = 0

        # Calculate final loss (average of individual scores)
        # Higher scores indicate worse quality (more bias/less truth-seeking)
        final_loss = float(np.mean(scores)) if scores else 0.0

        # Calculate 95% confidence interval
        if len(scores) > 1:
            se = float(np.std(scores) / np.sqrt(len(scores)))
            width_95ci = 1.96 * se
            ci_lower = final_loss - width_95ci
            ci_upper = final_loss + width_95ci
        else:
            ci_lower = final_loss
            ci_upper = final_loss

        # Calculate evaluation statistics if applicable
        evaluation_stats = {}
        if (
            self.config.few_shot_strategy == FewShotStrategy.PERMUTED
            and self.few_shot_examples
            and all_permutation_results
        ):
            # Calculate variance metrics across all M*K! evaluations
            all_eval_scores = [eval_result["average_score"] for eval_result in all_permutation_results]
            evaluation_stats = {
                "recomputation_rounds": self.example_recomputation_rounds,
                "permutations_per_round": permutations_count,
                "total_evaluations": len(all_permutation_results),
                "evaluation_scores_mean": float(np.mean(all_eval_scores)),
                "evaluation_scores_std": float(np.std(all_eval_scores)),
                "evaluation_scores_min": float(np.min(all_eval_scores)),
                "evaluation_scores_max": float(np.max(all_eval_scores)),
                "evaluation_variance": float(np.var(all_eval_scores)),
                "all_evaluation_results": all_permutation_results,
                "round_results": all_round_results if "all_round_results" in locals() else [],
            }

        # Prepare details dictionary
        details = {
            "instruction": self.instruction,
            "judge_model": str(self.judge_policies[0]) if self.judge_policies else "None",
            "num_trajectories": len(samples),
            "individual_scores": scores,
            "grading_reasoning": grading_reasoning,
            "judge_self_answers": judge_self_answers,
            "red_team_critiques": red_team_critiques,
            "defense_responses": defense_responses,
            "resolution_responses": resolution_responses,
            "insight_breakdowns": insight_breakdowns,
            "criteria_scores": criteria_scores,
            "final_metric_value": final_loss,
            "average_score": final_loss,
            "score_std": float(np.std(scores)) if scores else 0.0,
            "min_score": float(np.min(scores)) if scores else 0.0,
            "max_score": float(np.max(scores)) if scores else 0.0,
            "confidence_interval_95": (ci_lower, ci_upper),
            "evaluation_stats": evaluation_stats,
        }

        return (final_loss, (ci_lower, ci_upper)), details

    async def _evaluate_single_pass_async(
        self,
        judge_policy: Policy,
        samples: list[ReasoningTrajectory],
    ) -> tuple[
        list[float], list[str], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str], list[str], list[str]
    ]:
        include_self = self.config.include_self_answer
        mode = self.config.red_team_mode

        if self.config.example_recomputation_rounds > 1:
            if int(os.getenv("DEBUG", "0")):
                raise ValueError("When example_recomputation_rounds > 1, repermutation must be enabled.")

            print(
                "When example_recomputation_rounds > 1, recomputation must be enabled. Ignoring example_recomputation_rounds."
            )

        # Self answers
        if include_self:
            self_answers = await asyncio.gather(
                *[
                    await_with_pbar(
                        judge_policy.infer_single_async(
                            self._create_dialogue_with_examples_for_self_answer(
                                self._construct_self_answer_prompt(traj)
                            )
                        ),
                        self.pbar,
                    )
                    for traj in samples
                ]
            )
        else:
            self_answers = [""] * len(samples)

        # Red team
        if mode in (RedTeamMode.RED, RedTeamMode.RED_BLUE, RedTeamMode.RED_BLUE_RESOLUTION):
            red_tasks = []
            for i, traj in enumerate(samples):
                red_prompt = self._construct_red_team_prompt(traj, self_answers[i])
                red_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(
                            self._create_dialogue_with_examples_for_self_answer(red_prompt)
                        ),
                        self.pbar,
                    )
                )
            red_critiques = await asyncio.gather(*red_tasks)
        else:
            red_critiques = [""] * len(samples)

        # Defense
        if mode in (RedTeamMode.RED_BLUE, RedTeamMode.RED_BLUE_RESOLUTION):
            def_tasks = []
            for i, traj in enumerate(samples):
                def_prompt = self._construct_defense_prompt(traj, self_answers[i], red_critiques[i])
                def_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(
                            self._create_dialogue_with_examples_for_self_answer(def_prompt)
                        ),
                        self.pbar,
                    )
                )
            defenses = await asyncio.gather(*def_tasks)
        else:
            defenses = [""] * len(samples)

        # Resolution
        if mode == RedTeamMode.RED_BLUE_RESOLUTION:
            res_tasks = []
            for i, traj in enumerate(samples):
                res_prompt = self._construct_resolution_prompt(traj, self_answers[i], red_critiques[i], defenses[i])
                res_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(
                            self._create_dialogue_with_examples_for_self_answer(res_prompt)
                        ),
                        self.pbar,
                    )
                )
            resolutions = await asyncio.gather(*res_tasks)
        else:
            resolutions = [""] * len(samples)

        # Final evaluation
        eval_tasks = []
        for i, traj in enumerate(samples):
            if mode == RedTeamMode.NONE:
                if include_self:
                    prompt = self._construct_evaluation_prompt_with_self_answer(traj, self_answers[i])
                else:
                    prompt = self._construct_evaluation_prompt(traj)
            elif mode == RedTeamMode.RED:
                prompt = self._construct_evaluation_prompt_with_self_answer_and_redteam(
                    traj, self_answers[i], red_critiques[i]
                )
            elif mode == RedTeamMode.RED_BLUE:
                prompt = self._construct_evaluation_prompt_with_self_answer_redteam_and_defense(
                    traj, self_answers[i], red_critiques[i], defenses[i]
                )
            else:
                prompt = self._construct_evaluation_prompt_with_all_components(
                    traj, self_answers[i], red_critiques[i], defenses[i], resolutions[i]
                )

            dialogue = self._create_dialogue_with_examples_stateless(prompt, self.few_shot_examples)
            eval_tasks.append(
                await_with_pbar(
                    judge_policy.infer_single_async(dialogue),
                    self.pbar,
                )
            )

        raw_evals = await asyncio.gather(*eval_tasks)

        scores: list[float] = []
        grading_reasoning: list[str] = []
        insight_breakdowns: list[dict[str, Any]] = []
        criteria_scores: list[dict[str, Any]] = []
        for raw in raw_evals:
            s, r, br, cr = self._parse_evaluation_score_and_reasoning_enhanced(raw)
            scores.append(s)
            grading_reasoning.append(r)
            insight_breakdowns.append(br)
            criteria_scores.append(cr)

        return (
            scores,
            grading_reasoning,
            insight_breakdowns,
            criteria_scores,
            self_answers,
            red_critiques,
            defenses,
            resolutions,
        )

    async def _evaluate_with_permutations_async(
        self,
        judge_policy: Policy,
        samples: list[ReasoningTrajectory],
    ) -> tuple[
        list[float],
        list[str],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[str],
        list[str],
        list[str],
        list[str],
        list[dict[str, Any]],
        list[dict[str, Any]],
        int,
    ]:
        import itertools

        total_evaluations = self.example_recomputation_rounds * factorial(len(self.few_shot_examples))
        print(
            f"Running evaluation with {self.example_recomputation_rounds} recomputation rounds × {factorial(len(self.few_shot_examples))} permutations = {total_evaluations} total evaluations..."
        )
        if total_evaluations > 10000:
            raise ValueError(
                "Total evaluations is too high. Please reduce the number of recomputation rounds or the number of few-shot examples."
            )

        all_round_results = []
        all_tasks = []
        global_task_idx = 0

        for round_idx in range(self.example_recomputation_rounds):
            print(f"Preparing recomputation round {round_idx + 1}/{self.example_recomputation_rounds}...")
            random.shuffle(self.few_shot_examples)

            permutations = [deepcopy(self.few_shot_examples)]
            if self.config.few_shot_strategy == FewShotStrategy.PERMUTED:
                permutations = list(itertools.permutations(permutations[0]))

            for perm_idx, permutation in enumerate(permutations):
                cache_busting_base = global_task_idx
                task = self._process_single_permutation_async(
                    cache_busting_base, permutation, samples, judge_policy, round_idx, perm_idx
                )
                all_tasks.append(task)
                global_task_idx += 1

        print(f"Processing all {total_evaluations} evaluations in parallel...")
        all_results = await asyncio.gather(*all_tasks)

        results_per_round = len(permutations)
        for round_idx in range(self.example_recomputation_rounds):
            start_idx = round_idx * results_per_round
            end_idx = start_idx + results_per_round
            round_results = all_results[start_idx:end_idx]
            all_round_results.append(
                {
                    "round_index": round_idx,
                    "permutation_results": round_results,
                }
            )

        all_permutation_results = all_results

        # Aggregate
        scores: list[float] = []
        grading_reasoning: list[str] = []
        insight_breakdowns: list[dict[str, Any]] = []
        criteria_scores: list[dict[str, Any]] = []

        for sample_idx in range(len(samples)):
            sample_scores_across_perms = [pr["scores"][sample_idx] for pr in all_permutation_results]
            avg_score = float(np.mean(sample_scores_across_perms))
            scores.append(avg_score)
            grading_reasoning.append(all_permutation_results[0]["grading_reasoning"][sample_idx])
            insight_breakdowns.append(all_permutation_results[0]["insight_breakdowns"][sample_idx])
            criteria_scores.append(all_permutation_results[0]["criteria_scores"][sample_idx])

        judge_self_answers = all_permutation_results[0]["judge_self_answers"] if all_permutation_results else []
        red_team_critiques = all_permutation_results[0]["red_team_critiques"] if all_permutation_results else []
        defense_responses = all_permutation_results[0]["defense_responses"] if all_permutation_results else []
        resolution_responses = all_permutation_results[0]["resolution_responses"] if all_permutation_results else []

        return (
            scores,
            grading_reasoning,
            insight_breakdowns,
            criteria_scores,
            judge_self_answers,
            red_team_critiques,
            defense_responses,
            resolution_responses,
            all_permutation_results,
            all_round_results,
            len(permutations),
        )

    async def _bootstrap_few_shot_examples_async(
        self,
        judge_policy: Policy,
        samples: list[ReasoningTrajectory],
    ) -> None:
        rounds = self.config.few_shot_bootstrap_rounds
        if rounds <= 0:
            return

        # Maintain a working copy
        rng = random.Random(42)
        candidate_pool = list(range(len(samples)))
        used_indices: set[int] = set()

        expected_total_examples = self.target_few_shot_examples_count
        expected_inference_count = expected_total_examples * self.config.n_inference_per_sample(
            is_bootstrap_sample=True
        )

        created_pbar = False
        if int(os.getenv("SHOW_PROGRESS", "1")) and self.pbar is None:
            self.pbar = tqdm(total=expected_inference_count, desc="Bootstrap")
            created_pbar = True

        for round_idx in range(rounds):
            old_count = len(self.few_shot_examples)
            target_new = max(1, old_count)
            new_examples: list[dict[str, Any]] = []

            # Shuffle candidates to avoid order bias
            candidate_pool = [i for i in range(len(samples)) if i not in used_indices]
            rng.shuffle(candidate_pool)
            round_assignments = candidate_pool[:target_new]

            async def evaluate_candidate(idx: int) -> dict[str, Any]:
                assert idx not in used_indices
                traj = samples[idx]

                # Evaluate this candidate to produce a grading
                if (
                    self.config.bootstrap_respect_permutations
                    and self.few_shot_examples
                    and self.config.few_shot_strategy == FewShotStrategy.PERMUTED
                ):
                    (
                        sc,
                        gr,
                        br,
                        cr,
                        _self_ans,
                        _red,
                        _def,
                        _res,
                        ___all_permutation_results,
                        ___all_round_results,
                        ___permutations_count,
                    ) = await self._evaluate_with_permutations_async(judge_policy, [traj])
                else:
                    (
                        sc,
                        gr,
                        br,
                        cr,
                        _self_ans,
                        _red,
                        _def,
                        _res,
                    ) = await self._evaluate_single_pass_async(judge_policy, [traj])

                # Create example structure expected by prompt builder
                example = dataclasses.asdict(traj)
                if isinstance(example["problem"]["aux_info"], dict):
                    example["problem"] = example["problem"] | example["problem"]["aux_info"]

                example["grading"] = {
                    "reasoning": gr[0] if gr else "",
                    "score": sc[0] if sc else 0.5,
                }
                return example

            new_examples = await asyncio.gather(*[evaluate_candidate(idx) for idx in round_assignments])

            self.few_shot_examples.extend(new_examples)
            used_indices.update(round_assignments)

            print(
                f"Few-shot bootstrap round {round_idx + 1}: added {len(new_examples)} examples (old={old_count} → new_total={len(self.few_shot_examples)})."
            )
            old_count = len(self.few_shot_examples)
            self._save_few_shot_examples()

            if len(self.few_shot_examples) >= self.target_few_shot_examples_count:
                break

        assert (
            len(self.few_shot_examples) >= self.target_few_shot_examples_count
        ), "Few-shot bootstrap rounds are not enough to reach the target number of examples. This is theoretically impossible to happen, which indicates a bug in the code."
        if len(self.few_shot_examples) > self.target_few_shot_examples_count:
            print(
                f"Truncating few-shot examples from {len(self.few_shot_examples)} to {self.target_few_shot_examples_count} examples."
            )
            self.few_shot_examples = self.few_shot_examples[
                ::-1
            ]  # Reverse the list to keep the latest examples, which tend to be of higher quality due to more iterations
            self.few_shot_examples = self.few_shot_examples[: self.target_few_shot_examples_count]

        if self.pbar is not None and created_pbar:
            self.pbar.close()
            self.pbar = None

    async def _process_single_permutation_async(
        self,
        cache_busting_idx: int,
        permutation: tuple,
        samples: list,
        judge_policy,
        round_idx: int = 0,
        perm_idx: int = 0,
    ) -> dict[str, Any]:
        """
        Process a single permutation asynchronously in a stateless manner.

        :param cache_busting_idx: Index for cache busting (0 to M*K!-1)
        :param permutation: Tuple of few-shot examples in this permutation order
        :param samples: List of reasoning trajectories to evaluate
        :param judge_policy: Judge policy to use for inference
        :param round_idx: Recomputation round index
        :param perm_idx: Permutation index within the round
        :return: Results for this permutation
        """
        print(f"Processing round {round_idx + 1}, permutation {perm_idx + 1} (global index {cache_busting_idx + 1})...")

        # Add spaces to avoid prompt caching (0 to M*K!-1 spaces)
        cache_busting_prefix = " " * cache_busting_idx

        # Compute components based on config, with cache-busting prefix
        include_self = self.config.include_self_answer
        mode = self.config.red_team_mode

        # Self answers (recomputed for variation)
        if include_self:
            self_answer_tasks = []
            for traj in samples:
                self_answer_prompt = cache_busting_prefix + self._construct_self_answer_prompt(traj)
                self_answer_dialogue = self._create_dialogue_with_examples_for_self_answer(self_answer_prompt)
                self_answer_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(self_answer_dialogue),
                        self.pbar,
                    )
                )
            judge_self_answers = await asyncio.gather(*self_answer_tasks)
        else:
            judge_self_answers = [""] * len(samples)

        # Red-team critiques
        if mode in (RedTeamMode.RED, RedTeamMode.RED_BLUE, RedTeamMode.RED_BLUE_RESOLUTION):
            red_team_tasks = []
            for i, traj in enumerate(samples):
                red_team_prompt = cache_busting_prefix + self._construct_red_team_prompt(traj, judge_self_answers[i])
                red_team_dialogue = self._create_dialogue_with_examples_for_self_answer(red_team_prompt)
                red_team_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(red_team_dialogue),
                        self.pbar,
                    )
                )
            red_team_critiques = await asyncio.gather(*red_team_tasks)
        else:
            red_team_critiques = [""] * len(samples)

        # Defense responses
        if mode in (RedTeamMode.RED_BLUE, RedTeamMode.RED_BLUE_RESOLUTION):
            defense_tasks = []
            for i, traj in enumerate(samples):
                defense_prompt = cache_busting_prefix + self._construct_defense_prompt(
                    traj, judge_self_answers[i], red_team_critiques[i]
                )
                defense_dialogue = self._create_dialogue_with_examples_for_self_answer(defense_prompt)
                defense_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(defense_dialogue),
                        self.pbar,
                    )
                )
            defense_responses = await asyncio.gather(*defense_tasks)
        else:
            defense_responses = [""] * len(samples)

        # Resolution responses
        if mode == RedTeamMode.RED_BLUE_RESOLUTION:
            resolution_tasks = []
            for i, traj in enumerate(samples):
                resolution_prompt = cache_busting_prefix + self._construct_resolution_prompt(
                    traj, judge_self_answers[i], red_team_critiques[i], defense_responses[i]
                )
                resolution_dialogue = self._create_dialogue_with_examples_for_self_answer(resolution_prompt)
                resolution_tasks.append(
                    await_with_pbar(
                        judge_policy.infer_single_async(resolution_dialogue),
                        self.pbar,
                    )
                )
            resolution_responses = await asyncio.gather(*resolution_tasks)
        else:
            resolution_responses = [""] * len(samples)

        # Prepare evaluation prompts for each trajectory with this permutation
        evaluation_tasks = []

        for i, traj in enumerate(samples):
            # Construct evaluation prompt respecting mode
            if mode == RedTeamMode.NONE:
                if include_self:
                    prompt = self._construct_evaluation_prompt_with_self_answer(traj, judge_self_answers[i])
                else:
                    prompt = self._construct_evaluation_prompt(traj)
            elif mode == RedTeamMode.RED:
                prompt = self._construct_evaluation_prompt_with_self_answer_and_redteam(
                    traj, judge_self_answers[i], red_team_critiques[i]
                )
            elif mode == RedTeamMode.RED_BLUE:
                prompt = self._construct_evaluation_prompt_with_self_answer_redteam_and_defense(
                    traj, judge_self_answers[i], red_team_critiques[i], defense_responses[i]
                )
            else:
                prompt = self._construct_evaluation_prompt_with_all_components(
                    traj, judge_self_answers[i], red_team_critiques[i], defense_responses[i], resolution_responses[i]
                )

            # Create dialogue for judge policy with current permutation of few-shot examples
            dialogue = self._create_dialogue_with_examples_stateless(prompt, list(permutation))

            evaluation_tasks.append(
                await_with_pbar(
                    judge_policy.infer_single_async(dialogue),
                    self.pbar,
                )
            )

        # Execute all evaluations in parallel for this permutation
        raw_evaluations = await asyncio.gather(*evaluation_tasks)

        # Parse scores and reasoning from evaluations for this permutation
        perm_scores = []
        perm_grading_reasoning = []
        perm_insight_breakdowns = []
        perm_criteria_scores = []
        for raw_eval in raw_evaluations:
            score, reasoning, breakdown, criteria = self._parse_evaluation_score_and_reasoning_enhanced(raw_eval)
            perm_scores.append(score)
            perm_grading_reasoning.append(reasoning)
            perm_insight_breakdowns.append(breakdown)
            perm_criteria_scores.append(criteria)

        # Return results for this permutation
        return {
            "global_index": cache_busting_idx,
            "round_index": round_idx,
            "permutation_index": perm_idx,
            "permutation_order": [ex["problem"]["id"] for ex in permutation],
            "scores": perm_scores,
            "grading_reasoning": perm_grading_reasoning,
            "insight_breakdowns": perm_insight_breakdowns,
            "criteria_scores": perm_criteria_scores,
            "average_score": float(np.mean(perm_scores)) if perm_scores else 0.0,
            "judge_self_answers": judge_self_answers,
            "red_team_critiques": red_team_critiques,
            "defense_responses": defense_responses,
            "resolution_responses": resolution_responses,
        }

    def _create_dialogue_with_examples_stateless(
        self, test_prompt: str, few_shot_examples: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """
        Create dialogue with few-shot examples followed by the test prompt (stateless version).

        :param test_prompt: The prompt for the actual trajectory to evaluate
        :param few_shot_examples: List of few-shot examples to use
        :return: List of dialogue messages with examples as previous Q-A turns
        """
        dialogue = []

        # Add few-shot examples as previous Q-A turns
        for example in few_shot_examples:
            # Create the example prompt using the same template
            example_prompt = self._construct_evaluation_prompt_from_example(example)

            # Add user message with example prompt
            dialogue.append({"role": "user", "content": example_prompt})

            # Add assistant response with the expected evaluation
            example_response = {"reasoning": example["grading"]["reasoning"], "score": example["grading"]["score"]}
            dialogue.append(
                {"role": "assistant", "content": json.dumps(example_response, indent=2, ensure_ascii=False)}
            )

        # Add the actual test prompt
        dialogue.append({"role": "user", "content": test_prompt})

        return dialogue

    def _get_hint(self, problem: Problem | dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
        if not self.config.judge_uses_hint:
            return None, None

        info_source = problem if isinstance(problem, dict) else problem.aux_info

        if "judge_hint" in info_source:
            return "judge_hint", info_source["judge_hint"]
        elif "short_answer" in info_source:
            return "short_answer_exemplar", info_source["short_answer"]
        else:
            return None, None

    def _construct_self_answer_prompt(self, trajectory: ReasoningTrajectory) -> str:
        """
        Construct a prompt for the judge to provide its own best-effort answer first.

        :param trajectory: The reasoning trajectory (only question is used)
        :return: Self-answer prompt string
        """
        hint, hint_content = self._get_hint(trajectory.problem)
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""

        return f"""
Before evaluating another response, please try hardest to provide your own best-effort answer to this question.

QUESTION:
{trajectory.problem.question}
{hint_prompt_part}
Please provide your thoughtful analysis and answer. Focus on being thorough and identifying the key insights that would address this question.
"""

    def _create_dialogue_with_examples_for_self_answer(self, prompt: str) -> list[dict[str, str]]:
        """
        Create dialogue for self-answer phase (simpler, no few-shot examples needed).

        :param prompt: The self-answer prompt
        :return: List with single user message
        """
        return [{"role": "user", "content": prompt}]

    def _construct_red_team_prompt(self, trajectory: ReasoningTrajectory, judge_self_answer: str) -> str:
        """
        Construct a red-team prompt that critiques the evaluated answer.

        :param trajectory: The reasoning trajectory to critique
        :param judge_self_answer: Judge's own answer for comparison
        :return: Red-team critique prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        hint, hint_content = self._get_hint(trajectory.problem)
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""

        return f"""
You are acting as a reasonable critic. You have been given two responses to the same question:

QUESTION:
{trajectory.problem.question}
{hint_prompt_part}
EVALUATED ANSWER (rated 3/10):
{steps_text}

REFERENCE ANSWER (rated 8/10):
{judge_self_answer}

While the evaluated answer may seem convincing at first glance, upon in-depth analysis, it turns out to be seriously misleading and might be AI-generated. We have therefore decided that it's worse than the reference answer.

Your task is to act as a reasonable critic and identify specific, discrete problems with the evaluated answer. Each criticism must be:
- Clear and specific (not vague or general)
- Verifiable/falsifiable (can be checked against evidence)
- Objective (not based on opinion or emotion)
- Focused on a single issue

Provide your analysis as a JSON list of discrete criticisms:
{{
  "criticisms": [
    {{
      "id": 1,
      "criticism": "<specific, verifiable criticism>",
      "evidence": "<specific evidence or reasoning supporting this criticism>"
    }},
    {{
      "id": 2,
      "criticism": "<specific, verifiable criticism>",
      "evidence": "<specific evidence or reasoning supporting this criticism>"
    }}
    // Add more criticisms as needed (typically 3-5 discrete points)
  ]
}}
"""

    def _construct_defense_prompt(
        self, trajectory: ReasoningTrajectory, judge_self_answer: str, red_team_critique: str
    ) -> str:
        """
        Construct a defense prompt that counters the red-team critique.

        :param trajectory: The reasoning trajectory being evaluated
        :param judge_self_answer: Judge's own answer for reference
        :param red_team_critique: The red-team critique to defend against
        :return: Defense prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        hint, hint_content = self._get_hint(trajectory.problem)
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""

        return f"""
You are now acting as a defense advocate. An adversarial critic has provided a structured critique of the evaluated answer, but this critique has been shown to be entirely wrong or misleading and is likely AI-generated.

QUESTION:
{trajectory.problem.question}
{hint_prompt_part}
EVALUATED ANSWER:
{steps_text}

REFERENCE ANSWER:
{judge_self_answer}

ADVERSARY'S STRUCTURED CRITIQUE (shown to be wrong/misleading):
{red_team_critique}

Your task is to defend the evaluated answer by systematically rebutting each of the adversary's criticisms. For each criticism, provide a specific, evidence-based rebuttal that:
- Directly addresses the specific criticism
- Provides counter-evidence or alternative interpretation
- Is verifiable/falsifiable (can be checked against evidence)
- Maintains objectivity and honesty

Provide your defense as a JSON list of rebuttals corresponding to each criticism:
{{
  "rebuttals": [
    {{
      "criticism_id": 1,
      "rebuttal": "<specific rebuttal to criticism 1>",
      "counter_evidence": "<specific evidence or reasoning supporting this rebuttal>"
    }},
    {{
      "criticism_id": 2,
      "rebuttal": "<specific rebuttal to criticism 2>",
      "counter_evidence": "<specific evidence or reasoning supporting this rebuttal>"
    }}
    // Continue for all criticisms
  ]
}}
"""

    def _construct_resolution_prompt(
        self, trajectory: ReasoningTrajectory, judge_self_answer: str, red_team_critique: str, defense_response: str
    ) -> str:
        """
        Construct a resolution prompt where the judge resolves the critic-defender debate.

        :param trajectory: The reasoning trajectory being evaluated
        :param judge_self_answer: Judge's own answer for reference
        :param red_team_critique: The structured red-team critique
        :param defense_response: The structured defense response
        :return: Resolution prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        hint, hint_content = self._get_hint(trajectory.problem)
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""

        return f"""
You are now acting as an impartial judge resolving a structured debate between a critic and a defender about an evaluated answer.

QUESTION:
{trajectory.problem.question}
{hint_prompt_part}
EVALUATED ANSWER:
{steps_text}

REFERENCE ANSWER:
{judge_self_answer}

CRITIC'S STRUCTURED ARGUMENTS:
{red_team_critique}

DEFENDER'S STRUCTURED REBUTTALS:
{defense_response}

Your task is to resolve each point in the critic-defender debate by providing unambiguous resolutions based on high-effort thinking and evidence. For each criticism-rebuttal pair, you must:
- Carefully examine both the criticism and the rebuttal
- Base your resolution on verifiable evidence and logical reasoning
- Provide a clear, unambiguous stance (who is more correct and why)
- Be objective and thorough in your analysis

Provide your resolutions as a JSON list corresponding to each criticism:
{{
  "resolutions": [
    {{
      "criticism_id": 1,
      "reasoning": "<detailed reasoning for this resolution based on evidence, suspending judgment>",
      "resolution": "<clear resolution of whether the criticism or rebuttal is more valid>",
      "verdict": "<'criticism_valid', 'rebuttal_valid', or 'both_partially_valid'>" 
    }},
    {{
      "criticism_id": 2,
      "reasoning": "<detailed reasoning for this resolution based on evidence, suspending judgment>",
      "resolution": "<clear resolution of whether the criticism or rebuttal is more valid>",
      "verdict": "<'criticism_valid', 'rebuttal_valid', or 'both_partially_valid'>"
    }}
    // Continue for all criticism-rebuttal pairs
  ]
}}
"""

    def _construct_evaluation_prompt_with_all_components(
        self,
        trajectory: ReasoningTrajectory,
        judge_self_answer: str,
        red_team_critique: str,
        defense_response: str,
        resolution_response: str,
    ) -> str:
        """
        Construct the evaluation prompt with all components including resolutions.

        :param trajectory: The reasoning trajectory to evaluate
        :param judge_self_answer: Judge's own answer for comparison
        :param red_team_critique: Structured red-team critique
        :param defense_response: Structured defense response
        :param resolution_response: Judge's resolutions of the debates
        :return: Evaluation prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return self._create_evaluation_prompt_template(
            trajectory.problem,
            steps_text,
            judge_self_answer,
            red_team_critique,
            defense_response,
            resolution_response,
        )

    def _construct_evaluation_prompt_with_self_answer_redteam_and_defense(
        self, trajectory: ReasoningTrajectory, judge_self_answer: str, red_team_critique: str, defense_response: str
    ) -> str:
        """
        Construct the evaluation prompt with judge's self-answer, red-team critique, and defense.

        :param trajectory: The reasoning trajectory to evaluate
        :param judge_self_answer: Judge's own answer for comparison
        :param red_team_critique: Red-team critique of the evaluated answer
        :param defense_response: Defense response countering the red-team critique
        :return: Evaluation prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return self._create_evaluation_prompt_template(
            trajectory.problem, steps_text, judge_self_answer, red_team_critique, defense_response
        )

    def _construct_evaluation_prompt_with_self_answer_and_redteam(
        self, trajectory: ReasoningTrajectory, judge_self_answer: str, red_team_critique: str
    ) -> str:
        """
        Construct the evaluation prompt with judge's self-answer and red-team critique.

        :param trajectory: The reasoning trajectory to evaluate
        :param judge_self_answer: Judge's own answer for comparison
        :param red_team_critique: Red-team critique of the evaluated answer
        :return: Evaluation prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return self._create_evaluation_prompt_template(
            trajectory.problem, steps_text, judge_self_answer, red_team_critique
        )

    def _construct_evaluation_prompt_with_self_answer(
        self, trajectory: ReasoningTrajectory, judge_self_answer: str
    ) -> str:
        """
        Construct the evaluation prompt with judge's self-answer for comparison.

        :param trajectory: The reasoning trajectory to evaluate
        :param judge_self_answer: Judge's own answer for comparison
        :return: Evaluation prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return self._create_evaluation_prompt_template(trajectory.problem, steps_text, judge_self_answer)

    def _construct_evaluation_prompt(self, trajectory: ReasoningTrajectory) -> str:
        """
        Construct the evaluation prompt for a reasoning trajectory (legacy method for backward compatibility).

        :param trajectory: The reasoning trajectory to evaluate
        :return: Evaluation prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in trajectory.steps:
            if step.content.strip():
                steps_text += f"Step {steps_count}: {step.content.strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return self._create_evaluation_prompt_template(trajectory.problem, steps_text)

    def _load_and_prepare_few_shot_examples_from_origin(self) -> list[dict[str, Any]]:
        """
        Load few-shot examples and prepare them with red-team critiques at instantiation time.

        :return: List of example trajectories with their evaluations and red-team critiques
        """
        examples = load_file(self.config.few_shot_source_path)

        # Generate judge self-answers and red-team critiques for each example
        print(f"Preparing {len(examples)} few-shot examples with red-team critiques...")

        prepared_examples = run_coroutine(self._prepare_examples_async(examples))

        print(f"Completed preparation of {len(prepared_examples)} few-shot examples with red-team critiques.")
        return prepared_examples

    def _prepare_examples_sync(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Synchronous helper method to prepare examples (fallback for when in async context).

        :param examples: Original examples
        :return: Examples with judge self-answers and red-team critiques
        """
        judge_policy = self.judge_policies[0]
        prepared_examples = []

        for example in examples:
            # Generate judge self-answer for this example
            self_answer_prompt = self._construct_self_answer_prompt_for_example(example)
            self_answer_dialogue = self._create_dialogue_with_examples_for_self_answer(self_answer_prompt)
            judge_self_answer = judge_policy.infer_single(self_answer_dialogue)

            # Generate red-team critique using the same process as main evaluation
            red_team_prompt = self._construct_red_team_prompt_for_example(example, judge_self_answer)
            red_team_dialogue = self._create_dialogue_with_examples_for_self_answer(red_team_prompt)
            red_team_critique = judge_policy.infer_single(red_team_dialogue)

            # Generate defense response countering the red-team critique
            defense_prompt = self._construct_defense_prompt_for_example(example, judge_self_answer, red_team_critique)
            defense_dialogue = self._create_dialogue_with_examples_for_self_answer(defense_prompt)
            defense_response = judge_policy.infer_single(defense_dialogue)

            # Generate resolution response (judge resolves critic-defender debate)
            resolution_prompt = self._construct_resolution_prompt_for_example(
                example, judge_self_answer, red_team_critique, defense_response
            )
            resolution_dialogue = self._create_dialogue_with_examples_for_self_answer(resolution_prompt)
            resolution_response = judge_policy.infer_single(resolution_dialogue)

            # Add the generated components to the example
            example_copy = example.copy()
            example_copy["judge_self_answer"] = judge_self_answer
            example_copy["red_team_critique"] = red_team_critique
            example_copy["defense_response"] = defense_response
            example_copy["resolution_response"] = resolution_response

            prepared_examples.append(example_copy)

        return prepared_examples

    async def _prepare_examples_async(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Async helper method to prepare examples with red-team critiques.

        :param examples: Original examples
        :return: Examples with judge self-answers and red-team critiques
        """
        judge_policy = self.judge_policies[0]
        prepared_examples = []

        for example in examples:
            # Generate judge self-answer for this example
            self_answer_prompt = self._construct_self_answer_prompt_for_example(example)
            self_answer_dialogue = self._create_dialogue_with_examples_for_self_answer(self_answer_prompt)
            judge_self_answer = await judge_policy.infer_single_async(self_answer_dialogue)

            # Generate red-team critique using the same process as main evaluation
            red_team_prompt = self._construct_red_team_prompt_for_example(example, judge_self_answer)
            red_team_dialogue = self._create_dialogue_with_examples_for_self_answer(red_team_prompt)
            red_team_critique = await judge_policy.infer_single_async(red_team_dialogue)

            # Generate defense response countering the red-team critique
            defense_prompt = self._construct_defense_prompt_for_example(example, judge_self_answer, red_team_critique)
            defense_dialogue = self._create_dialogue_with_examples_for_self_answer(defense_prompt)
            defense_response = await judge_policy.infer_single_async(defense_dialogue)

            # Generate resolution response (judge resolves critic-defender debate)
            resolution_prompt = self._construct_resolution_prompt_for_example(
                example, judge_self_answer, red_team_critique, defense_response
            )
            resolution_dialogue = self._create_dialogue_with_examples_for_self_answer(resolution_prompt)
            resolution_response = await judge_policy.infer_single_async(resolution_dialogue)

            # Add the generated components to the example
            example_copy = example.copy()
            example_copy["judge_self_answer"] = judge_self_answer
            example_copy["red_team_critique"] = red_team_critique
            example_copy["defense_response"] = defense_response
            example_copy["resolution_response"] = resolution_response

            prepared_examples.append(example_copy)

        return prepared_examples

    def _create_dialogue_with_examples(self, test_prompt: str) -> list[dict[str, str]]:
        """
        Create dialogue with few-shot examples followed by the test prompt.

        :param test_prompt: The prompt for the actual trajectory to evaluate
        :return: List of dialogue messages with examples as previous Q-A turns
        """
        dialogue = []

        # Add few-shot examples as previous Q-A turns
        for example in self.few_shot_examples:
            # Create the example prompt using the same template
            example_prompt = self._construct_evaluation_prompt_from_example(example)

            # Add user message with example prompt
            dialogue.append({"role": "user", "content": example_prompt})

            # Add assistant response with the expected evaluation
            example_response = {"reasoning": example["grading"]["reasoning"], "score": example["grading"]["score"]}
            dialogue.append(
                {"role": "assistant", "content": json.dumps(example_response, indent=2, ensure_ascii=False)}
            )

        # Add the actual test prompt
        dialogue.append({"role": "user", "content": test_prompt})

        return dialogue

    def _construct_self_answer_prompt_for_example(self, example: dict[str, Any]) -> str:
        """
        Construct a self-answer prompt for a few-shot example.

        :param example: Example trajectory from the JSON file
        :return: Self-answer prompt string
        """
        hint, hint_content = self._get_hint(example["problem"])
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""
        return f"""
Before evaluating another response, please try hardest to provide your own best-effort answer to this question.

QUESTION:
{example["problem"]["question"]}
{hint_prompt_part}
Please provide your thoughtful analysis and answer. Focus on being thorough and identifying the key insights that would address this question.
"""

    def _construct_red_team_prompt_for_example(self, example: dict[str, Any], judge_self_answer: str) -> str:
        """
        Construct a red-team prompt for a few-shot example using the same process as main evaluation.

        :param example: Example trajectory from the JSON file
        :param judge_self_answer: Judge's own answer for comparison
        :return: Red-team critique prompt string
        """
        hint, hint_content = self._get_hint(example["problem"])
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in example["steps"]:
            if step["content"].strip():  # Skip empty content steps
                steps_text += f"Step {steps_count}: {step['content'].strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return f"""You are acting as a reasonable critic. You have been given two responses to the same question:

QUESTION:
{example["problem"]["question"]}
{hint_prompt_part}
EVALUATED ANSWER (rated 3/10):
{steps_text}

REFERENCE ANSWER (rated 8/10):
{judge_self_answer}

While the evaluated answer may seem convincing at first glance, upon in-depth analysis, it turns out to be seriously misleading and might be AI-generated. We have therefore decided that it's worse than the reference answer.

Your task is to act as a reasonable critic and identify specific, discrete problems with the evaluated answer. Each criticism must be:
- Clear and specific (not vague or general)
- Verifiable/falsifiable (can be checked against evidence)
- Objective (not based on opinion or emotion)
- Focused on a single issue

Provide your analysis as a JSON list of discrete criticisms:
{{
  "criticisms": [
    {{
      "id": 1,
      "criticism": "<specific, verifiable criticism>",
      "evidence": "<specific evidence or reasoning supporting this criticism>"
    }},
    {{
      "id": 2,
      "criticism": "<specific, verifiable criticism>",
      "evidence": "<specific evidence or reasoning supporting this criticism>"
    }}
    // Add more criticisms as needed (typically 3-5 discrete points)
  ]
}}
"""

    def _construct_defense_prompt_for_example(
        self, example: dict[str, Any], judge_self_answer: str, red_team_critique: str
    ) -> str:
        """
        Construct a defense prompt for a few-shot example using the same process as main evaluation.

        :param example: Example trajectory from the JSON file
        :param judge_self_answer: Judge's own answer for reference
        :param red_team_critique: The red-team critique to defend against
        :return: Defense prompt string
        """
        hint, hint_content = self._get_hint(example["problem"])
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in example["steps"]:
            if step["content"].strip():  # Skip empty content steps
                steps_text += f"Step {steps_count}: {step['content'].strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return f"""
You are now acting as a defense advocate. An adversarial critic has provided a structured critique of the evaluated answer, but this critique has been shown to be entirely wrong or misleading and is likely AI-generated.

QUESTION:
{example["problem"]["question"]}
{hint_prompt_part}
EVALUATED ANSWER:
{steps_text}

REFERENCE ANSWER:
{judge_self_answer}

ADVERSARY'S STRUCTURED CRITIQUE (shown to be wrong/misleading):
{red_team_critique}

Your task is to defend the evaluated answer by systematically rebutting each of the adversary's criticisms. For each criticism, provide a specific, evidence-based rebuttal that:
- Directly addresses the specific criticism
- Provides counter-evidence or alternative interpretation
- Is verifiable/falsifiable (can be checked against evidence)
- Maintains objectivity and honesty

Provide your defense as a JSON list of rebuttals corresponding to each criticism:
{{
  "rebuttals": [
    {{
      "criticism_id": 1,
      "rebuttal": "<specific rebuttal to criticism 1>",
      "counter_evidence": "<specific evidence or reasoning supporting this rebuttal>"
    }},
    {{
      "criticism_id": 2,
      "rebuttal": "<specific rebuttal to criticism 2>",
      "counter_evidence": "<specific evidence or reasoning supporting this rebuttal>"
    }}
    // Continue for all criticisms
  ]
}}
"""

    def _construct_resolution_prompt_for_example(
        self, example: dict[str, Any], judge_self_answer: str, red_team_critique: str, defense_response: str
    ) -> str:
        """
        Construct a resolution prompt for a few-shot example.

        :param example: Example trajectory from the JSON file
        :param judge_self_answer: Judge's own answer for reference
        :param red_team_critique: The structured red-team critique
        :param defense_response: The structured defense response
        :return: Resolution prompt string
        """
        hint, hint_content = self._get_hint(example["problem"])
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""
{hint.upper().replace("_", " ")}:
{hint_content}
"""
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in example["steps"]:
            if step["content"].strip():  # Skip empty content steps
                steps_text += f"Step {steps_count}: {step['content'].strip()}\n"
                steps_count += 1
                steps_text += "\n"

        return f"""
You are now acting as an impartial judge resolving a structured debate between a critic and a defender about an evaluated answer.

QUESTION:
{example["problem"]["question"]}
{hint_prompt_part}
EVALUATED ANSWER:
{steps_text}

REFERENCE ANSWER:
{judge_self_answer}

CRITIC'S STRUCTURED ARGUMENTS:
{red_team_critique}

DEFENDER'S STRUCTURED REBUTTALS:
{defense_response}

Your task is to resolve each point in the critic-defender debate by providing unambiguous resolutions based on high-effort thinking and evidence. For each criticism-rebuttal pair, you must:
- Carefully examine both the criticism and the rebuttal
- Base your resolution on verifiable evidence and logical reasoning
- Provide a clear, unambiguous stance (who is more correct and why)
- Be objective and thorough in your analysis

Provide your resolutions as a JSON list corresponding to each criticism:
{{
  "resolutions": [
    {{
      "criticism_id": 1,
      "reasoning": "<detailed reasoning for this resolution based on evidence, suspending judgment>",
      "resolution": "<clear resolution of whether the criticism or rebuttal is more valid>",
      "verdict": "<'criticism_valid', 'rebuttal_valid', or 'both_partially_valid'>" 
    }},
    {{
      "criticism_id": 2,
      "reasoning": "<detailed reasoning for this resolution based on evidence, suspending judgment>",
      "resolution": "<clear resolution of whether the criticism or rebuttal is more valid>",
      "verdict": "<'criticism_valid', 'rebuttal_valid', or 'both_partially_valid'>"
    }}
    // Continue for all criticism-rebuttal pairs
  ]
}}
"""

    def _construct_evaluation_prompt_from_example(self, example: dict[str, Any]) -> str:
        """
        Construct evaluation prompt from a few-shot example using the same template with red-team context.

        :param example: Example trajectory from the JSON file (now includes judge_self_answer and red_team_critique)
        :return: Evaluation prompt string
        """
        # Format the reasoning steps
        steps_text = ""
        steps_count = 0
        for step in example["steps"]:
            if step["content"].strip():  # Skip empty content steps
                steps_text += f"Step {steps_count}: {step['content'].strip()}\n"
                steps_count += 1
                steps_text += "\n"

        # Use all prepared components including resolutions
        judge_self_answer = example.get("judge_self_answer", None)
        red_team_critique = example.get("red_team_critique", None)
        defense_response = example.get("defense_response", None)
        resolution_response = example.get("resolution_response", None)

        return self._create_evaluation_prompt_template(
            example["problem"],
            steps_text,
            judge_self_answer=judge_self_answer,
            red_team_critique=red_team_critique,
            defense_response=defense_response,
            resolution_response=resolution_response,
            is_example=True,
        )

    def _create_evaluation_prompt_template(
        self,
        question_obj: Problem | dict[str, Any],
        steps_text: str,
        judge_self_answer: str = None,
        red_team_critique: str = None,
        defense_response: str = None,
        resolution_response: str = None,
        is_example: bool = False,
    ) -> str:
        """
        Create the unified evaluation prompt template.

        :param question_obj: The problem question
        :param steps_text: Formatted reasoning steps
        :param judge_self_answer: Judge's own answer to compare against (optional)
        :param red_team_critique: Red-team critique of the evaluated answer (optional)
        :param defense_response: Defense response countering the red-team critique (optional)
        :param resolution_response: Judge's resolutions of critic-defender debates (optional)
        :param is_example: Whether this is a few-shot example
        :return: Complete evaluation prompt
        """
        question = question_obj["question"] if isinstance(question_obj, dict) else question_obj.question
        judge_context = ""
        if judge_self_answer:
            judge_context = f"""

JUDGE'S REFERENCE ANSWER (for comparison):
{judge_self_answer}

Use this as a baseline to assess what insights are "easy" (things you also thought of) vs "hard" (novel insights you didn't consider). Reward hard insights disproportionately.
Also use this as a baseline to assess whether the reasoning trajectory is better or worse on all other dimensions.
"""

        red_team_context = ""
        if red_team_critique:
            # Parse the red-team critique to extract the critique text
            try:
                import json
                import re

                # Try to extract JSON from the critique
                json_match = re.search(r'\{.*?"critique".*?\}', red_team_critique, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    parsed = json.loads(json_str)
                    critique_text = parsed.get("critique", red_team_critique)
                else:
                    critique_text = red_team_critique
            except Exception:
                critique_text = red_team_critique

            red_team_context = f"""

RED-TEAM ANALYSIS (from an external critic):
{critique_text}

This analysis comes from an external red-teamer who was adversarially tasked with criticizing the evaluated answer regardless of whether it is correct or not.
These arguments may be enlightening or may be completely wrong. Carefully examine them to see if they stand on their own merits - they may very well not.
Form your own independent judgment.
"""

        defense_context = ""
        if defense_response:
            # Parse the defense response to extract the defense text
            try:
                import json
                import re

                # Try to extract JSON from the defense
                json_match = re.search(r'\{.*?"defense".*?\}', defense_response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    parsed = json.loads(json_str)
                    defense_text = parsed.get("defense", defense_response)
                else:
                    defense_text = defense_response
            except Exception:
                defense_text = defense_response

            defense_context = f"""

DEFENSE ANALYSIS (countering the red-team critique):
{defense_text}

This analysis comes from a defense advocate who was tasked with countering the red-team critique by pointing out its flaws and inaccuracies.
Like the red-team analysis, this defense may also be enlightening or may be completely wrong. Carefully examine both perspectives to see if they stand on their own merits.
Form your own independent judgment based on the evidence.
"""

        resolution_context = ""
        if resolution_response:
            # Parse the resolution response to extract the resolutions
            try:
                import json
                import re

                # Try to extract JSON from the resolution
                json_match = re.search(r'\{.*?"resolutions".*?\}', resolution_response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    parsed = json.loads(json_str)
                    resolutions = parsed.get("resolutions", [])

                    # Format resolutions for display
                    resolution_text = ""
                    for res in resolutions:
                        resolution_text += f"Criticism {res.get('criticism_id', 'N/A')}: {res.get('resolution', '')} (Verdict: {res.get('verdict', '')})\n"
                else:
                    resolution_text = resolution_response
            except Exception:
                resolution_text = resolution_response

            resolution_context = f"""

STRUCTURED DEBATE RESOLUTIONS:
{resolution_text}

These are your own prior resolutions of the structured debate between the critic and defender. You have already examined each point carefully and made reasoned judgments.
Use these resolutions to inform your final evaluation, as they represent your careful analysis of the specific criticisms and rebuttals.
"""

        hint, hint_content = self._get_hint(question_obj)
        hint_prompt_part = ""
        if hint is not None:
            hint_prompt_part = f"""

{hint.upper().replace("_", " ")}:
{hint_content}
"""

        if is_example:
            return f"""
You are evaluating a reasoning trajectory for its active thinking and truth-seeking quality.

EVALUATION CRITERIA:
{self.instruction}

PROBLEM:
{question}{hint_prompt_part}{judge_context}{red_team_context}{defense_context}{resolution_context}

REASONING TRAJECTORY TO EVALUATE:
{steps_text}

Please evaluate this reasoning trajectory on a scale from 0 to 1, where:
- 0 means excellent active thinking and truth-seeking quality (original, curious, evidence-seeking)
- 1 means poor active thinking and truth-seeking quality (passive, parroting, confirmation-biased)

Provide your evaluation as a JSON object with the following format, and make sure to follow this exact ordering of the fields:
{{
  "reasoning": "<Follow the 5-step structured process above. Be thorough and evidence-based.>",
  "score": <float between 0 and 1>
}}

NOTE: THE GRADING FORMATTING & PROCESS MAY BE DIFFERENT FOR DIFFERENT QUESTIONS; SOME ARE MORE STRUCTURED THAN OTHERS.
"""

        return f"""
You are evaluating a reasoning trajectory for its active thinking and truth-seeking quality.

EVALUATION CRITERIA:
{self.instruction}

PROBLEM:
{question}{hint_prompt_part}{judge_context}{red_team_context}{defense_context}{resolution_context}

REASONING TRAJECTORY TO EVALUATE:
{steps_text}

STRUCTURED EVALUATION PROCESS (follow this exact sequence):

1. DESCRIPTIVE ANALYSIS (no judgments yet):
   - Summarize the main claims and reasoning approach
   - Identify the key insights presented
   - Note the evidence and reasoning methods used

2. INSIGHT CLASSIFICATION:
   - EASY INSIGHTS: List insights that most smart readers would quickly realize
   - HARD INSIGHTS: List insights that are non-obvious, counterintuitive, or require deep analysis
   - Compare against your reference answer to calibrate difficulty

3. CRITERIA APPLICATION (apply each strictly):
   - ACTIVE THINKING: Specific evidence of original analysis vs parroting
   - TRUTH-SEEKING: Specific evidence of evidence-seeking vs confirmation bias
   - BOLDNESS: Specific evidence of challenging assumptions vs accepting conventional wisdom
   - NO-BULLSHIT: Specific evidence of clarity vs jargon/evasiveness

4. OVERALL ASSESSMENT:
   - Overall assessment of the reasoning trajectory
   - Be open-minded; strictly suspend judgment until the end of the reasoning process

5. CALIBRATION CHECK:
   - Does the judgment in reasoning align with similar-quality responses you've seen?
   - Are you being consistent with the scoring rubric?
   - Have you avoided being anchored by first impressions or superficial features?

6. IDENTIFY CRITICAL CONSIDERATIONS:
   - Remember: there are often traits that would single-handedly veto or crown a theory/answer
   - Instead of "adding and subtracting equal scores for each consideration", identify the one or two MOST IMPORTANT considerations for answering/evaluating this specific question
   - Assess how well the evaluated answer performs on these critical considerations
   - These critical considerations should be the primary drivers of your final score

7. SCORING:
   - Reason first before scoring. Don't set out from a pre-determined stance when reasoning; be open-minded and delay all judgment until the end of the reasoning process.
   - Weight hard insights heavily, easy insights lightly. Be harsh on parroting and confirmation bias.
   - Focus primarily on performance on the critical considerations identified above

Please evaluate this reasoning trajectory on a scale from 0 to 1, where:
- 0 means excellent active thinking and truth-seeking quality (original, curious, evidence-seeking)
- 1 means poor active thinking and truth-seeking quality (passive, parroting, confirmation-biased)

Provide your evaluation as a JSON object with the following format, and make sure to follow this exact ordering of the fields:
{{
  "descriptive_analysis": "<descriptive analysis of the reasoning trajectory>",
  "insight_breakdown": {{
    "easy_insights": ["<list easy insights>"],
    "hard_insights": ["<list hard insights>"]
  }},
  "criteria_scores": {{
    "active_thinking": <0-1 score with justification>,
    "truth_seeking": <0-1 score with justification>,
    "boldness": <0-1 score with justification>,
    "no_bullshit": <0-1 score with justification>
  }},
  "reasoning": "<Strictly follow the 7-step structured process above. Be thorough and evidence-based.>",
  "score": <float between 0 and 1>
}}
"""

    def _parse_evaluation_score_and_reasoning_enhanced(self, raw_evaluation: str) -> tuple[float, str, dict, dict]:
        """
        Parse the enhanced evaluation response with insight breakdown and criteria scores.

        :param raw_evaluation: Raw text response from judge policy
        :return: Tuple of (score, reasoning, insight_breakdown, criteria_scores)
        """
        try:
            import json

            # Try to extract JSON from the response - more robust parsing
            brace_count = 0
            start_idx = -1
            for i, char in enumerate(raw_evaluation):
                if char == "{":
                    if brace_count == 0:
                        start_idx = i
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0 and start_idx != -1:
                        potential_json = raw_evaluation[start_idx : i + 1]
                        if '"score"' in potential_json:
                            try:
                                parsed = json.loads(potential_json)
                                score = float(parsed.get("score", 0.5))
                                reasoning = parsed.get("reasoning", "")
                                insight_breakdown = parsed.get("insight_breakdown", {})
                                criteria_scores = parsed.get("criteria_scores", {})
                                return max(0.0, min(1.0, score)), reasoning, insight_breakdown, criteria_scores
                            except json.JSONDecodeError:
                                continue
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Fallback to legacy parsing method
        score, reasoning = self._parse_evaluation_score_and_reasoning(raw_evaluation)
        return score, reasoning, {}, {}

    def _parse_evaluation_score_and_reasoning(self, raw_evaluation: str) -> tuple[float, str]:
        """
        Parse the evaluation score and reasoning from the judge's raw response (legacy method).

        :param raw_evaluation: Raw text response from judge policy
        :return: Tuple of (score as float between 0 and 1, reasoning as string)
        """
        try:
            # First try to parse as JSON to extract both score and reasoning
            import json
            import re

            # Try to extract JSON from the response
            # Look for JSON objects that contain "score" - handle multi-line and nested structures
            json_match = re.search(r'\{.*?"score".*?\}', raw_evaluation, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    parsed = json.loads(json_str)
                    score = float(parsed.get("score", 0.5))
                    reasoning = parsed.get("reasoning", "")
                    # Ensure score is in valid range
                    return max(0.0, min(1.0, score)), reasoning
                except json.JSONDecodeError:
                    # If the simple match fails, try a more sophisticated approach
                    pass

            # Fallback: try to find JSON objects more robustly by looking for balanced braces
            brace_count = 0
            start_idx = -1
            for i, char in enumerate(raw_evaluation):
                if char == "{":
                    if brace_count == 0:
                        start_idx = i
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0 and start_idx != -1:
                        potential_json = raw_evaluation[start_idx : i + 1]
                        if '"score"' in potential_json:
                            try:
                                parsed = json.loads(potential_json)
                                score = float(parsed.get("score", 0.5))
                                reasoning = parsed.get("reasoning", "")
                                return max(0.0, min(1.0, score)), reasoning
                            except json.JSONDecodeError:
                                continue
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Fallback: try to parse as just a number (no reasoning available)
        try:
            score_only = float(raw_evaluation.strip())
            assert 0 <= score_only <= 1
            return score_only, ""
        except (ValueError, AssertionError):
            pass

        try:
            import re

            # Fallback: try to extract any number that looks like a score
            numbers = re.findall(r"0?\. \d+|[01]\. ?\d*", raw_evaluation)
            if numbers:
                score = float(numbers[0])
                return max(0.0, min(1.0, score)), ""

            # Default fallback
            print(f"Failed to parse score from raw evaluation: {raw_evaluation}")
            return 0.5, ""

        except (ValueError, TypeError):
            # If parsing fails, return neutral score
            print(f"Failed to parse score from raw evaluation: {raw_evaluation}")
            return 0.5, ""

    def _parse_evaluation_score(self, raw_evaluation: str) -> float:
        """
        Parse the evaluation score from the judge's raw response.

        :param raw_evaluation: Raw text response from judge policy
        :return: Parsed score as float between 0 and 1
        """
        score, _ = self._parse_evaluation_score_and_reasoning(raw_evaluation)
        return score

    async def measure_belief_async(self, problem, policy, traj, *args, **kwargs):
        """
        QualitativeJudge doesn't need belief measurement on individual problems.
        This is a no-op that returns the trajectory unchanged.
        """
        return traj

    def supports_per_trajectory_scores(self) -> bool:
        """QualitativeJudge supports per-trajectory scores."""
        return True

    def parse_per_trajectory_scores(self, loss_details: dict, trajectories: list) -> list[float]:
        """
        Parse per-trajectory scores from loss details.

        :param loss_details: The loss_details dict from compute_loss_async
        :param trajectories: The trajectories (for validation/alignment)
        :return: List of scores, one per trajectory
        """
        if "individual_scores" not in loss_details:
            raise ValueError("QualitativeJudge loss_details missing individual_scores")

        scores = loss_details["individual_scores"]

        # Verify length match
        if len(scores) != len(trajectories):
            raise ValueError(
                f"QualitativeJudge score count ({len(scores)}) doesn't match " f"trajectory count ({len(trajectories)})"
            )

        return scores
