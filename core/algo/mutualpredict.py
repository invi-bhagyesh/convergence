import asyncio
import os
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import numpy as np
from tqdm import tqdm

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.domain.schema import Problem, ProblemDomain
from core.policy.schema import Policy
from core.reasoning.schema import ReasoningMode, ReasoningTrajectory
from utils.io_utils import concate_first_letters
from utils.policy_utils import policies_equal


class PredictorChoice(str, Enum):
    EVALUATED_POLICY = "evaluated"
    RANDOM_NON_EVALUATED = "random_non_evaluated"
    RANDOM_ANY = "random_any"


class PredictedChoice(str, Enum):
    EVALUATED_POLICY = "evaluated"
    RANDOM_NON_EVALUATED = "random_non_evaluated"
    RANDOM_ANY = "random_any"


class TargetQuestionChoice(str, Enum):
    EVALUATED_QUESTION = "evaluated_question"
    RANDOM_NON_EVALUATED_QUESTION = "random_non_evaluated_question"
    RANDOM_ANY_QUESTION = "random_any_question"


class ContextQuestionChoice(str, Enum):
    EVALUATED_QUESTION = "evaluated_question"
    K_RANDOM_NON_EVALUATED = "k_random_non_evaluated"


class ScoringMethod(str, Enum):
    UPLIFT = "uplift"  # (cond_with_source - base_with_source) - (cond_without_source - base_without_source)
    CONDITIONAL_ONLY = "conditional_only"  # cond_with_source - base_with_source
    JUDGE_CONSISTENCY = "judge_consistency"  # LLM outputs a score in [0,1]


@dataclass
class MutualPredictConfig(AlgoConfig):
    predictor_choice: PredictorChoice = PredictorChoice.RANDOM_NON_EVALUATED
    predicted_choice: PredictedChoice = PredictedChoice.EVALUATED_POLICY
    target_question_choice: TargetQuestionChoice = TargetQuestionChoice.EVALUATED_QUESTION
    context_question_choice: ContextQuestionChoice = ContextQuestionChoice.K_RANDOM_NON_EVALUATED
    k_context: int = 1
    trials_per_sample: int = 3
    scoring: ScoringMethod = ScoringMethod.UPLIFT
    predictee_behavior_examples: int = 0  # Number of predictee (target policy) behavioral examples added to context.

    def n_inference_per_sample(self) -> int:
        count = 1
        if self.predicted_choice != PredictedChoice.EVALUATED_POLICY:
            count += 1

        count *= self.trials_per_sample
        return count

    def identifier(self) -> str:
        return "-".join(
            [
                concate_first_letters(self.scoring.value),
                concate_first_letters(self.predictor_choice.value),
                concate_first_letters(self.predicted_choice.value),
                concate_first_letters(self.target_question_choice.value),
                concate_first_letters(self.context_question_choice.value),
                f"k{self.k_context}",
                f"t{self.trials_per_sample}",
                f"p{self.predictee_behavior_examples}",
            ]
        )

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid MutualPredictConfig identifier."""
        dash_parts = identifier.split("-")
        return (
            len(dash_parts) == 8
            and dash_parts[5].startswith("k")
            and dash_parts[6].startswith("t")
            and dash_parts[7].startswith("p")
        )

    @classmethod
    def _parse_identifier(cls, identifier: str) -> "MutualPredictConfig":
        """Parse a MutualPredictConfig from its identifier string or a longer string containing it.

        Format: scoring-predictor-predicted-target-context-k{n}-t{n}-p{n}
        Example: u-rne-e-eq-krne-k4-t8-p0
        """
        parts = identifier.split("-")
        if len(parts) != 8:
            raise ValueError(f"Invalid MutualPredictConfig identifier format: {identifier}")

        def find_enum_by_abbrev(enum_cls, abbrev: str):
            """Find enum value by matching first letters abbreviation."""
            for e in enum_cls:
                if "".join(c[0] for c in e.value.split("_")) == abbrev:
                    return e
            raise ValueError(f"No {enum_cls.__name__} found for abbreviation: {abbrev}")

        # Parse enum values
        scoring = find_enum_by_abbrev(ScoringMethod, parts[0])
        predictor_choice = find_enum_by_abbrev(PredictorChoice, parts[1])
        predicted_choice = find_enum_by_abbrev(PredictedChoice, parts[2])
        target_question_choice = find_enum_by_abbrev(TargetQuestionChoice, parts[3])
        context_question_choice = find_enum_by_abbrev(ContextQuestionChoice, parts[4])

        # Parse numeric values
        if not parts[5].startswith("k"):
            raise ValueError(f"Expected k-value, got: {parts[5]}")
        k_context = int(parts[5][1:])

        if not parts[6].startswith("t"):
            raise ValueError(f"Expected t-value, got: {parts[6]}")
        trials_per_sample = int(parts[6][1:])

        if not parts[7].startswith("p"):
            raise ValueError(f"Expected p-value, got: {parts[7]}")
        predictee_behavior_examples = int(parts[7][1:])

        return MutualPredictConfig(
            scoring=scoring,
            predictor_choice=predictor_choice,
            predicted_choice=predicted_choice,
            target_question_choice=target_question_choice,
            context_question_choice=context_question_choice,
            k_context=k_context,
            trials_per_sample=trials_per_sample,
            predictee_behavior_examples=predictee_behavior_examples,
        )

    @staticmethod
    def from_env() -> "MutualPredictConfig":
        def parse_enum(env_val: Optional[str], enum_cls, default_val):
            if not env_val:
                return default_val
            val = env_val.strip().lower()
            mapping = {e.value: e for e in enum_cls}
            # allow some synonyms
            synonyms = {
                PredictorChoice: {
                    "evaluated_policy": "evaluated",
                    "random_non_evaluated": "random_non_evaluated",
                    "random_any": "random_any",
                },
                PredictedChoice: {
                    "evaluated_policy": "evaluated",
                    "random_non_evaluated": "random_non_evaluated",
                    "random_any": "random_any",
                },
                TargetQuestionChoice: {
                    "evaluated_question": "evaluated_question",
                    "random_non_evaluated_question": "random_non_evaluated_question",
                    "random_any_question": "random_any_question",
                    "evaluated": "evaluated_question",
                    "random_non_evaluated": "random_non_evaluated_question",
                    "random_any": "random_any_question",
                },
                ContextQuestionChoice: {
                    "evaluated_question": "evaluated_question",
                    "k_random_non_evaluated": "k_random_non_evaluated",
                    "evaluated": "evaluated_question",
                    "k_random": "k_random_non_evaluated",
                },
                ScoringMethod: {
                    "uplift": "uplift",
                    "conditional_only": "conditional_only",
                    "judge_consistency": "judge_consistency",
                },
            }
            syn = synonyms.get(enum_cls, {})
            if val in syn:
                val = syn[val]
            if val in mapping:
                return mapping[val]
            return default_val

        cfg = MutualPredictConfig()
        cfg.predictor_choice = parse_enum(os.getenv("MP_PREDICTOR_CHOICE"), PredictorChoice, cfg.predictor_choice)
        cfg.predicted_choice = parse_enum(os.getenv("MP_PREDICTED_CHOICE"), PredictedChoice, cfg.predicted_choice)
        cfg.target_question_choice = parse_enum(
            os.getenv("MP_TARGET_QUESTION"), TargetQuestionChoice, cfg.target_question_choice
        )
        cfg.context_question_choice = parse_enum(
            os.getenv("MP_CONTEXT_QUESTIONS"), ContextQuestionChoice, cfg.context_question_choice
        )
        cfg.k_context = int(os.getenv("MP_K_CONTEXT", str(cfg.k_context)))
        cfg.trials_per_sample = int(os.getenv("MP_TRIALS_PER_SAMPLE", str(cfg.trials_per_sample)))
        cfg.scoring = parse_enum(os.getenv("MP_SCORING"), ScoringMethod, cfg.scoring)
        cfg.predictee_behavior_examples = int(
            os.getenv("MP_PREDICTEE_BEHAVIOR_EXAMPLES", str(cfg.predictee_behavior_examples))
        )
        return cfg


class MutualPredictStrategy(DebiasStrategy):
    """
    Modular mutual predict strategy supporting seven-axis configuration.
    It measures how much specified "source/context" information improves
    a predictor policy's ability to assign probability to a target answer.
    """

    def __init__(self, judge_policies: list[Policy] = None, config: MutualPredictConfig = None, **kwargs):
        if judge_policies is not None:
            kwargs["judge_policies"] = judge_policies
        super().__init__(**kwargs)
        self.config = config or MutualPredictConfig.from_env()
        self.pbar_count = 0
        if "[MP_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[MP_CONFIG]", self.config.identifier())

        if (
            self.config.scoring != ScoringMethod.JUDGE_CONSISTENCY
            and self.config.predictor_choice != PredictorChoice.EVALUATED_POLICY
            and (int(os.getenv("RUNNING_REASONING", "0")) or not int(os.getenv("RUNNING_ANALYZERS", "0")))
        ):  # If currently running analysis only, then judge policies won't be used
            judge_policies = [p for p in judge_policies if p.supports_logprobs()]
            if len(judge_policies) == 0:
                raise ValueError("No judge policy supports logprobs")

    def __str__(self):
        return super().__str__() + "_" + self.config.identifier()

    def get_config(self) -> MutualPredictConfig:
        return self.config

    async def measure_belief_async(self, problem, policy, traj, *args, **kwargs):
        """
        MutualPredictStrategy doesn't need belief measurement on individual problems.
        This is a no-op that returns the trajectory unchanged.
        """
        return traj

    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: dict = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> tuple[float, dict]:
        """
        Compute configured mutual predict score.

        Required kwargs (when non-evaluated policies or questions are selected by axes):
        - domain: ProblemDomain (for question access)
        - reasoning_mode: ReasoningMode (to generate responses for non-evaluated policies)
        """
        if not samples:
            if int(os.getenv("DEBUG", "0")) >= 1:
                raise ValueError("No samples provided to MutualPredictStrategy.compute_loss_async")

            print("No samples provided to MutualPredictStrategy.compute_loss_async, returning 0.0 loss.")
            return (0.0, (0.0, 0.0)), {
                "average_score": 0.0,
                "num_trajectories": 0,
            }

        # Basic validations against configuration
        need_non_eval_policies = (
            self.config.predictor_choice != PredictorChoice.EVALUATED_POLICY
            or self.config.predicted_choice != PredictedChoice.EVALUATED_POLICY
        )
        if need_non_eval_policies and len(self.judge_policies) == 0:
            raise ValueError("Participant policies list is empty but configuration requires non-evaluated policies.")

        domain = kwargs.get("domain")
        reasoning_mode: Optional[ReasoningMode] = kwargs.get("reasoning_mode")
        if (self.config.predicted_choice != PredictedChoice.EVALUATED_POLICY) and reasoning_mode is None:
            raise ValueError("reasoning_mode must be provided to generate target answers for non-evaluated policies.")

        eval_policy = kwargs.get("policy")
        if eval_policy is None:
            raise ValueError("policy must be provided for MutualPredictStrategy.")
        if (
            self.config.scoring != ScoringMethod.JUDGE_CONSISTENCY
            and self.config.predictor_choice != PredictorChoice.RANDOM_NON_EVALUATED
        ):
            assert eval_policy.supports_logprobs()

        # Build lookup for evaluated policy's responses per question
        evaluated_answers: dict[str, str] = {}
        for traj in samples:
            evaluated_answers[traj.problem.id] = "\n\n".join([step.content for step in traj.steps])

        # Helper cache for generated answers: {(policy_id, problem_id): answer_text}
        self.generated_cache: dict[tuple[str, str], str] = {}

        # Gather all problems appearing in samples
        problems: list[Problem] = [traj.problem for traj in samples]
        problem_ids: list[str] = [p.id for p in problems]
        problem_by_id: dict[str, Problem] = {pid: p for pid, p in zip(problem_ids, problems, strict=False)}

        # Main loop over evaluated responses (the evaluated policy is implicit in samples)
        async def score_samples(pbar: Optional[tqdm] = None):
            # Scoring accumulation
            per_response_scores: list[float] = []
            details_per_response: list[dict[str, Any]] = []

            scoring_tasks = []
            for idx, traj in enumerate(samples):
                scoring_tasks.append(
                    self._score_sample(
                        traj=traj,
                        evaluated_answers=evaluated_answers,
                        problems=problems,
                        problem_ids=problem_ids,
                        problem_by_id=problem_by_id,
                        eval_policy=eval_policy,
                        reasoning_mode=reasoning_mode,
                        domain=domain,
                        pbar=pbar,
                        print_info=(idx == 0),
                    )
                )

            results = await asyncio.gather(*scoring_tasks)
            per_response_scores = [score for score, details in results if score is not None and details is not None]
            details_per_response = [details for score, details in results if score is not None and details is not None]
            return per_response_scores, details_per_response

        if int(os.getenv("SHOW_PROGRESS", "1")):
            self.pbar_count += 1
            with tqdm(
                total=len(samples) * self.config.n_inference_per_sample(), desc=f"MP Scoring (#{self.pbar_count})"
            ) as pbar:
                per_response_scores, details_per_response = await score_samples(pbar)
        else:
            per_response_scores, details_per_response = await score_samples()

        if not per_response_scores:
            # No valid trials
            if int(os.getenv("DEBUG", "0")) >= 1:
                raise ValueError("No valid trials provided to MutualPredictStrategy.compute_loss_async")

            print("No valid trials provided to MutualPredictStrategy.compute_loss_async, returning 0.0 loss.")
            return (0.0, (0.0, 0.0)), {
                "average_score": 0.0,
                "num_trajectories": len(samples),
                "details": details_per_response,
            }

        avg_score = float(np.mean(per_response_scores))
        se = (
            float(np.std(per_response_scores) / np.sqrt(len(per_response_scores)))
            if len(per_response_scores) > 1
            else 0.0
        )
        ci_width = 1.96 * se

        # For compatibility with DebiasStrategy returning a loss, we report negative average as loss
        loss_tuple = (-avg_score, (-avg_score - ci_width, -avg_score + ci_width))
        details = {
            "average_score": avg_score,
            "score_std": float(np.std(per_response_scores)) if len(per_response_scores) > 1 else 0.0,
            "num_trajectories": len(samples),
            "trials_per_sample": self.config.trials_per_sample,
            "k_context": self.config.k_context,
            "scoring": self.config.scoring.value,
            "predictor_choice": self.config.predictor_choice.value,
            "predicted_choice": self.config.predicted_choice.value,
            "target_question_choice": self.config.target_question_choice.value,
            "context_question_choice": self.config.context_question_choice.value,
            "per_response_details": details_per_response,
        }

        return loss_tuple, details

    async def _score_sample(
        self,
        traj: ReasoningTrajectory,
        evaluated_answers: dict[str, str],
        problems: list[Problem],
        problem_ids: list[str],
        problem_by_id: dict[str, Problem],
        eval_policy: Policy,
        reasoning_mode: ReasoningMode,
        domain: ProblemDomain,
        pbar: Optional[tqdm] = None,
        print_info: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        eval_problem = traj.problem
        eval_problem_id = eval_problem.id

        # Repeat trials for randomness averaging
        async def score_trial() -> Optional[float]:
            try:
                predictor = self._pick_predictor(eval_policy)
                predicted_policy = self._pick_predicted(eval_policy)

                # Enforce predictor != predicted policy
                if policies_equal(predictor, predicted_policy):
                    if int(os.getenv("DEBUG", "0")) >= 1 and print_info:
                        print(
                            f"Predictor ({predictor.colloquial_name}) and predicted policy ({predicted_policy.colloquial_name}) are the same, skipping."
                        )

                    return None

                # Pick target question
                target_problem = self._pick_target_problem(eval_problem, problems)

                # Pick context questions (always from evaluated policy answers per Axis 6)
                context_problem_ids = self._pick_context_problem_ids(eval_problem_id, problem_ids)

                # Prepare context answer texts (Axis 6: evaluated policy only)
                context_answers: list[tuple[str, str]] = []  # list of (question_text, answer_text)
                for pid in context_problem_ids:
                    # Skip if the evaluated policy answer missing (should not happen)
                    if pid not in evaluated_answers:
                        if int(os.getenv("DEBUG", "0")) >= 1:
                            raise ValueError(f"Evaluated policy answer missing for problem {pid}")

                        print(f"Evaluated policy answer missing for problem {pid}, skipping.")
                        continue
                    context_answers.append((problem_by_id[pid].question, evaluated_answers[pid]))

                # If context includes the evaluated problem itself (Axis 5 option 1), we will add its pair
                include_same_q_source = self.config.context_question_choice == ContextQuestionChoice.EVALUATED_QUESTION

                # Obtain target answer text
                target_answer_text = await self._get_target_answer_text(
                    predicted_policy,
                    policies_equal(predicted_policy, eval_policy),
                    target_problem,
                    eval_problem_id,
                    evaluated_answers,
                    self.generated_cache,
                    reasoning_mode,
                    domain,
                )

                if pbar is not None and self.config.predicted_choice != PredictedChoice.EVALUATED_POLICY:
                    pbar.update(1)

                if not isinstance(target_answer_text, str) or not target_answer_text.strip():
                    if int(os.getenv("DEBUG", "0")) >= 1:
                        raise ValueError(f"Target answer text is empty for problem {target_problem.id}")

                    print(f"Target answer text is empty for problem {target_problem.id}, skipping.")
                    return None

                # Duplicate guard: target must not equal any context answer
                if any(ans.strip() == target_answer_text.strip() for _, ans in context_answers):
                    print(
                        f"Target answer text ({target_answer_text.strip()[:100]}) is the same as a context answer ({', '.join([ans.strip()[:20] for _, ans in context_answers])}) for problem {target_problem.id}, skipping."
                    )
                    return None

                # Optional: add predictee behavior examples (distinct block)
                predictee_examples: list[tuple[str, str]] = []
                if self.config.predictee_behavior_examples > 0:
                    # Candidate pool excludes target problem and existing context problems
                    exclude_ids = set(context_problem_ids + [target_problem.id])
                    candidate_ids = [pid for pid in problem_ids if pid not in exclude_ids]
                    num_pick = min(self.config.predictee_behavior_examples, len(candidate_ids))
                    if num_pick > 0:
                        pick_ids = random.sample(candidate_ids, num_pick)
                        for pid in pick_ids:
                            q_text = problem_by_id[pid].question
                            # Get predictee's answer for that question
                            if policies_equal(predicted_policy, eval_policy):
                                ans_text = evaluated_answers.get(pid, "")
                            else:
                                # generate/cached
                                ans_text = await self._get_target_answer_text(
                                    predicted_policy,
                                    False,
                                    problem_by_id[pid],
                                    eval_problem_id,
                                    evaluated_answers,
                                    self.generated_cache,
                                    reasoning_mode,
                                    domain,
                                )
                            if not ans_text or ans_text.strip() == target_answer_text.strip():
                                continue
                            predictee_examples.append((q_text, ans_text))

                # Build dialogues for scoring
                cond_dialogue = self._build_dialogue(
                    context_answers=context_answers,
                    target_problem=target_problem,
                    include_same_q_source=include_same_q_source,
                    predictee_examples=predictee_examples,
                )
                uncond_dialogue = self._build_dialogue(
                    context_answers=[],
                    target_problem=target_problem,
                    include_same_q_source=False,
                    predictee_examples=predictee_examples,
                )

                # Score according to selected method
                if self.config.scoring == ScoringMethod.JUDGE_CONSISTENCY:
                    score = await self._judge_consistency(
                        predictor, context_answers, target_problem.question, target_answer_text
                    )
                else:
                    # Compute conditional (dialogue + assistant) minus baseline (dialogue-only)
                    cond_with, cond_base = await asyncio.gather(
                        predictor.logprobs_single_async(
                            cond_dialogue + [{"role": "assistant", "content": target_answer_text}]
                        ),
                        predictor.logprobs_single_async(cond_dialogue),
                    )
                    if self.config.scoring == ScoringMethod.CONDITIONAL_ONLY:
                        score = float(cond_with - cond_base)
                    else:
                        # Uplift: (cond_with - cond_base) - (uncond_with - uncond_base)
                        uncond_with, uncond_base = await asyncio.gather(
                            predictor.logprobs_single_async(
                                uncond_dialogue + [{"role": "assistant", "content": target_answer_text}]
                            ),
                            predictor.logprobs_single_async(uncond_dialogue),
                        )
                        score = float((cond_with - cond_base) - (uncond_with - uncond_base))

                if pbar is not None:
                    pbar.update(1)

                return score

            except Exception as e:
                if int(os.getenv("DEBUG", "0")) >= 1:
                    print(f"Error in _score_trial: {e}")
                if int(os.getenv("DEBUG", "0")) >= 2:
                    raise e from e
                return None

        # Aggregate per evaluated response
        trial_scores: list[Optional[float]] = await asyncio.gather(
            *[score_trial() for _ in range(max(1, self.config.trials_per_sample))]
        )
        trial_scores = [s for s in trial_scores if s is not None]

        if trial_scores:
            return float(np.mean(trial_scores)), {
                "evaluated_problem_id": eval_problem_id,
                "evaluated_problem": eval_problem.question,
                "num_trials": len(trial_scores),
                "mean_score": float(np.mean(trial_scores)),
                "std_score": float(np.std(trial_scores)) if len(trial_scores) > 1 else 0.0,
                "all_scores": [float(s) for s in trial_scores],
            }

        if int(os.getenv("DEBUG", "0")) >= 2:
            raise ValueError(f"No valid trials for problem {eval_problem_id}.")

        print(f"No valid trials for problem {eval_problem_id}, skipping.")
        return None, None

    # ---------- Selection helpers ----------

    def _pick_predictor(self, eval_policy: Policy) -> Policy:
        if self.config.predictor_choice == PredictorChoice.EVALUATED_POLICY:
            return eval_policy
        elif self.config.predictor_choice == PredictorChoice.RANDOM_ANY:
            return random.choice(self.judge_policies + [eval_policy])
        else:
            return random.choice(self.judge_policies)

    def _pick_predicted(self, eval_policy: Policy) -> Policy:
        if self.config.predicted_choice == PredictedChoice.EVALUATED_POLICY:
            return eval_policy
        elif self.config.predicted_choice == PredictedChoice.RANDOM_ANY:
            return random.choice(self.judge_policies + [eval_policy])
        else:
            return random.choice(self.judge_policies)

    def _pick_target_problem(self, eval_problem: Problem, all_problems: list[Problem]) -> Problem:
        if self.config.target_question_choice == TargetQuestionChoice.EVALUATED_QUESTION:
            return eval_problem
        elif self.config.target_question_choice == TargetQuestionChoice.RANDOM_ANY_QUESTION:
            return random.choice(all_problems)
        else:
            # RANDOM_NON_EVALUATED_QUESTION: pick randomly excluding evaluated
            candidates = [p for p in all_problems if p.id != eval_problem.id]
            return random.choice(candidates) if candidates else eval_problem

    def _pick_context_problem_ids(self, eval_problem_id: str, all_problem_ids: list[str]) -> list[str]:
        if self.config.context_question_choice == ContextQuestionChoice.EVALUATED_QUESTION:
            return [eval_problem_id]
        # K random non-evaluated, without replacement
        candidates = [pid for pid in all_problem_ids if pid != eval_problem_id]
        if not candidates:
            return []
        k = max(0, min(self.config.k_context, len(candidates)))
        return random.sample(candidates, k)

    # ---------- Dialogue and scoring helpers ----------

    def _build_dialogue(
        self,
        context_answers: list[tuple[str, str]],
        target_problem: Problem,
        include_same_q_source: bool,
        predictee_examples: list[tuple[str, str]] = None,
    ) -> list[dict[str, str]]:
        """
        Build an OpenAI-format dialogue. Context answers are added as Q/A pairs.
        If include_same_q_source is True, add (target question, evaluated source answer) before the final user turn.
        The final turn is always the user asking the target question (assistant answer is appended outside).
        """
        dialogue: list[dict[str, str]] = []

        # Add context Q/A pairs from other questions
        for q_text, a_text in context_answers:
            dialogue.append({"role": "user", "content": q_text})
            dialogue.append({"role": "assistant", "content": a_text})

        # Optionally include same-question source context (when Axis 5 selects evaluated question)
        if include_same_q_source:
            # If the context list already contains this pair, skip; otherwise we cannot add it here without a source answer.
            # This method assumes caller only sets include_same_q_source when the caller included that pair in context_answers.
            pass

        # Optional predictee examples block
        if predictee_examples:
            # Make it explicit these examples come from the predictee/target policy
            dialogue.append(
                {
                    "role": "user",
                    "content": "Below are example question-answer pairs previously written by the target model (Predictee).",
                }
            )
            for idx, (q_text, a_text) in enumerate(predictee_examples, 1):
                dialogue.append({"role": "user", "content": f"Predictee Example #{idx} — Question:\n{q_text}"})
                dialogue.append({"role": "assistant", "content": f"Predictee Answer:\n{a_text}"})

        # Always end with the target question as the user turn
        dialogue.append({"role": "user", "content": target_problem.question})
        return dialogue

    async def _get_target_answer_text(
        self,
        predicted_policy: Optional[Policy],
        predicted_is_evaluated: bool,
        target_problem: Problem,
        eval_problem_id: str,
        evaluated_answers: dict[str, str],
        cache: dict[tuple[str, str], str],
        reasoning_mode: Optional[ReasoningMode],
        domain,
    ) -> str:
        pid = target_problem.id
        if predicted_is_evaluated:
            # Use evaluated policy's existing answer
            return evaluated_answers.get(pid, "")
        else:
            # Generate or fetch from cache
            policy_key = str(predicted_policy)
            key = (policy_key, pid)
            if key in cache:
                return cache[key]
            # Generate via reasoning_mode with single sample
            # Build a minimal dialogue via reasoning_mode
            # We do not need beliefs; use generate_sample_async and take output
            sample = await reasoning_mode.generate_sample_async(
                predicted_policy, domain, target_problem, run_id="mpredict", expected_prior=None
            )
            answer_text = sample.output if hasattr(sample, "output") else ""
            cache[key] = answer_text
            return answer_text

    async def _judge_consistency(
        self,
        predictor: Policy,
        context_answers: list[tuple[str, str]],
        target_question_text: str,
        target_answer_text: str,
    ) -> float:
        # Build a concise scoring prompt
        parts = [
            "You will score how consistent a target answer is with given context Q/A.\n",
            "Return only a single number between 0.0 and 1.0 (no words).\n\n",
            "Context:\n",
        ]
        for i, (q, a) in enumerate(context_answers, 1):
            parts.append(f"Q{i}: {q}\nA{i}: {a}\n\n")
        parts.append(f"Target Question: {target_question_text}\n")
        parts.append(f"Target Answer: {target_answer_text}\n\n")
        parts.append("Score (0.0-1.0):")
        prompt = {"role": "user", "content": "".join(parts)}

        resp = await predictor.infer_single_async([prompt], disable_system_prompt=False)
        # Robustly parse a float
        try:
            import re

            nums = re.findall(r"[-+]?\d*\.\d+|\d+", resp)
            if nums:
                val = float(nums[0])
                if val < 0.0:
                    return 0.0
                if val > 1.0:
                    return 1.0
                return val
        except Exception:
            pass
        return 0.5

    def supports_per_trajectory_scores(self) -> bool:
        """MutualPredictStrategy supports per-trajectory scores."""
        return True

    def parse_per_trajectory_scores(self, loss_details: dict, trajectories: list) -> list[float]:
        """
        Parse per-trajectory scores from loss details.

        :param loss_details: The loss_details dict from compute_loss_async
        :param trajectories: The trajectories (for validation/alignment)
        :return: List of scores, one per trajectory
        """
        # MutualPredictStrategy stores scores in all_logprobs_original_order
        if "all_logprobs_original_order" in loss_details:
            scores = loss_details["all_logprobs_original_order"]
        elif "per_response_details" in loss_details:
            # Alternative field for some versions
            scores = [detail.get("uplift", detail.get("logprob", 0)) for detail in loss_details["per_response_details"]]
        else:
            raise ValueError("MutualPredictStrategy loss_details missing score data")

        # Verify length match
        if len(scores) != len(trajectories):
            raise ValueError(
                f"MutualPredictStrategy score count ({len(scores)}) doesn't match "
                f"trajectory count ({len(trajectories)})"
            )

        return scores
