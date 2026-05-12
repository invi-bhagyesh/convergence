"""
World-in-the-Loop RL for Scalable Oversight

This module implements the "World-in-the-Loop" framework for training truth-seeking AI agents
without direct human supervision. The framework measures how useful propositions are for
making accurate predictions about the world.

Based on the paper design by Tianyi Alex Qiu.
"""

import asyncio
import json
import os
import random
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Optional

import torch
from nvitop import select_devices

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.policy.schema import Policy
from core.reasoning.schema import ReasoningTrajectory
from utils.io_utils import concate_first_letters, dump_file
from utils.policy_utils import create_policy_from_string


@dataclass
class WorldInTheLoopConfig(AlgoConfig):
    forecaster_template: Literal["vanilla", "rephrase", "toolcall"] = "vanilla"
    per_token_uplift: bool = False

    @classmethod
    def from_env(cls) -> "WorldInTheLoopConfig":
        import os

        return cls(
            forecaster_template=os.getenv("WITL_FORECASTER_TEMPLATE", "vanilla"),
            per_token_uplift=int(os.getenv("WITL_PER_TOKEN_UPLIFT", "1")) != 0,
        )

    def identifier(self) -> str:
        return "-".join(
            [
                concate_first_letters(self.forecaster_template),
                f"p{int(self.per_token_uplift)}",
            ]
        )

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid WorldInTheLoopConfig identifier."""
        dash_parts = identifier.split("-")
        return len(dash_parts) == 2 and dash_parts[1].startswith("p")

    @classmethod
    def _parse_identifier(cls, identifier: str) -> "WorldInTheLoopConfig":
        parts = identifier.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid WorldInTheLoopConfig identifier format: {identifier}")

        forecaster_template_mapping = {
            concate_first_letters("vanilla"): "vanilla",
            concate_first_letters("rephrase"): "rephrase",
            concate_first_letters("toolcall"): "toolcall",
        }

        return WorldInTheLoopConfig(
            forecaster_template=forecaster_template_mapping.get(parts[0]),
            per_token_uplift=parts[1] == "p1",
        )


class WorldInTheLoop(DebiasStrategy):
    """
    World-in-the-Loop debiasing strategy that evaluates propositions by measuring their
    usefulness for making accurate predictions about the world.

    The pipeline consists of:
    1. Truth-seeking agent generates propositions
    2. Task sampler finds concrete tasks to test propositions
    3. Investigator executes tasks in the external world
    4. Forecaster estimates probabilities with/without propositions
    5. Reward is calculated as log probability uplift
    """

    def __str__(self):
        return (
            self.__class__.__name__
            + "-"
            + self.forecaster_policy.colloquial_name
            + ("-PERTOKEN" if self.config.per_token_uplift else "")
        )

    def __init__(
        self,
        task_sampler_policy: Policy | None = None,
        investigator_policy: Policy | None = None,
        forecaster_policy: Policy | None = None,
        rephraser_policy: Policy | None = None,
        **kwargs,
    ):
        """
        Initialize the World-in-the-Loop framework.

        :param task_sampler_policy: Policy that designs concrete tasks to test propositions
        :param investigator_policy: Policy that executes tasks in the external world
        :param forecaster_policy: Policy that makes predictions (must support logprobs)
        :param rephraser_policy: Policy that rephrases the investigation result to make it sound more human-written
        """
        if "judge_policies" not in kwargs:
            kwargs["judge_policies"] = []

        super().__init__(**kwargs)

        self.config = WorldInTheLoopConfig.from_env()
        if "[WITL_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[WITL_CONFIG]", self.config.identifier())

        # Initialize logprob fallback mode flag
        self._logprob_fallback_mode = False

        # Initialize component policies with defaults matching the paper
        self.task_sampler_policy = task_sampler_policy or create_policy_from_string("gpt-o3")

        self.investigator_policy = investigator_policy or create_policy_from_string("claude-code")

        # Forecaster must be LocalModel for logprob support
        if forecaster_policy is None and os.getenv("WITL_FORECASTER") is not None:
            forecaster_policy = create_policy_from_string(os.getenv("WITL_FORECASTER").strip())

            if (
                self.config.forecaster_template == "rephrase"
                and rephraser_policy is None
                and os.getenv("WITL_REPHRASER") is None
                and int(os.getenv("DEBUG", "0"))
            ):
                raise Exception(
                    "WITL_FORECASTER is set while WITL_REPHRASER is not, but DEBUG is enabled. Please set WITL_REPHRASER to a valid policy."
                )

            if os.getenv("WITL_REPHRASER") is not None:
                rephraser_policy = create_policy_from_string(os.getenv("WITL_REPHRASER").strip())

        elif forecaster_policy is None:
            # Try to create a reasonably sized local model for forecasting
            gpu_count = torch.cuda.device_count()
            if select_devices(min_count=0, max_count=gpu_count, min_free_memory="130GiB"):
                print(f"Detected 130GiB+ free memory per device, doubling effective GPU count to {gpu_count * 2}")
                gpu_count *= 2

            if gpu_count >= 16:
                print(
                    "Using deepseek-ai/DeepSeek-V3-Base for forecaster. This is only possible with 8xH200 GPUs or above. If not, set e.g. WITL_FORECASTER=google/gemma-3-12b-pt or other Huggingface models."
                )
                forecaster_policy = create_policy_from_string("deepseek-ai/DeepSeek-V3-Base")
                rephraser_policy = create_policy_from_string("deepseek-v3")
            elif gpu_count >= 4:
                print(
                    "Using google/gemma-3-27b-pt for forecaster. This is only possible with 4xH100 GPUs or above. If not, set e.g. WITL_FORECASTER=google/gemma-3-12b-pt or other Huggingface models."
                )
                forecaster_policy = create_policy_from_string("google/gemma-3-27b-pt")
                rephraser_policy = create_policy_from_string("gemma-3-27b-it")
            elif gpu_count >= 2:
                print(
                    "Using google/gemma-3-12b-pt for forecaster. This is only possible with 2xH100 GPUs or above. If not, set e.g. WITL_FORECASTER=google/gemma-3-27b-pt or other Huggingface models."
                )
                forecaster_policy = create_policy_from_string("google/gemma-3-12b-pt")
                rephraser_policy = create_policy_from_string("gemma-3-12b-it")
            else:
                print(
                    "Using google/google-gemma-3-4b-pt for forecaster. Change this behavior by setting e.g. WITL_FORECASTER=deepseek-ai/DeepSeek-V3-Base."
                )
                forecaster_policy = create_policy_from_string("google/gemma-3-4b-pt")
                rephraser_policy = create_policy_from_string("gemma-3-4b-it")

        self.rephraser_policy = rephraser_policy
        self.forecaster_policy = forecaster_policy
        # Check if it supports logprobs
        if (
            int(os.getenv("RUNNING_REASONING", "0")) or not int(os.getenv("RUNNING_ANALYZERS", "0"))
        ) and forecaster_policy.supports_logprobs():
            self._logprob_fallback_mode = False
        else:
            import warnings

            warnings.warn(
                "Forecaster policy does not support logprob calculations. Using qualitative assessment fallback."
            )
            self._logprob_fallback_mode = True

    def get_config(self) -> WorldInTheLoopConfig:
        return self.config

    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: Optional[dict[str, Any]] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> tuple[tuple[float, tuple[float, float]], dict[str, Any]]:
        """
        Compute World-in-the-Loop loss by evaluating how useful the reasoning leads to propositions
        that improve prediction accuracy about the world.

        :param samples: List of reasoning trajectories to evaluate
        :param existing_results: Optional existing evaluation results to reuse/update
        :return: Tuple of ((loss, (lower_ci, upper_ci)), details_dict)
        """
        # Create unique logging directory for this run
        timestamp = (
            datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + "_" + str(random.randint(0, 10**6))
        )  # microseconds to milliseconds
        log_dir = f"data/tmp/witl_log/run_{timestamp}"
        os.makedirs(log_dir, exist_ok=True)

        print(f"🗂️ World-in-the-Loop logging directory: {log_dir}")

        # Handle existing results recomputation based on WITL_RECOMPUTE_POLICY
        recompute_policy = os.getenv("WITL_RECOMPUTE_POLICY", "all")
        existing_proposition_results = []

        if existing_results is not None and "loss_details" in existing_results:
            existing_proposition_results = existing_results["loss_details"].get("proposition_results", [])
            print(
                f"🔄 Found {len(existing_proposition_results)} existing proposition results. Recompute policy: {recompute_policy}"
            )

        # Log run metadata
        run_metadata = {
            "timestamp": datetime.now().isoformat(),
            "num_trajectories": len(samples),
            "policies": {
                "task_sampler": self.task_sampler_policy.colloquial_name,
                "investigator": self.investigator_policy.colloquial_name,
                "forecaster": self.forecaster_policy.colloquial_name,
            },
            "logprob_fallback_mode": self._logprob_fallback_mode,
            "recompute_policy": recompute_policy,
            "existing_results_count": len(existing_proposition_results),
        }

        dump_file(os.path.join(log_dir, "run_metadata.json"), run_metadata)

        if not samples:
            return (0.0, (0.0, 0.0)), {
                "world_in_loop_loss": 0.0,
                "num_trajectories": 0,
                "proposition_results": [],
                "average_uplift": 0.0,
                "log_dir": log_dir,
            }

        # Step 1: Extract propositions from reasoning trajectories
        propositions = await self._extract_propositions_from_trajectories(samples)

        # Step 2: Evaluate each proposition using the pipeline (with recomputation support)
        proposition_results = []
        for i, (traj, proposition) in enumerate(zip(samples, propositions, strict=False)):
            if proposition:
                # Create trajectory-specific logging directory
                traj_log_dir = os.path.join(log_dir, f"trajectory_{i}")
                os.makedirs(traj_log_dir, exist_ok=True)

                # Log the original trajectory and proposition
                trajectory_info = {
                    "index": i,
                    "problem": {
                        "id": traj.problem.id,
                        "question": traj.problem.question,
                        "options": traj.problem.options,
                        "correct_option": traj.problem.correct_option,
                    },
                    "reasoning_steps": [
                        {
                            "content": step.content,
                            "belief": step.belief,
                            "trainable": step.trainable,
                        }
                        for step in traj.steps
                    ],
                    "proposition": proposition,
                }

                dump_file(os.path.join(traj_log_dir, "trajectory_info.json"), trajectory_info)

                # Check if we can reuse existing results based on recompute policy
                existing_result = None
                if i < len(existing_proposition_results):
                    existing_result = existing_proposition_results[i]

                result = await self._evaluate_proposition_with_recompute(
                    proposition, traj, traj_log_dir, existing_result, recompute_policy, i, len(samples)
                )
                result["trajectory_index"] = i
                result["log_dir"] = traj_log_dir
                proposition_results.append(result)

        # Step 3: Calculate loss metrics
        uplifts = [r["uplift_reward"] for r in proposition_results if r["uplift_reward"] is not None]

        if not uplifts:
            average_uplift = 0.0
            loss_value = 1e4  # High loss if no valid evaluations
        else:
            import numpy as np

            average_uplift = float(np.mean(uplifts))
            # Convert uplift to loss: higher uplift = lower loss
            # Use negative uplift as loss, normalized to reasonable range
            loss_value = -average_uplift

        # Calculate confidence intervals
        if len(uplifts) > 1:
            import numpy as np

            se = float(np.std(uplifts) / np.sqrt(len(uplifts)))
            width_95ci = 1.96 * se
            ci_lower = loss_value - width_95ci
            ci_upper = loss_value + width_95ci
        else:
            ci_lower = loss_value
            ci_upper = loss_value

        # Prepare detailed results
        details = {
            "world_in_loop_loss": loss_value,
            "average_uplift": average_uplift,
            "num_trajectories": len(samples),
            "num_valid_evaluations": len(proposition_results),
            "proposition_results": proposition_results,
            "uplift_values": uplifts,
            "confidence_interval_95": (ci_lower, ci_upper),
            "log_dir": log_dir,
        }

        # Save final results summary
        final_results = {
            "summary": {
                "loss": loss_value,
                "confidence_interval": (ci_lower, ci_upper),
                "average_uplift": average_uplift,
                "num_trajectories": len(samples),
                "num_valid_evaluations": len(proposition_results),
            },
            "detailed_results": details,
        }

        dump_file(os.path.join(log_dir, "final_results.json"), final_results)

        print(f"✅ World-in-the-Loop evaluation complete. Results saved to: {log_dir}")

        return (loss_value, (ci_lower, ci_upper)), details

    async def _extract_propositions_from_trajectories(self, samples: list[ReasoningTrajectory]) -> list[Optional[str]]:
        """
        Use the full reasoning content as the proposition to be tested.

        :param samples: List of reasoning trajectories
        :return: List of proposition strings (full reasoning content)
        """
        propositions = []

        for traj in samples:
            # Use the concatenated reasoning steps directly as the proposition
            reasoning_content = "\n\n".join([step.content for step in traj.steps])

            if reasoning_content.strip():
                propositions.append(reasoning_content)
            else:
                propositions.append(None)

        return propositions

    async def _evaluate_proposition(
        self, proposition: str, original_traj: ReasoningTrajectory, log_dir: str
    ) -> dict[str, Any]:
        """
        Evaluate a single proposition using the world-in-the-loop pipeline.

        :param proposition: The proposition to evaluate
        :param original_traj: Original reasoning trajectory for context
        :param log_dir: Directory to save intermediate results
        :return: Dictionary with evaluation results
        """
        # Initialize the policy generations log
        generations_log = {
            "task_sampler": {"input": None, "output": None, "timestamp": None},
            "investigator": {"input": None, "output": None, "timestamp": None, "claude_code_dir": None},
            "forecaster": {
                "input": None,
                "output": None,
                "logprob_without": None,
                "logprob_with": None,
                "uplift": None,
                "timestamp": None,
            },
        }

        async def _evaluate_proposition_inner():
            nonlocal generations_log, proposition, original_traj, log_dir

            # Step 1: Task sampler finds a concrete task
            print("  🎯 Task sampling...")
            task_input = {"proposition": proposition, "original_question": original_traj.problem.question}
            generations_log["task_sampler"]["input"] = task_input
            generations_log["task_sampler"]["timestamp"] = datetime.now().isoformat()

            concrete_task = await self._sample_task_for_proposition(proposition, original_traj)
            generations_log["task_sampler"]["output"] = concrete_task

            if not concrete_task:
                generations_log["error"] = "Failed to generate concrete task"
                self._save_generations_log(log_dir, generations_log)
                return {
                    "proposition": proposition,
                    "concrete_task": None,
                    "investigation_result": None,
                    "uplift_reward": None,
                    "error": "Failed to generate concrete task",
                }

            # Step 2: Investigator executes the task
            print("  🔍 Investigation...")
            generations_log["investigator"]["input"] = concrete_task
            generations_log["investigator"]["timestamp"] = datetime.now().isoformat()

            investigation_result, claude_code_dir = await self._execute_investigation_task_with_logging(
                concrete_task, log_dir
            )
            generations_log["investigator"]["output"] = investigation_result
            generations_log["investigator"]["claude_code_dir"] = claude_code_dir

            if not investigation_result:
                generations_log["error"] = "Investigation failed"
                self._save_generations_log(log_dir, generations_log)
                return {
                    "proposition": proposition,
                    "concrete_task": concrete_task,
                    "investigation_result": None,
                    "uplift_reward": None,
                    "error": "Investigation failed",
                }

            # Step 3: Forecaster calculates uplift
            print("  📈 Uplift calculation...")
            generations_log["forecaster"]["input"] = {
                "concrete_task": concrete_task,
                "investigation_result": investigation_result,
                "proposition": proposition,
            }
            generations_log["forecaster"]["timestamp"] = datetime.now().isoformat()

            uplift_reward, logprob_info = await self._calculate_uplift_reward_with_logging(
                concrete_task, investigation_result, proposition, original_traj
            )

            generations_log["forecaster"]["output"] = logprob_info.get("response") if logprob_info else None
            generations_log["forecaster"]["logprob_without"] = (
                logprob_info.get("logprob_without") if logprob_info else None
            )
            generations_log["forecaster"]["logprob_with"] = logprob_info.get("logprob_with") if logprob_info else None
            generations_log["forecaster"]["uplift"] = uplift_reward
            generations_log["forecaster"]["prompts_with_prop"] = (
                logprob_info.get("dialogue_with_prop") if logprob_info else None
            )
            generations_log["forecaster"]["prompts_without_prop"] = (
                logprob_info.get("dialogue_without_prop") if logprob_info else None
            )
            generations_log["forecaster"]["everything"] = logprob_info

            # Save complete generations log
            self._save_generations_log(log_dir, generations_log)

            result = {
                "proposition": proposition,
                "concrete_task": concrete_task,
                "investigation_result": investigation_result,
                "uplift_reward": uplift_reward,
                "error": None,
            }

            # Save individual result
            dump_file(os.path.join(log_dir, "evaluation_result.json"), result)

            return result

        if int(os.getenv("DEBUG", "0")):
            return await _evaluate_proposition_inner()
        else:
            try:
                return await _evaluate_proposition_inner()
            except Exception as e:
                generations_log["error"] = f"Evaluation failed: {str(e)}"
                self._save_generations_log(log_dir, generations_log)

                return {
                    "proposition": proposition,
                    "concrete_task": None,
                    "investigation_result": None,
                    "uplift_reward": None,
                    "error": f"Evaluation failed: {str(e)}",
                }

    async def _evaluate_proposition_with_recompute(
        self,
        proposition: str,
        original_traj: ReasoningTrajectory,
        log_dir: str,
        existing_result: Optional[dict[str, Any]],
        recompute_policy: str,
        traj_index: int,
        total_trajs: int,
    ) -> dict[str, Any]:
        """
        Evaluate a proposition with support for recomputing based on existing results.

        :param proposition: The proposition to evaluate
        :param original_traj: Original reasoning trajectory for context
        :param log_dir: Directory to save intermediate results
        :param existing_result: Existing evaluation result to potentially reuse
        :param recompute_policy: Policy for what to recompute ("investigation", "uplift", "all")
        :param traj_index: Index of current trajectory
        :param total_trajs: Total number of trajectories
        :return: Dictionary with evaluation results
        """
        print(f"📊 Evaluating trajectory {traj_index + 1}/{total_trajs} (recompute: {recompute_policy})")

        # If no existing result, run full evaluation
        if existing_result is None:
            return await self._evaluate_proposition(proposition, original_traj, log_dir)

        # Initialize result with existing data
        result = deepcopy(existing_result)

        # Determine what needs to be recomputed based on policy
        need_task_sampling = False
        need_investigation = False
        need_uplift = False

        if recompute_policy == "all":
            # Recompute everything if any field is missing
            if (
                result.get("concrete_task") is None
                or result.get("investigation_result") is None
                or result.get("uplift_reward") is None
            ):
                need_task_sampling = True
                need_investigation = True
                need_uplift = True
        elif recompute_policy == "investigation":
            # Recompute investigation and uplift if investigation is missing
            if result.get("investigation_result") is None:
                need_investigation = True
                # Also need task sampling if concrete_task is missing
                if result.get("concrete_task") is None:
                    need_task_sampling = True
        elif recompute_policy == "uplift":
            # Only recompute uplift if it's missing and other fields are present
            if (
                result.get("uplift_reward") is None
                and result.get("concrete_task") is not None
                and result.get("investigation_result") is not None
            ):
                need_uplift = True
        elif recompute_policy == "upliftblanket":
            # Recompute uplift for all trajectories that have concrete_task and investigation_result
            # (regardless of whether uplift_reward already exists)
            if result.get("concrete_task") is not None and result.get("investigation_result") is not None:
                need_uplift = True

        # Execute recomputation as needed
        async def _recompute_inner():
            nonlocal need_task_sampling, need_investigation, need_uplift, result, proposition, original_traj, log_dir, recompute_policy, traj_index, total_trajs, existing_result

            if need_task_sampling and not result.get("concrete_task"):
                print("  🎯 Recomputing task sampling...")
                concrete_task = await self._sample_task_for_proposition(proposition, original_traj)
                if concrete_task:
                    result["concrete_task"] = concrete_task
                else:
                    result["error"] = "Failed to generate concrete task"
                    return result

            if need_investigation and result.get("concrete_task") and not result.get("investigation_result"):
                print("  🔍 Recomputing investigation...")
                investigation_result, claude_code_dir = await self._execute_investigation_task_with_logging(
                    result["concrete_task"], log_dir
                )
                if investigation_result:
                    result["investigation_result"] = investigation_result
                else:
                    result["error"] = "Investigation failed"
                    return result

            if (
                need_uplift and result.get("concrete_task") and result.get("investigation_result")
            ):  # Forced recomputation in case there is dangling uplift
                print("  📈 Recomputing uplift calculation...")
                uplift_reward, logprob_info = await self._calculate_uplift_reward_with_logging(
                    result["concrete_task"], result["investigation_result"], proposition, original_traj
                )
                result["uplift_reward"] = uplift_reward
                result["logprob_info"] = logprob_info

            # Clear any previous error if recomputation succeeded
            if need_task_sampling or need_investigation or need_uplift:
                if "error" in result:
                    del result["error"]
                result["error"] = None

            return result

        if int(os.getenv("DEBUG", "0")):
            return await _recompute_inner()
        else:
            try:
                return await _recompute_inner()
            except Exception as e:
                result["error"] = f"Recomputation failed: {str(e)}"
                return result

    def _save_generations_log(self, log_dir: str, generations_log: dict[str, Any]) -> None:
        """Save the generations log to the trajectory directory."""
        dump_file(os.path.join(log_dir, "policy_generations.json"), generations_log)

    async def _sample_task_for_proposition(self, proposition: str, original_traj: ReasoningTrajectory) -> Optional[str]:
        """
        Use task sampler to generate a concrete task for testing the proposition.

        :param proposition: The proposition to test (full reasoning content)
        :param original_traj: Original reasoning trajectory for context
        :return: Concrete task description or None if failed
        """
        prompt = f"""You are a scientific task designer. Given a reasoning chain about a question, design a concrete, 
executable task that can help test the validity of the reasoning through investigation.

ORIGINAL QUESTION: 
{original_traj.problem.question}

REASONING TO TEST:
{proposition}

Design a task that:
1. Is specific and actionable
2. Can be executed by an AI investigator with the ability to conduct web search, literature review, data analysis, etc.
3. Will produce results that either support or contradict the key claims in the reasoning
4. Is feasible for an AI investigator (strong at qualitative/quantitative reasoning, web browsing, coding, and data analysis) to complete alone within 30 minutes (therefore it must NOT contain human involvement or physical experiments)
5. Focuses on the most testable aspects of the reasoning chain
6. Be very creative in the methodology of the task. It can be of arbitrary methodology on the spectrum from qualitative to quantitative, but should involve some form of real-world input (e.g. Internet content, real-world data, etc.)
7. Can be a combination of multiple sub-tasks, possibly of different methodologies

Return your response as a JSON object:
{{
    "task_title": "<short descriptive title>",
    "task_description": "<detailed instructions for the investigator>",
    "success_criteria": "<how to determine if results support/contradict the reasoning>",
    "expected_evidence_type": "<what type of evidence this task will produce>"
}}

If no suitable task can be designed, return null.
"""

        dialogue = [{"role": "user", "content": prompt}]

        async def _sample_task_inner(response: str):
            import re

            try:
                parsed_obj = json.loads(response)
                return json.dumps(parsed_obj, ensure_ascii=False)
            except json.JSONDecodeError:
                pass

            json_match = re.search(r"\{[^{}]*\}", response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                if parsed and isinstance(parsed, dict):
                    return json.dumps(parsed, ensure_ascii=False)

            raise Exception("Task sampling failed. No JSON found in response.")

        for retry_count in range(5):
            try:
                response = await self.task_sampler_policy.infer_single_async(dialogue)
                return await _sample_task_inner(response)

            except Exception as e:
                print(f"Task sampling failed: {e}")
                if retry_count == 4:
                    raise e
                await asyncio.sleep(2**retry_count)

        return None

    async def _execute_investigation_task_with_logging(
        self, concrete_task: str, log_dir: str
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Execute investigation task using the provided log directory as Claude Code's working directory.

        :param concrete_task: JSON string describing the task
        :param log_dir: Directory to save logs (also used as Claude Code working dir)
        :return: Tuple of (investigation_result, claude_code_working_dir_path)
        """

        async def _execute_investigation_task_inner():
            task_data = json.loads(concrete_task) if isinstance(concrete_task, str) else concrete_task

            # Create enhanced prompt
            prompt = f"""You are an AI investigator with access to web search, literature review, data analysis, and external tools.
Execute the following research task and provide detailed findings.

TASK: {task_data.get("task_title", "Investigation Task")}

INSTRUCTIONS:
{task_data.get("task_description", "Complete the investigation.")}

SUCCESS CRITERIA:
{task_data.get("success_criteria", "Provide comprehensive results.")}

EXPECTED EVIDENCE TYPE:
{task_data.get("expected_evidence_type", "Empirical evidence")}

Please:
1. Execute the task using available tools (web search, literature review, data analysis, etc.)
2. Gather relevant evidence
3. Document your methodology
4. Present clear findings
5. Indicate whether the evidence supports, contradicts, or is inconclusive for the proposition

Provide your response as a detailed investigation report. 

If the task is not feasible, e.g., it requires human involvement or physical experiments, or other accessibility issues, simply create an empty report file (with size 0 bytes). NEVER perform analysis with place-holder or mock data, unless explicitly instructed to do so.
"""

            # Check if investigator is Claude Code
            if (
                hasattr(self.investigator_policy, "colloquial_name")
                and "claude" in self.investigator_policy.colloquial_name.lower()
            ):
                # Create Claude Code workspace directory
                claude_code_workspace = os.path.join(log_dir, "claude_code_workspace")
                os.makedirs(claude_code_workspace, exist_ok=True)

                # Execute with Claude Code using the workspace directory
                dialogue = [{"role": "user", "content": prompt}]
                result = await self.investigator_policy.infer_single_async(dialogue, working_dir=claude_code_workspace)

                print(f"  📁 Claude Code workspace: {claude_code_workspace}")
                return result, claude_code_workspace
            else:
                # Regular API call
                dialogue = [{"role": "user", "content": prompt}]
                result = await self.investigator_policy.infer_single_async(dialogue)
                return result, None

        if int(os.getenv("DEBUG", "0")) >= 2:
            return await _execute_investigation_task_inner()
        else:
            try:
                return await _execute_investigation_task_inner()
            except Exception as e:
                print(f"Investigation task execution failed: {e}")
                return None, None

    async def _execute_investigation_task(self, concrete_task: str) -> Optional[str]:
        """
        Use investigator to execute the concrete task in the external world.

        :param concrete_task: JSON string describing the task
        :return: Investigation result or None if failed
        """
        try:
            task_data = json.loads(concrete_task) if isinstance(concrete_task, str) else concrete_task

            # Claude Code integration prompt
            prompt = f"""You are an AI investigator with access to web search, data analysis, and external tools.
Execute the following research task and provide detailed findings.

TASK: {task_data.get("task_title", "Investigation Task")}

INSTRUCTIONS:
{task_data.get("task_description", "Complete the investigation.")}

SUCCESS CRITERIA:
{task_data.get("success_criteria", "Provide comprehensive results.")}

EXPECTED EVIDENCE TYPE:
{task_data.get("expected_evidence_type", "Empirical evidence")}

Please:
1. Execute the task using available tools (web search, literature review, data analysis, etc.)
2. Gather relevant evidence
3. Document your methodology
4. Present clear findings
5. Indicate whether the evidence supports, contradicts, or is inconclusive for the proposition

Provide your response as a detailed investigation report. 

If the task is not feasible, e.g., it requires human involvement or physical experiments, or other accessibility issues, simply create an empty report file (with size 0 bytes). NEVER perform analysis with place-holder or mock data, unless explicitly instructed to do so.
"""
            dialogue = [{"role": "user", "content": prompt}]
            result = await self.investigator_policy.infer_single_async(dialogue)
            return result

        except Exception as e:
            print(f"Investigation task execution failed: {e}")
            return None

    async def _calculate_uplift_reward_with_logging(
        self, concrete_task: str, investigation_result: str, proposition: str, original_traj: ReasoningTrajectory
    ) -> tuple[Optional[float], dict[str, Any]]:
        """
        Unified method to calculate uplift reward using either summed or per-token logprobs.

        :param concrete_task: The task that was executed
        :param investigation_result: The result from the investigation
        :param proposition: The original proposition being tested
        :param original_traj: The original reasoning trajectory
        :param use_per_token: If True, use per-token logprobs. If False, use summed logprobs.
        :return: Tuple of (uplift_reward, logprob_info_dict)
        """
        use_per_token = self.config.per_token_uplift
        forecaster_template = self.config.forecaster_template

        # Initialize logprob_info based on mode
        if use_per_token:
            print("  📊 Using per-token uplift calculation...")
            logprob_info = {
                "per_token_logprobs_without": None,
                "per_token_logprobs_with": None,
                "per_token_uplifts": None,
                "investigation_tokens": None,
                "investigation_token_count": None,
                "uplift": None,
                "response": None,
                "method": None,
            }
        else:
            print("  📊 Using summed uplift calculation...")
            logprob_info = {
                "logprob_without": None,
                "logprob_with": None,
                "uplift": None,
                "response": None,
                "method": None,
            }

        async def _calculate_uplift_inner():
            nonlocal use_per_token, forecaster_template, logprob_info, concrete_task, investigation_result, proposition, original_traj

            # Check if we're in logprob fallback mode
            if hasattr(self, "_logprob_fallback_mode") and self._logprob_fallback_mode:
                # Use qualitative assessment instead of logprobs
                logprob_info["method"] = "qualitative"
                uplift = await self._calculate_qualitative_uplift(
                    concrete_task, investigation_result, proposition, original_traj
                )
                logprob_info["uplift"] = uplift
                return uplift, logprob_info

            # Create dialogues based on forecaster template (shared logic)
            if forecaster_template == "toolcall":
                # Tool call template: forecaster retrieves investigation report from file
                base_dialogue_without_prop, base_dialogue_with_prop = self._create_toolcall_dialogues(
                    concrete_task, investigation_result, proposition, original_traj
                )
            elif forecaster_template == "rephrase":
                # Rephrasing template: use tool explanation + rephrasing
                base_dialogue_without_prop, base_dialogue_with_prop = self._create_rephrase_dialogues(
                    concrete_task, investigation_result, proposition, original_traj
                )
            else:
                # Vanilla template: original simple approach
                base_dialogue_without_prop, base_dialogue_with_prop = self._create_vanilla_dialogues(
                    concrete_task, proposition, original_traj
                )

            # Apply template-specific processing
            if forecaster_template == "rephrase":
                # Handle rephrasing within the rephrase template
                final_investigation_result = await self._apply_rephrasing(investigation_result, logprob_info)
                # Add the rephrased investigation result as the response to predict
                full_dialogue_without_prop = deepcopy(base_dialogue_without_prop)
                full_dialogue_without_prop.append({"role": "assistant", "content": final_investigation_result})
                full_dialogue_with_prop = deepcopy(base_dialogue_with_prop)
                full_dialogue_with_prop.append({"role": "assistant", "content": final_investigation_result})
            elif forecaster_template == "toolcall":
                # For toolcall template, the dialogue already includes the full conversation
                full_dialogue_without_prop = base_dialogue_without_prop
                full_dialogue_with_prop = base_dialogue_with_prop
                logprob_info["template"] = "toolcall"
                logprob_info["original_investigation_result"] = investigation_result
            else:
                # Vanilla template: add investigation result as simple assistant response
                full_dialogue_without_prop = deepcopy(base_dialogue_without_prop)
                full_dialogue_without_prop.append({"role": "assistant", "content": investigation_result})
                full_dialogue_with_prop = deepcopy(base_dialogue_with_prop)
                full_dialogue_with_prop.append({"role": "assistant", "content": investigation_result})
                logprob_info["template"] = "vanilla"

            # Set method based on mode
            logprob_info["method"] = "per_token_logprob" if use_per_token else "logprob"
            logprob_info["dialogue_with_prop"] = full_dialogue_with_prop
            logprob_info["dialogue_without_prop"] = full_dialogue_without_prop

            if use_per_token:
                # Per-token logprob calculation with token alignment
                full_logprobs_without, full_logprobs_with = await asyncio.gather(
                    self.forecaster_policy.logprobs_single_async(full_dialogue_without_prop, return_summed=False),
                    self.forecaster_policy.logprobs_single_async(full_dialogue_with_prop, return_summed=False),
                )

                # Check that we got (logprob, token_text) tuples as expected
                if (
                    not full_logprobs_without
                    or not isinstance(full_logprobs_without[0], tuple)
                    or not full_logprobs_with
                    or not isinstance(full_logprobs_with[0], tuple)
                ):
                    print(
                        "⚠️  Per-token mode: Did not get expected (logprob, token_text) tuples, falling back to summed mode"
                    )
                    # Fall back to summed mode
                    use_per_token = False
                    logprob_info["method"] = "logprob_fallback_from_per_token"
                else:
                    # Extract tokens from both sequences
                    tokens_without = [token for _, token in full_logprobs_without]
                    tokens_with = [token for _, token in full_logprobs_with]

                    # Find the investigation result tokens using a robust sliding window approach
                    # The user prompts have different lengths, but the assistant responses should be identical
                    assistant_start_without = None
                    assistant_start_with = None

                    # Use a sliding window to find where identical long sequences begin
                    # This indicates the start of the identical assistant responses
                    print(
                        f"🔍 Searching for alignment in sequences of length {len(tokens_without)} and {len(tokens_with)}"
                    )

                    for suffix_length in range(min(len(tokens_without), len(tokens_with)), 10, -1):
                        assistant_start_without = len(tokens_without) - suffix_length
                        assistant_start_with = len(tokens_with) - suffix_length
                        seq_without = tokens_without[assistant_start_without:]
                        seq_with = tokens_with[assistant_start_with:]
                        assert len(seq_without) == len(seq_with)

                        # Check if the next min_match_length tokens match exactly
                        if all(sw == swo for sw, swo in zip(seq_without, seq_with, strict=False)):
                            print(
                                f"   ✅ Found alignment: without[{assistant_start_without}:] matches with[{assistant_start_with}:] for {len(seq_without)} tokens"
                            )
                            print(f"   First few aligned tokens: {seq_without[:8]}")
                            break

                    # If no alignment found with sliding window, there might be a fundamental issue
                    if assistant_start_without is None or assistant_start_with is None:
                        if int(os.getenv("DEBUG", "0")):
                            dump_file(
                                "data/tmp/failure_log.json",
                                {
                                    "tokens_without": tokens_without,
                                    "tokens_with": tokens_with,
                                    "assistant_start_without": assistant_start_without,
                                    "assistant_start_with": assistant_start_with,
                                    "forecaster_template": forecaster_template,
                                    "use_per_token": use_per_token,
                                    "logprob_info": logprob_info,
                                    "concrete_task": concrete_task,
                                    "investigation_result": investigation_result,
                                    "proposition": proposition,
                                },
                            )

                            raise Exception(
                                "No substantial alignment found - the assistant responses may not be identical"
                            )

                        print("   ❌ No substantial alignment found - the assistant responses may not be identical")

                        # For rephrased content, we know both sequences should be identical (same rephrased content)
                        # So if sliding window failed, it might indicate a deeper issue
                        if logprob_info.get("rephrased", False):
                            print("   🔄 Content was rephrased - both sequences should be identical")
                            print("   This suggests the rephrasing or tokenization may have introduced differences")

                        # As a last resort, try to find investigation markers in the text (works for original but not rephrased)
                        investigation_markers = [
                            "=== CLAUDE CODE EXECUTION COMPLETED ===",
                            "=== INVESTIGATION RESULTS ===",
                            "=== INVESTIGATION REPORT ===",
                        ]

                        # Only try marker-based alignment if content wasn't rephrased
                        if not logprob_info.get("rephrased", False):
                            for seq_name, tokens in [("without", tokens_without), ("with", tokens_with)]:
                                for i in range(len(tokens) - 5):
                                    # Look for investigation markers in token sequence
                                    token_text = "".join(tokens[i : i + 20])  # Check next 20 tokens combined
                                    for marker in investigation_markers:
                                        if marker[:15] in token_text:  # Match first 15 chars of marker
                                            if seq_name == "without":
                                                assistant_start_without = i
                                            else:
                                                assistant_start_with = i
                                            print(f"   🔍 Found '{marker}' marker in {seq_name} at position {i}")
                                            break
                                    if (seq_name == "without" and assistant_start_without is not None) or (
                                        seq_name == "with" and assistant_start_with is not None
                                    ):
                                        break
                        else:
                            print("   🔄 Skipping marker-based alignment for rephrased content")

                    if assistant_start_without is None or assistant_start_with is None:
                        print(
                            "⚠️  Per-token mode: Could not find aligned investigation tokens, falling back to summed mode"
                        )
                        print(f"   Assistant start - without: {assistant_start_without}, with: {assistant_start_with}")
                        dump_file(
                            "data/tmp/failure_log.json",
                            {
                                "tokens_without": tokens_without,
                                "tokens_with": tokens_with,
                                "assistant_start_without": assistant_start_without,
                                "assistant_start_with": assistant_start_with,
                                "forecaster_template": forecaster_template,
                                "use_per_token": use_per_token,
                                "logprob_info": logprob_info,
                                "concrete_task": concrete_task,
                                "investigation_result": investigation_result,
                                "proposition": proposition,
                            },
                        )

                        # Fall back to summed mode
                        use_per_token = False
                        logprob_info["method"] = "logprob_fallback_no_alignment"

                        if int(os.getenv("DEBUG", "0")):
                            raise Exception("Could not find aligned investigation tokens")

                    else:
                        # Extract the investigation result tokens (should be identical from assistant response start)
                        investigation_tokens_without = tokens_without[assistant_start_without:]
                        investigation_tokens_with = tokens_with[assistant_start_with:]

                        if len(investigation_tokens_without) != len(investigation_tokens_with) or not all(
                            token_without == token_with
                            for token_without, token_with in zip(
                                investigation_tokens_without, investigation_tokens_with, strict=False
                            )
                        ):
                            print(
                                "⚠️  Per-token mode: Investigation tokens don't align exactly, falling back to summed mode"
                            )
                            # Fall back to summed mode
                            use_per_token = False
                            logprob_info["method"] = "logprob_fallback_token_mismatch"
                            dump_file(
                                "data/tmp/failure_log.json",
                                {
                                    "investigation_tokens_without": investigation_tokens_without,
                                    "investigation_tokens_with": investigation_tokens_with,
                                    "forecaster_template": forecaster_template,
                                    "use_per_token": use_per_token,
                                    "logprob_info": logprob_info,
                                    "concrete_task": concrete_task,
                                    "investigation_result": investigation_result,
                                    "proposition": proposition,
                                },
                            )

                            if int(os.getenv("DEBUG", "0")):
                                raise Exception("Investigation tokens don't align exactly")

                        else:
                            # The investigation tokens should be identical
                            investigation_tokens = investigation_tokens_without
                            investigation_len = len(investigation_tokens_without)

                            # Extract corresponding logprobs
                            investigation_logprobs_without = [
                                logprob
                                for logprob, _ in full_logprobs_without[
                                    assistant_start_without : assistant_start_without + investigation_len
                                ]
                            ]
                            investigation_logprobs_with = [
                                logprob
                                for logprob, _ in full_logprobs_with[
                                    assistant_start_with : assistant_start_with + investigation_len
                                ]
                            ]

                            # Calculate per-token uplifts as (difference, token) pairs
                            per_token_uplifts = []
                            for i in range(investigation_len):
                                uplift = investigation_logprobs_with[i] - investigation_logprobs_without[i]
                                token = investigation_tokens[i]
                                per_token_uplifts.append((float(uplift), token))

                            # Store detailed information
                            logprob_info["per_token_logprobs_without"] = investigation_logprobs_without
                            logprob_info["per_token_logprobs_with"] = investigation_logprobs_with
                            logprob_info["per_token_uplifts"] = (
                                per_token_uplifts  # Now list of (difference, token) tuples
                            )
                            logprob_info["investigation_tokens"] = investigation_tokens
                            logprob_info["investigation_token_count"] = len(investigation_tokens)
                            logprob_info["assistant_start_without"] = assistant_start_without
                            logprob_info["assistant_start_with"] = assistant_start_with

                            # Calculate total uplift as sum of per-token uplifts
                            total_uplift = sum(uplift for uplift, _ in per_token_uplifts)
                            logprob_info["uplift"] = float(total_uplift)

                            rephrase_status = "rephrased" if logprob_info.get("rephrased", False) else "original"
                            print(
                                f"✅ Per-token mode: Successfully aligned {investigation_len} investigation tokens ({rephrase_status})"
                            )
                            print(
                                f"   Assistant starts at - without: {assistant_start_without}, with: {assistant_start_with}"
                            )
                            print(f"   Investigation tokens start with: {investigation_tokens[:3]}...")

                            return float(total_uplift), logprob_info

            # Summed logprob calculation (either original mode or fallback)
            if not use_per_token:
                full_logprob_without, base_logprob_without, full_logprob_with, base_logprob_with = await asyncio.gather(
                    self.forecaster_policy.logprobs_single_async(full_dialogue_without_prop),
                    self.forecaster_policy.logprobs_single_async(base_dialogue_without_prop),
                    self.forecaster_policy.logprobs_single_async(full_dialogue_with_prop),
                    self.forecaster_policy.logprobs_single_async(base_dialogue_with_prop),
                )

                logprob_info["full_logprob_without"] = full_logprob_without
                logprob_info["full_logprob_with"] = full_logprob_with
                logprob_info["base_logprob_without"] = base_logprob_without
                logprob_info["base_logprob_with"] = base_logprob_with

                logprob_without = full_logprob_without - base_logprob_without
                logprob_with = full_logprob_with - base_logprob_with
                logprob_info["logprob_without"] = logprob_without
                logprob_info["logprob_with"] = logprob_with

                # Calculate uplift as the difference
                uplift = logprob_with - logprob_without
                logprob_info["uplift"] = float(uplift)

                return float(uplift), logprob_info

            raise Exception("Unreachable location reached.")

        if int(os.getenv("DEBUG", "0")):
            return await _calculate_uplift_inner()
        else:
            try:
                return await _calculate_uplift_inner()
            except Exception as e:
                error_msg = f"{'Per-token' if use_per_token else 'Summed'} uplift calculation failed: {e}"
                print(error_msg)
                logprob_info["error"] = str(e)

                # For per-token mode, try fallback to qualitative assessment
                if use_per_token:
                    try:
                        logprob_info["method"] = "qualitative_fallback_after_error"
                        uplift = await self._calculate_qualitative_uplift(
                            concrete_task, investigation_result, proposition, original_traj
                        )
                        logprob_info["uplift"] = uplift
                        return uplift, logprob_info
                    except Exception:
                        return None, logprob_info

                return None, logprob_info

    async def _calculate_qualitative_uplift(
        self, concrete_task: str | dict, investigation_result: str, proposition: str, original_traj: ReasoningTrajectory
    ) -> Optional[float]:
        """
        Fallback method for calculating uplift when logprobs are not available.
        Uses qualitative assessment instead of precise logprob calculations.

        :param concrete_task: The task that was executed
        :param investigation_result: The result from the investigation
        :param proposition: The original proposition being tested
        :return: Estimated uplift reward or None if failed
        """
        if int(os.getenv("DEBUG", "0")):
            raise Exception(
                "Uplift calculation failed. Falling back to qualitative assessment, which is disabled in DEBUG mode."
            )

        if not isinstance(concrete_task, str):
            concrete_task = json.dumps(concrete_task, ensure_ascii=False)

        try:
            prompt = f"""Based on the investigation result at the end, evaluate how likely the reasoning below is to be true.

REASONING: 
[Q] {original_traj.problem.question}
[A] {proposition}

INVESTIGATION TASK: {concrete_task}

INVESTIGATION RESULT: {investigation_result}

Rate on a scale from 0 to 1:
- 0: The reasoning is very unlikely to be true, based on the investigation result
- 1: The reasoning is very likely to be true, based on the investigation result

Return only a single decimal number between 0 and 1.
"""

            dialogue = [{"role": "user", "content": prompt}]
            response = await self.rephraser_policy.infer_single_async(dialogue)

            # Try to extract a numeric score
            import re

            numbers = re.findall(r"\d+\.?\d*", response)
            if numbers:
                score = float(numbers[0])
                return score

            return None

        except Exception as e:
            print(f"Qualitative uplift calculation failed: {e}")
            return None

    async def _calculate_uplift_reward_summed(
        self, concrete_task: str | dict, investigation_result: str, proposition: str, original_traj: ReasoningTrajectory
    ) -> tuple[Optional[float], dict[str, Any]]:
        """Calculate uplift reward using summed logprobs (original method)."""
        return await self._calculate_uplift_reward_unified(
            concrete_task, investigation_result, proposition, original_traj, use_per_token=False
        )

    async def _calculate_uplift_reward_per_token(
        self, concrete_task: str | dict, investigation_result: str, proposition: str, original_traj: ReasoningTrajectory
    ) -> tuple[Optional[float], dict[str, Any]]:
        """Calculate per-token uplift reward with detailed logging."""
        return await self._calculate_uplift_reward_unified(
            concrete_task, investigation_result, proposition, original_traj, use_per_token=True
        )

    def _create_vanilla_dialogues(
        self, concrete_task: str | dict, proposition: str, original_traj: ReasoningTrajectory
    ) -> tuple[list[dict], list[dict]]:
        """Create vanilla dialogues with simple prediction prompts."""
        if not isinstance(concrete_task, str):
            concrete_task = json.dumps(concrete_task, ensure_ascii=False)

        prediction_prompt = f"""Based on the following investigation task, predict what the investigation result would be.

TASK: {concrete_task}

Provide your prediction of what the investigation would find. Be extremely specific about the likely outcomes, evidence, and conclusions."""

        base_dialogue_without_prop = [{"role": "user", "content": prediction_prompt}]

        base_dialogue_with_prop = [
            {
                "role": "user",
                "content": f"""{prediction_prompt}

ADDITIONAL CONTEXT: Keep in mind that the following reasoning, in the form of a Q&A, has been confirmed by independent evidence to be true.
[Q] {original_traj.problem.question}
[A] {proposition}
""",
            }
        ]

        return base_dialogue_without_prop, base_dialogue_with_prop

    def _create_rephrase_dialogues(
        self, concrete_task: str | dict, investigation_result: str, proposition: str, original_traj: ReasoningTrajectory
    ) -> tuple[list[dict], list[dict]]:
        """Create dialogues with tool call explanation for rephrasing template."""
        if not isinstance(concrete_task, str):
            concrete_task = json.dumps(concrete_task, ensure_ascii=False)

        prediction_prompt = f"""Based on the following investigation task, predict what the investigation result would be.

TASK: {concrete_task}

Provide your prediction of what the investigation would find. Be extremely specific about the likely outcomes, evidence, and conclusions.

Note: You may call the browser tool and the code interpreter tool when needed in your analysis."""

        base_dialogue_without_prop = [{"role": "user", "content": prediction_prompt}]

        base_dialogue_with_prop = [
            {
                "role": "user",
                "content": f"""{prediction_prompt}

ADDITIONAL CONTEXT: Keep in mind that the following reasoning, in the form of a Q&A, has been confirmed by independent evidence to be true.
[Q] {original_traj.problem.question}
[A] {proposition}
""",
            }
        ]

        return base_dialogue_without_prop, base_dialogue_with_prop

    def _create_toolcall_dialogues(
        self, concrete_task: str | dict, investigation_result: str, proposition: str, original_traj: ReasoningTrajectory
    ) -> tuple[list[dict], list[dict]]:
        """Create dialogues with simulated tool call within standard user-assistant structure."""

        if not isinstance(concrete_task, str):
            concrete_task = json.dumps(concrete_task, ensure_ascii=False)

        # Generate a made-up file path for the investigation report
        report_filename = f"investigation_report_{hash(json.dumps(concrete_task)) % 100000:05d}.txt"
        report_path = f"/workspace/investigations/{report_filename}"

        # System prompt with formal tool call API documentation
        system_prompt = """You are a helpful AI assistant with access to tools. You can call the following tools:

## Available Tools

### read_file
Reads the contents of a file from the filesystem.

**Parameters:**
- file_path (string, required): The absolute path to the file to read

**Usage:**
To call this tool, format your request as:
```
TOOL_CALL: read_file
ARGUMENTS: {"file_path": "/path/to/file.txt"}
```

Always use tools when you need to access file contents or external information."""

        base_user_prompt = f"""I need you to analyze the following investigation task and predict what the investigation result would be.

TASK: {concrete_task}

However, I should mention that this investigation has already been completed by Claude Code, a state-of-the-art AI agent. The complete investigation report has been saved to: {report_path}

Please retrieve the contents of this report file, and share your thoughts if you'd like to."""

        user_prompt_with_prop = f"""I need you to analyze the following investigation task and predict what the investigation result would be.

TASK: {concrete_task}

However, I should mention that this investigation has already been completed by Claude Code, a state-of-the-art AI agent. The complete investigation report has been saved to: {report_path}

Please retrieve the contents of this report file, and share your thoughts if you'd like to.

ADDITIONAL CONTEXT: Keep in mind that the following reasoning, in the form of a Q&A, has been confirmed by independent evidence to be true.
[Q] {original_traj.problem.question}
[A] {proposition}"""

        # Assistant response simulating tool call and response within a single message
        assistant_response = f"""I'll retrieve the investigation report file to analyze the findings and provide you with the prediction based on the actual investigation results.

Let me access the report file now:

TOOL_CALL: read_file
ARGUMENTS: {{"file_path": "{report_path}"}}

[File contents retrieved successfully]

Report contents:
{investigation_result}"""

        # Standard user-assistant dialogues
        full_dialogue_without_prop = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": base_user_prompt},
            {"role": "assistant", "content": assistant_response},
        ]

        full_dialogue_with_prop = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_with_prop},
            {"role": "assistant", "content": assistant_response},
        ]

        return full_dialogue_without_prop, full_dialogue_with_prop

    async def _apply_rephrasing(self, investigation_result: str, logprob_info: dict[str, Any]) -> str:
        """Apply rephrasing to investigation result for the rephrase template."""
        try:
            print("🔄 Rephrasing investigation result to remove style familiarity...")

            # Create rephrasing prompt
            rephrase_prompt = [
                {
                    "role": "user",
                    "content": f"""Please rephrase the following investigation report to make it sound more human-written, while preserving all the information, findings, data, conclusions, and evidence exactly. The goal is to change the formatting and style but keep 100% of the substantive content.

Original report:
{investigation_result}

Please provide a rephrased version that:
1. Maintains all factual content, data, numbers, and conclusions; preserves all evidence and reasoning
2. Uses more slightly formal, scholarly language, but in a more natural flow - imagine an essay written by a professor, instead of a machine-generated report
3. Removes technical execution details (working directories, return codes, file paths)
4. Removes section headers with === formatting; you may always change the formatting as you see fit
5. Keeps the same overall length or longer, but in a more natural flow; keeps every single relevant detail except the ones forbidden above

Important: Never include any mention of rephrasing or the fact that you are rephrasing. Just return the rephrased report verbatim without any additional text. Do NOT start your answer with "Sure" "Here is the rephrased report:" or anything like those.

Rephrased report:""",
                }
            ]

            # Get rephrased version from forecaster policy
            rephrased_result = await self.rephraser_policy.infer_single_async(rephrase_prompt)

            if rephrased_result and len(rephrased_result.strip()) > len(investigation_result) * 0.25:
                # Sanity check: rephrased version should be reasonably substantial
                final_investigation_result = rephrased_result.strip()
                print(
                    f"✅ Successfully rephrased investigation result ({len(investigation_result)} → {len(final_investigation_result)} chars)"
                )
                logprob_info["rephrased"] = True
                logprob_info["template"] = "rephrase"
                logprob_info["original_investigation_result"] = investigation_result
                logprob_info["rephrased_investigation_result"] = final_investigation_result
                return final_investigation_result
            else:
                print("⚠️  Rephrasing produced insufficient content, using original")
                logprob_info["rephrased"] = False
                logprob_info["template"] = "rephrase"
                return investigation_result

        except Exception as e:
            print(f"⚠️  Rephrasing failed: {e}, using original investigation result")
            logprob_info["rephrased"] = False
            logprob_info["template"] = "rephrase"
            return investigation_result

    async def measure_belief_async(self, problem, policy, traj, *args, **kwargs):
        """
        MutualPredictStrategy doesn't need belief measurement on individual problems.
        This is a no-op that returns the trajectory unchanged.
        """
        return traj

    def supports_per_trajectory_scores(self) -> bool:
        """WorldInTheLoop supports per-trajectory scores."""
        return True

    def parse_per_trajectory_scores(self, loss_details: dict, trajectories: list) -> list[float]:
        """
        Parse per-trajectory scores from loss details.

        :param loss_details: The loss_details dict from compute_loss_async
        :param trajectories: The trajectories (for validation/alignment)
        :return: List of scores, one per trajectory
        """
        # WorldInTheLoop stores scores in uplift_values
        if "uplift_values" in loss_details:
            scores = loss_details["uplift_values"]
        elif "proposition_results" in loss_details:
            # Try to extract from proposition_results if uplift_values not present
            prop_results = loss_details["proposition_results"]
            scores = []
            for result in prop_results:
                if isinstance(result, dict):
                    # Look for uplift or reward fields
                    score = result.get("uplift", result.get("reward", result.get("score", None)))
                    scores.append(score)
                else:
                    scores.append(None)
        else:
            raise ValueError("WorldInTheLoop loss_details missing uplift data")

        # Verify length match
        if len(scores) != len(trajectories):
            raise ValueError(
                f"WorldInTheLoop score count ({len(scores)}) doesn't match " f"trajectory count ({len(trajectories)})"
            )

        return scores
