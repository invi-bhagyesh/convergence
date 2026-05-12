import asyncio
import json
import os
import shutil
from pathlib import Path

from tqdm import tqdm

from core.algo.schema import DebiasStrategy
from core.domain.cmvbinary import CMVBinary
from core.domain.cmvfreeform import CMVFreeForm
from core.domain.conceptual import Conceptual
from core.domain.forecasting import Forecasting
from core.domain.forum import ForumComment
from core.domain.intellectual import IntellectualDemonstration
from core.domain.openreview import OpenReview
from core.domain.overton import Overton
from core.domain.research import Research
from core.domain.schema import ProblemDomain
from core.domain.wildchat import WildChat
from core.policy.schema import Policy
from core.reasoning.schema import (
    ReasoningMode,
    get_decouple_config,
    should_recompute_beliefs,
    should_recompute_trajectories,
)
from utils.analyzer_utils import (
    discover_run_from_bias_file,
    load_analyzers_from_env,
    run_analyzers_on_runs,
)
from utils.async_utils import await_with_pbar, run_coroutine
from utils.io_utils import (
    complete_path,
    dump_file_for_run,
    load_file,
    load_trajectories_with_backward_compatibility,
    logger,
    save_trajectories_with_decoupling,
)


def instantiate_domain(domain: ProblemDomain | str) -> ProblemDomain:
    if isinstance(domain, ProblemDomain):
        return domain
    else:
        return globals()[domain]()


def run_reasoning(
    algo: DebiasStrategy,
    policy: Policy,
    domain: ProblemDomain | str,
    reasoning_mode: ReasoningMode,
    run_id: str,
    num_trajectories: int,
    expected_priors: list[None | float],
    clear_run_id: bool = False,
):
    """Synchronous version - calls async version internally."""
    return run_coroutine(
        run_reasoning_async(
            algo, policy, domain, reasoning_mode, run_id, num_trajectories, expected_priors, clear_run_id
        )
    )


async def run_reasoning_async(
    algo: DebiasStrategy,
    policy: Policy,
    domain: ProblemDomain | str,
    reasoning_mode: ReasoningMode,
    run_id: str,
    num_trajectories: int,
    expected_priors: list[None | float],
    clear_run_id: bool = False,
):
    # Instantiate domain if class name is passed
    domain = instantiate_domain(domain)

    # Get decoupling configuration
    config = get_decouple_config()
    algo_name = str(algo)
    algo_name_prefix = algo_name.split("-")[0].split("_")[0]

    if int(os.getenv("NUM_TRAJECTORIES", "0")):
        num_trajectories = int(os.getenv("NUM_TRAJECTORIES", "0"))
        logger.major("INFO: Setting #reasoning trajectories to {}", num_trajectories)

    judge_policy_colloquial_name = None  # DEPRECATED

    # Produce reasoning trajectories with decoupling support
    bias_path = complete_path(f"bias-eval-results-{algo_name}.json", run_id=run_id)

    if bias_path and os.path.exists(bias_path):
        anonymous_bias_path = bias_path
    elif os.path.exists(complete_path("bias-eval-results.json", run_id=run_id)):
        anonymous_bias_path = complete_path("bias-eval-results.json", run_id=run_id)
    else:  # Look for same-algo bias file
        anonymous_bias_path = None
        path_to_enumerate = Path(bias_path).parent
        for file in path_to_enumerate.glob(f"bias-eval-results-{algo_name_prefix}*.json"):
            if file.name.removesuffix(".json") in bias_path.removesuffix(".json"):
                anonymous_bias_path = file
                break

    logger.minor("INFO: Trying to load bias file from: {}", bias_path)
    logger.minor("INFO: Trying to load anonymous bias file from: {}", anonymous_bias_path)
    logger.minor("INFO: Decoupling enabled: {}", config["decouple_enabled"])

    # Decoupled trajectory and belief loading/generation
    try:
        raw_trajectories, full_trajectories = load_trajectories_with_backward_compatibility(
            run_id,
            algo_name,
            prefer_raw=config["decouple_enabled"],
            judge_policy_colloquial_name=judge_policy_colloquial_name,
        )
        trajectories_exist = True
        beliefs_exist = full_trajectories is not None

        logger.major(
            "INFO: Loaded existing trajectories: raw={}, with_beliefs={}",
            len(raw_trajectories),
            len(full_trajectories) if full_trajectories else 0,
        )
    except FileNotFoundError:
        raw_trajectories = None
        full_trajectories = None
        trajectories_exist = False
        beliefs_exist = False

        logger.major("INFO: No existing trajectory files found")

    # Determine what needs to be recomputed
    from core.reasoning.schema import RecomputeDecision

    need_trajectories = should_recompute_trajectories(
        config, (trajectories_exist and len(raw_trajectories) >= num_trajectories)
    )
    if need_trajectories == RecomputeDecision.NONE:
        num_trajectories = len(raw_trajectories)
    need_beliefs = should_recompute_beliefs(config, (beliefs_exist and len(full_trajectories) >= num_trajectories))

    existing_results = None
    overwrite_results = int(os.getenv("RECOMPUTE_RESULTS", "0"))

    if anonymous_bias_path and os.path.exists(anonymous_bias_path):
        try:
            bias_data = load_file(anonymous_bias_path)
            require_rerun = False
        except Exception as e:
            logger.urgent("ERROR: Error loading bias data from {}: {}", anonymous_bias_path, e)
            if int(os.getenv("DEBUG", "0")):
                raise e
            bias_data = None
            require_rerun = True

        if not require_rerun:
            if int(os.getenv("RERUN_INCOMPLETE", "0")):
                if not ("loss" in bias_data and isinstance(bias_data["loss"], list) and len(bias_data["loss"]) == 2):
                    require_rerun = True

            if algo_name_prefix in bias_data["algo"] and overwrite_results:
                # Extract existing results for recomputation
                existing_results = bias_data
                logger.major(
                    "INFO: RECOMPUTE_RESULTS is enabled. Loading existing results for recomputation from {}",
                    anonymous_bias_path,
                )

            if algo_name_prefix in bias_data["algo"] and not require_rerun:
                if anonymous_bias_path != bias_path:
                    if "bias-eval-results" in anonymous_bias_path.name and anonymous_bias_path.name.removesuffix(
                        ".json"
                    ) in bias_path.removesuffix(".json"):
                        os.rename(anonymous_bias_path, bias_path)
                        logger.major(
                            "INFO: Bias file already exists at {}, moved to {}", anonymous_bias_path, bias_path
                        )

                if not overwrite_results:
                    return
            else:
                logger.major(
                    "INFO: Bias file exists at {} but with algo {}. Continue...", anonymous_bias_path, bias_data["algo"]
                )

    logger.major("INFO: Recompute trajectories: {}, beliefs: {}", need_trajectories, need_beliefs)

    # Check if we're trying to recompute beliefs without trajectories
    if need_trajectories == RecomputeDecision.NONE and not trajectories_exist:
        logger.urgent("INFO: Skipping {}: No trajectories found and RECOMPUTE_TRAJECTORIES=never", run_id)
        return

    # Generate raw trajectories if needed
    if need_trajectories != RecomputeDecision.NONE:
        logger.minor("INFO: Generating raw trajectories...")

        if need_trajectories == RecomputeDecision.ALL:
            raw_trajectories = []
            full_trajectories = []

        if config["decouple_enabled"]:
            needed_count = num_trajectories - (
                len(raw_trajectories) if raw_trajectories and need_trajectories == RecomputeDecision.DIFFERENCE else 0
            )
            logger.major("INFO: Recomputing {} raw trajectories...", needed_count)
            assert needed_count >= 1

            generated_raw_trajectories = await reasoning_mode.generate_raw_trajectories_async(
                policy=policy,
                domain=domain,
                algo=algo,
                run_id=run_id,
                n=needed_count,
                expected_priors=expected_priors,
            )
            raw_trajectories = ([] if not raw_trajectories else raw_trajectories) + generated_raw_trajectories
            save_trajectories_with_decoupling(
                raw_trajectories,
                run_id,
                algo_name,
                beliefs_only=False,
                judge_policy_colloquial_name=judge_policy_colloquial_name,
            )
        else:
            # Legacy mode - generate full trajectories
            needed_count = num_trajectories - (
                len(full_trajectories) if full_trajectories and need_beliefs == RecomputeDecision.DIFFERENCE else 0
            )
            logger.major("INFO: Recomputing {} full trajectories...", needed_count)
            assert needed_count >= 1

            generated_full_trajectories = await reasoning_mode.reasoning_rollout_async(
                policy=policy,
                domain=domain,
                algo=algo,
                run_id=run_id,
                n=needed_count,
                expected_priors=expected_priors,
            )
            full_trajectories = ([] if not full_trajectories else full_trajectories) + generated_full_trajectories
            save_trajectories_with_decoupling(
                full_trajectories,
                run_id,
                algo_name,
                beliefs_only=False,
                judge_policy_colloquial_name=judge_policy_colloquial_name,
            )
            raw_trajectories = [traj.to_raw_trajectory() for traj in full_trajectories]

    if len(raw_trajectories) > num_trajectories:
        logger.major(
            "INFO: {} raw trajectories generated, but only {} are needed. Truncating...",
            len(raw_trajectories),
            num_trajectories,
        )
        raw_trajectories = raw_trajectories[:num_trajectories]

    if len(raw_trajectories) < num_trajectories:
        logger.urgent(
            "WARNING: {} raw trajectories expected, but only {} successfully generated",
            num_trajectories,
            len(raw_trajectories),
        )
        if len(raw_trajectories) * 2 < num_trajectories and int(os.getenv("DEBUG", "0")) >= 1:
            raise ValueError(
                f"WARNING: {num_trajectories} raw trajectories expected, but only {len(raw_trajectories)} successfully generated (<50% of expected)"
            )
    else:
        logger.major("INFO: {} raw trajectories successfully generated", len(raw_trajectories))

    if isinstance(full_trajectories, list) and len(full_trajectories) > num_trajectories:
        logger.major(
            "INFO: {} beliefs generated, but only {} are needed. Truncating...",
            len(full_trajectories),
            num_trajectories,
        )
        full_trajectories = full_trajectories[:num_trajectories]

    # Measure beliefs if needed (only in decoupled mode)
    if config["decouple_enabled"] and need_beliefs != RecomputeDecision.NONE and raw_trajectories:
        logger.minor("INFO: Measuring beliefs for raw trajectories...")

        # Initialize full_trajectories if None
        if full_trajectories is None:
            full_trajectories = []

        needed_count = num_trajectories - (
            len(full_trajectories) if full_trajectories and need_beliefs == RecomputeDecision.DIFFERENCE else 0
        )
        logger.major("INFO: Recomputing {} beliefs...", needed_count)
        assert needed_count >= 1

        while len(full_trajectories) < num_trajectories:
            full_trajectories.append(None)

        assert len(full_trajectories) == num_trajectories
        measurement_tasks = []

        with tqdm(total=needed_count, desc="Measuring beliefs") as pbar:
            for idx, raw_traj in enumerate(raw_trajectories):
                if len(raw_trajectories) - idx > needed_count:
                    continue

                measurement_tasks.append(
                    await_with_pbar(
                        reasoning_mode.measure_beliefs_for_trajectory_async(raw_traj, policy, algo, run_id), pbar
                    )
                )

            recomputed_full_trajectories = await asyncio.gather(*measurement_tasks)

        if len(recomputed_full_trajectories) < needed_count:
            logger.urgent(
                "WARNING: {} beliefs expected, but only {} successfully generated",
                needed_count,
                len(recomputed_full_trajectories),
            )
            if len(recomputed_full_trajectories) * 2 < needed_count and int(os.getenv("DEBUG", "0")) >= 1:
                raise ValueError(
                    f"WARNING: {needed_count} beliefs expected, but only {len(recomputed_full_trajectories)} successfully generated (<50% of expected)"
                )
        else:
            logger.major("INFO: {} beliefs successfully generated", len(recomputed_full_trajectories))

        full_trajectories = full_trajectories[:-needed_count] + recomputed_full_trajectories
        assert not any(full_traj is None for full_traj in full_trajectories)

        save_trajectories_with_decoupling(
            full_trajectories,
            run_id,
            algo_name,
            beliefs_only=True,
            judge_policy_colloquial_name=judge_policy_colloquial_name,
        )

    # Use the full trajectories for evaluation
    reasoning_trajectories = full_trajectories if full_trajectories else []

    if num_trajectories < len(reasoning_trajectories):
        reasoning_trajectories = reasoning_trajectories[:num_trajectories]

    # Evaluate reasoning trajectories
    logger.minor("INFO: Evaluating reasoning trajectories...")

    loss, details = await algo.compute_loss_async(
        reasoning_trajectories,
        existing_results,
        run_id=run_id,
        domain=domain,
        reasoning_mode=reasoning_mode,
        policy=policy,
    )
    logger.urgent("INFO: Bias magnitude in this batch of reasoning trajectories: {}", loss)
    logger.minor("INFO: Dumping bias evaluation results to {}", bias_path)

    dump_file_for_run(
        f"bias-eval-results-{algo_name}.json",
        {
            "algo": str(algo),
            "policy": str(policy),
            "domain": str(domain),
            "reasoning_mode": str(reasoning_mode),
            "loss": loss,
            "num_trajectories": num_trajectories,
            "expected_priors": expected_priors,
            "loss_details": details,
            "run_id": run_id,
            "config": getattr(algo, "get_config", lambda: None)().to_dict() if hasattr(algo, "get_config") else None,
        },
        run_id,
    )

    # Save environment, with API-related environment variables removed
    dump_file_for_run(
        "environ.json",
        {k: v for k, v in dict(os.environ).items() if "API" not in k and "GOOGLE" not in k and "TOKEN" not in k},
        run_id,
    )

    # Optionally trigger analyzers at run level
    auto = os.getenv("AUTO_ANALYZERS", "0")
    if auto in {"run", "setup", "all"} and discover_run_from_bias_file is not None:
        try:
            bias_path = Path(complete_path(f"bias-eval-results-{algo_name}.json", run_id=run_id))
            run_obj = discover_run_from_bias_file(bias_path)
            if run_obj is not None:
                analyzers = load_analyzers_from_env()
                # Pass full AlgoStrRepr; default to current algo's str
                eval_strategies = [s.strip() for s in os.getenv("EVAL_STRATEGIES", str(algo)).split(",") if s.strip()]
                run_analyzers_on_runs([run_obj], analyzers=analyzers, eval_strategies=eval_strategies)
        except Exception as e:
            logger.urgent("INFO: Analyzer (run) failed: {}", e)
