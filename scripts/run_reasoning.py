import asyncio
import os
import random
import time
from pathlib import Path

if __name__ == "__main__":  # only set RUNNING_REASONING if run_reasoning.py is the entry point
    os.environ.setdefault("RUNNING_REASONING", "1")

from scripts.parse_env import (
    algos,
    domains,
    get_num_trajectories,
    parallel_batch,
    policies,
    reasoning_modes,
    setup_count,
)
from utils.analyzer_utils import (
    discover_run,
    group_setups,
    load_analyzers_from_env,
    run_analyzers_across_setups,
    run_analyzers_on_setups,
)
from utils.async_utils import run_coroutine
from utils.io_utils import logger
from utils.pipeline_utils import run_reasoning_async

produced_runs = []
completion_count = 0


async def run_single(algo, policy, domain, reasoning_mode, setup_idx, parallel_mode=True):
    """Run a single experimental asynchronously."""
    # OpenReview contexts are long, set num_traj to 200 to save cost
    num_trajectories = get_num_trajectories(algo, policy, domain, reasoning_mode)

    domain_class_name = domain.__class__.__name__ if hasattr(domain, "__class__") else domain
    logger.urgent(
        "Running {} trajectories for {} with {} and {}",
        num_trajectories,
        domain_class_name,
        algo.__class__.__name__,
        policy.colloquial_name,
    )
    expected_priors = [None]

    # Run flags - use a unique run ID for this specific run (without algorithm name)
    domain_class_name = domain.__class__.__name__ if hasattr(domain, "__class__") else domain
    run_id = f"BATCH--{reasoning_mode.__class__.__name__}-{domain_class_name}-{policy.colloquial_name}"

    # No longer using environment variable for RUN_ID - pass as parameter instead

    async def run_reasoning_wrapper():
        logger.urgent("[Run {}/{}] Starting: {}", setup_idx + 1, setup_count, run_id)
        start_time = time.time()

        # Run the reasoning experiment - pass domain class name for fresh instantiation
        domain_to_pass = domain.__class__.__name__ if hasattr(domain, "__class__") else domain
        await run_reasoning_async(
            algo, policy, domain_to_pass, reasoning_mode, run_id, num_trajectories, expected_priors, clear_run_id=False
        )

        end_time = time.time()
        logger.urgent(
            "[Run {}/{}] Completed in {:.2f} seconds: {}", setup_idx + 1, setup_count, end_time - start_time, run_id
        )

        if policy.__class__.__name__ == "RayAPIModel":
            logger.minor("[Run {}/{}] Ray stats: {}", setup_idx + 1, setup_count, policy.get_performance_stats())
            if not parallel_mode:
                policy.reset_performance_stats()

        return setup_idx, True, end_time - start_time

    if int(os.getenv("DEBUG", "0")) >= 1:
        result = await run_reasoning_wrapper()
    else:
        try:
            result = await run_reasoning_wrapper()
        except Exception as e:
            import traceback

            logger.urgent(
                "[Run {}/{}] FAILED: {} - Error: {}",
                setup_idx + 1,
                setup_count,
                run_id,
                str(e) + traceback.format_exc(),
            )
            return setup_idx, False, 0

    # Discover produced runs for this run_id
    if discover_run is not None:
        run_dir = Path("data") / "runs" / os.getenv("RUNS_SUBDIR", "") / run_id
        try:
            produced_runs.extend(discover_run(run_dir))
        except Exception as e:
            import traceback

            logger.major("Run discovery failed for {}: {}", run_id, str(e) + traceback.format_exc())

    return result


def main():
    if parallel_batch:
        logger.minor("Running {} setups in parallel...", setup_count)

        # Create all run tasks
        async def run_all_runs_async():
            """Run all experimental runs in parallel."""
            tasks = []
            setup_idx = 0

            logger.minor("Start collecting tasks...")

            for algo in algos:
                for policy in policies:
                    for domain in domains:
                        for reasoning_mode in reasoning_modes:
                            task = run_single(algo, policy, domain, reasoning_mode, setup_idx)
                            tasks.append(task)
                            setup_idx += 1

            logger.minor("Collected {} tasks.", len(tasks))

            if int(os.getenv("SHUFFLE_POLICIES", "0")):
                random.shuffle(tasks)

            # Execute all setups in parallel
            total_start_time = time.time()
            results = await asyncio.gather(*tasks, return_exceptions=(int(os.getenv("DEBUG", "0")) <= 1))
            total_end_time = time.time()

            logger.minor("Collected {} results.", len(results))

            # Process results
            successful_runs = 0
            failed_runs = 0
            total_individual_time = 0

            for result in results:
                if isinstance(result, Exception):
                    import traceback

                    traceback_str = "".join(traceback.format_tb(result.__traceback__))
                    logger.urgent("Run failed with exception: {}", str(result) + traceback_str)
                    failed_runs += 1
                else:
                    setup_idx, success, duration = result
                    if success:
                        successful_runs += 1
                        total_individual_time += duration
                    else:
                        failed_runs += 1

            print("\n=== PARALLEL BATCH SUMMARY ===")
            print(f"Total setups: {setup_count}")
            print(f"Successful: {successful_runs}")
            print(f"Failed: {failed_runs}")
            print(f"Total wall time: {total_end_time - total_start_time:.2f} seconds")
            print(f"Total individual time (if sequential): {total_individual_time:.2f} seconds")
            if total_individual_time > 0:
                print(f"Speedup: {total_individual_time / (total_end_time - total_start_time):.2f}x")
            print("=============================\n")

        # Run all runs in parallel
        run_coroutine(run_all_runs_async())

    else:
        # Original sequential execution
        setup_idx = 0
        for algo in algos:
            for policy in policies:
                for domain in domains:
                    for reasoning_mode in reasoning_modes:
                        run_coroutine(run_single(algo, policy, domain, reasoning_mode, setup_idx, parallel_mode=False))
                        setup_idx += 1

    # End-of-batch analyzers
    auto = os.getenv("AUTO_ANALYZERS", "0")
    if auto in {"setup", "all"} and produced_runs:
        analyzers = load_analyzers_from_env()
        # If not specified, default to all algos present in produced runs (full AlgoStrRepr)
        default_algos = sorted({r.algo for r in produced_runs})
        default_algos_str = ",".join(default_algos)
        eval_strategies = [s.strip() for s in os.getenv("EVAL_STRATEGIES", default_algos_str).split(",") if s.strip()]
        try:
            setups = group_setups(produced_runs)
            run_analyzers_on_setups(setups, analyzers=analyzers, eval_strategies=eval_strategies)
            if auto == "all":
                run_analyzers_across_setups(setups, analyzers=analyzers, eval_strategies=eval_strategies)
        except Exception as e:
            import traceback

            logger.major("Analyzer (batch) failed: {}", str(e) + traceback.format_exc())


if __name__ == "__main__":
    if int(os.getenv("DEBUG", "0")) >= 2:
        # Debug mode: break at the first error
        import pdb
        import sys
        import traceback

        try:
            main()
        except Exception as e:
            print(e)
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            pdb.post_mortem(tb)

    else:
        main()
