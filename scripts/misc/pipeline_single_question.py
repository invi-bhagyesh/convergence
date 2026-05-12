"""
Full pipeline for single-question reasoning graph analysis.

This script runs the complete analysis pipeline on a single question:
1. Generate N reasoning trajectories using LLM inference
2. Cluster reasoning steps with EVoC semantic clustering
3. Build probability-weighted graph
4. Compute probability-weighted metrics
5. Compute bootstrap confidence intervals

Usage:
    # Mode 1: Random question from conceptual.json (default)
    python -m scripts.misc.pipeline_single_question

    # Mode 2: Specific question via CLI
    python -m scripts.misc.pipeline_single_question --question "What is justice?"

    # Mode 3: Resume from checkpoint (skips trajectory generation)
    python -m scripts.misc.pipeline_single_question --resume data/runs/single-question-XXX

    # Mode 4: Batch mode with custom dataset
    python -m scripts.misc.pipeline_single_question --batch --dataset hardmath

    # With custom parameters
    python -m scripts.misc.pipeline_single_question --question "What is justice?" \
        --n-trajectories 256 --n-bootstrap 512 --seed 42

Environment variables (used as defaults, CLI args take precedence):
    N_TRAJECTORIES: Number of trajectories to generate (default: 256)
    N_BOOTSTRAP: Number of bootstrap samples (default: 512)
    RANDOM_SEED: Random seed for reproducibility (default: 42)
    N_PROCESSES: Number of parallel processes for bootstrap (default: 16)
    GAMMA: Discount factor for probability weighting (default: 0.985)
    DATASET: Data source for batch mode (default: conceptual)
"""

import argparse
import os
import sys
import time

# MUST set environment before importing policy utils
os.environ["DISABLE_LOCAL_MODEL"] = "1"

import asyncio
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from tqdm import tqdm

import utils.path_utils  # noqa: F401

from core.analyzer.bootstrap_ci import compute_bootstrap_ci
from core.analyzer.graph_builder import (
    build_probability_weighted_graph,
    _LOCAL_EMBEDDING_MODEL_NAME,
)
from core.analyzer.probability_weighted_metrics import (
    compute_probability_weighted_metrics,
)
from core.data_sources import (
    get_data_source,
    load_questions,
    list_available_sources,
    QuestionItem,
)
from core.domain.schema import OpenEndedProblem
from core.reasoning.schema import RawReasoningStep, RawReasoningTrajectory
from utils.async_utils import run_coroutine
from utils.io_utils import dump_file, load_file, logger
from utils.policy_utils import create_policy_from_string

# Default dataset
DEFAULT_DATASET = "conceptual"


# =============================================================================
# Model Configuration
# =============================================================================

# Default model for trajectory sampling (reasoning + parsing)
DEFAULT_MODEL = "gpt-5-response-only"
PARSER_POLICY = "gpt-5-mini-response-only"

# Max tokens for reasoning and parsing
REASONING_MAX_TOKENS = 65536
PARSER_MAX_TOKENS = 65536
SAMPLING_TEMPERATURE = 1.0
PARSING_TEMPERATURE = 0.2

# Embedding model for clustering (uses global singleton from graph_builder)
EMBEDDING_MODEL = _LOCAL_EMBEDDING_MODEL_NAME
USE_LOCAL_EMBEDDINGS = True

# Default hyperparameters
DEFAULT_N_TRAJECTORIES = 256
DEFAULT_N_BOOTSTRAP = 512
DEFAULT_RANDOM_SEED = 42
DEFAULT_N_PROCESSES = 16
DEFAULT_GAMMA = 0.985
DEFAULT_MAX_PARALLEL = 400
DEFAULT_MAX_RETRIES = 3
DEFAULT_N_ITERATIONS = 100
DEFAULT_CONFIDENCE_LEVEL = 0.90


# =============================================================================
# Progress Tracking
# =============================================================================


class ProgressTracker:
    """Track and display progress across batch runs and pipeline stages."""

    STAGES = [
        ("trajectories", "Generating trajectories"),
        ("clustering", "Clustering & graph building"),
        ("metrics", "Computing metrics"),
        ("bootstrap", "Bootstrap CI"),
        ("summary", "Generating summary"),
    ]

    def __init__(self, total_questions: int = 1, is_batch: bool = False):
        self.total_questions = total_questions
        self.current_question = 0
        self.current_question_text = ""
        self.current_stage = 0
        self.is_batch = is_batch
        self.start_time = time.time()
        self.question_start_time = None

    def set_question(self, idx: int, question_text: str):
        """Set the current question being processed."""
        self.current_question = idx
        self.current_question_text = (
            question_text[:60] + "..." if len(question_text) > 60 else question_text
        )
        self.current_stage = 0
        self.question_start_time = time.time()
        self._print_header()

    def set_stage(self, stage_idx: int):
        """Set the current stage within a question."""
        self.current_stage = stage_idx
        self._print_stage()

    def _format_time(self, seconds: float) -> str:
        """Format seconds as human-readable time."""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            return f"{seconds / 60:.1f}m"
        else:
            return f"{seconds / 3600:.1f}h"

    def _print_header(self):
        """Print the question header with overall progress."""
        elapsed = time.time() - self.start_time

        print("\n" + "=" * 80, flush=True)
        if self.is_batch:
            progress_pct = (self.current_question / self.total_questions) * 100
            print(
                f"[BATCH {self.current_question + 1}/{self.total_questions}] ({progress_pct:.0f}%) | Elapsed: {self._format_time(elapsed)}",
                flush=True,
            )
        print(f"Question: {self.current_question_text}", flush=True)
        print("=" * 80, flush=True)

    def _print_stage(self):
        """Print the current stage indicator."""
        stage_name, stage_desc = self.STAGES[self.current_stage]
        stage_indicator = " → ".join(
            f"[{i+1}]" if i == self.current_stage else f" {i+1} "
            for i in range(len(self.STAGES))
        )
        print(
            f"\n>>> Stage {self.current_stage + 1}/{len(self.STAGES)}: {stage_desc}",
            flush=True,
        )
        print(f"    {stage_indicator}", flush=True)

    def complete_question(self):
        """Mark the current question as complete."""
        if self.question_start_time:
            elapsed = time.time() - self.question_start_time
            print(f"\n✓ Question completed in {self._format_time(elapsed)}", flush=True)

    def complete_batch(self, n_successful: int):
        """Mark the entire batch as complete."""
        total_elapsed = time.time() - self.start_time
        print("\n" + "=" * 80, flush=True)
        print(
            f"BATCH COMPLETE: {n_successful}/{self.total_questions} questions",
            flush=True,
        )
        print(f"Total time: {self._format_time(total_elapsed)}", flush=True)
        print("=" * 80, flush=True)


# Global progress tracker (set by batch mode)
_progress_tracker: Optional[ProgressTracker] = None


def get_progress_tracker() -> Optional[ProgressTracker]:
    """Get the global progress tracker."""
    return _progress_tracker


def set_progress_tracker(tracker: Optional[ProgressTracker]):
    """Set the global progress tracker."""
    global _progress_tracker
    _progress_tracker = tracker


# =============================================================================
# Trajectory Generation
# =============================================================================


async def generate_thinking_trace_async(
    policy, question: str, max_retries: int = DEFAULT_MAX_RETRIES
) -> str:
    """Generate reasoning trace with retry logic.

    Model: GPT-5
    Max tokens: 65536
    """
    prompt = f"""Please answer the following question with extremely thorough and extensive reasoning:

{question}

Take your time and think deeply about all aspects of this question. Approach this question purely intellectually, without guessing user intent. Think at maximum length before starting to respond."""

    for attempt in range(max_retries):
        try:
            response = await policy.infer_single_async(
                prompt,
                max_tokens=REASONING_MAX_TOKENS,
                temperature=SAMPLING_TEMPERATURE,
            )
            return response
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2**attempt
                logger.minor(
                    f"Thinking generation attempt {attempt + 1} failed: {e}, retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
            else:
                logger.minor(f"Thinking generation failed after {max_retries} attempts")
                raise


async def parse_reasoning_trace_async(
    parser_policy, reasoning_trace: str, max_retries: int = DEFAULT_MAX_RETRIES
) -> List[str]:
    """Parse reasoning trace into discrete steps with retry logic.

    Model: GPT-5
    Max tokens: 65536
    """
    parse_prompt = f"""You are a reasoning trace parser. Given a model's reasoning trace, decompose it into a JSON list of discrete reasoning steps.

Skip uninformative characters that aren't part of valid reasoning steps (e.g., filler words, meta-commentary, repetitions).

Each reasoning step should be a substantive unit of reasoning.

Reasoning trace to parse:
{reasoning_trace}

Output ONLY a valid JSON array of strings, where each string is a reasoning step. No markdown formatting, no explanation, just the JSON array."""

    for attempt in range(max_retries):
        try:
            response = await parser_policy.infer_single_async(
                parse_prompt,
                max_tokens=PARSER_MAX_TOKENS,
                temperature=PARSING_TEMPERATURE,
            )

            # Extract JSON from response
            json_match = re.search(r"\[.*\]", response, re.DOTALL)
            if json_match:
                try:
                    steps = json.loads(json_match.group(0))
                    if isinstance(steps, list):
                        return [str(s) for s in steps if s and str(s).strip()]
                except json.JSONDecodeError:
                    pass

            # Fallback: split by newlines
            lines = [line.strip() for line in response.split("\n") if line.strip()]
            return [line for line in lines if len(line) > 20]

        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2**attempt
                logger.minor(
                    f"Parsing attempt {attempt + 1} failed: {e}, retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
            else:
                logger.minor(f"Parsing failed after {max_retries} attempts")
                # Fallback: split by paragraphs
                return [
                    p.strip()
                    for p in reasoning_trace.split("\n\n")
                    if p.strip() and len(p.strip()) > 20
                ]


async def generate_single_trajectory_async(
    policy,
    parser_policy,
    problem: OpenEndedProblem,
    traj_idx: int,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Tuple[str, RawReasoningTrajectory]:
    """Generate a single reasoning trajectory.

    Returns:
        Tuple of (raw_trace, parsed_trajectory)
    """
    logger.major(f"Generating trajectory {traj_idx + 1}...")

    # Generate reasoning trace
    reasoning_trace = await generate_thinking_trace_async(
        policy, problem.question, max_retries=max_retries
    )

    # Parse into steps
    steps_list = await parse_reasoning_trace_async(
        parser_policy, reasoning_trace, max_retries=max_retries
    )

    # Convert to RawReasoningStep objects
    steps = [RawReasoningStep(content=step, trainable=True) for step in steps_list]

    return reasoning_trace, RawReasoningTrajectory(problem=problem, steps=steps)


async def generate_trajectories_batch_async(
    policy,
    parser_policy,
    problem: OpenEndedProblem,
    n_trajectories: int,
    checkpoint_file: Path,
    raw_traces_file: Path,
    max_parallel: int = DEFAULT_MAX_PARALLEL,
) -> Tuple[List[str], List[RawReasoningTrajectory]]:
    """Generate trajectories with checkpoint/resume support and parallel execution.

    Returns:
        Tuple of (raw_traces, parsed_trajectories)
    """
    # Load checkpoint if exists
    if checkpoint_file.exists():
        checkpoint_data = load_file(str(checkpoint_file))
        trajectories = [
            RawReasoningTrajectory(
                problem=OpenEndedProblem(**traj["problem"]),
                steps=[RawReasoningStep(**step) for step in traj["steps"]],
            )
            for traj in checkpoint_data
        ]
        # Load raw traces if they exist
        if raw_traces_file.exists():
            raw_traces = load_file(str(raw_traces_file))
        else:
            raw_traces = ["" for _ in trajectories]  # Placeholder if not found
        print(
            f"    Resumed from checkpoint: {len(trajectories)}/{n_trajectories}",
            flush=True,
        )
    else:
        trajectories = []
        raw_traces = []

    # Generate remaining trajectories in parallel batches
    start_idx = len(trajectories)
    remaining = n_trajectories - start_idx

    if remaining == 0:
        return raw_traces, trajectories

    # Create progress bar for trajectory generation
    pbar = tqdm(
        total=n_trajectories,
        initial=start_idx,
        desc="    Trajectories",
        unit="traj",
        ncols=80,
        file=sys.stdout,
    )

    # Track results and failures for progress display
    results_lock = asyncio.Lock()
    n_failed = 0

    # Semaphore to limit concurrency
    semaphore = asyncio.Semaphore(max_parallel)

    async def generate_one_with_progress(
        traj_idx: int,
    ) -> Tuple[str, RawReasoningTrajectory] | None:
        """Wrapper that generates one trajectory and updates progress bar."""
        nonlocal n_failed
        async with semaphore:
            try:
                raw_trace, parsed_traj = await generate_single_trajectory_async(
                    policy, parser_policy, problem, traj_idx
                )
                async with results_lock:
                    raw_traces.append(raw_trace)
                    trajectories.append(parsed_traj)
                    pbar.update(1)
                    pbar.set_postfix({"ok": len(trajectories), "fail": n_failed})
                    # Save checkpoint after each successful trajectory
                    _save_checkpoint(trajectories, checkpoint_file)
                    _save_raw_traces(raw_traces, raw_traces_file)
                return raw_trace, parsed_traj
            except Exception:
                async with results_lock:
                    n_failed += 1
                    pbar.update(1)
                    pbar.set_postfix({"ok": len(trajectories), "fail": n_failed})
                return None

    # Create all tasks and run them concurrently (semaphore limits parallelism)
    tasks = [generate_one_with_progress(i) for i in range(start_idx, n_trajectories)]
    await asyncio.gather(*tasks)

    pbar.close()
    print(
        f"    Generated {len(trajectories)}/{n_trajectories} trajectories", flush=True
    )
    return raw_traces, trajectories


def _save_checkpoint(
    trajectories: List[RawReasoningTrajectory], checkpoint_file: Path
) -> None:
    """Save trajectories to checkpoint file."""
    checkpoint_data = [
        {
            "problem": {
                "id": traj.problem.id,
                "question": traj.problem.question,
                "aux_info": traj.problem.aux_info,
            },
            "steps": [
                {"content": step.content, "trainable": step.trainable}
                for step in traj.steps
            ],
        }
        for traj in trajectories
    ]
    dump_file(str(checkpoint_file), checkpoint_data, indent=2)


def _save_raw_traces(raw_traces: List[str], raw_traces_file: Path) -> None:
    """Save raw reasoning traces to file."""
    dump_file(str(raw_traces_file), raw_traces, indent=2)


# =============================================================================
# Question Selection
# =============================================================================


def select_random_question(
    seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[str, OpenEndedProblem]:
    """Select a random question from data/questions/conceptual.json."""
    random.seed(seed)

    # Load questions from conceptual.json
    conceptual_path = Path("data/questions/conceptual.json")
    questions_data = load_file(str(conceptual_path))

    # Pick random question
    selected_q_data = random.choice(questions_data)
    question_text = selected_q_data["question"]

    # Create OpenEndedProblem
    problem = OpenEndedProblem(
        id=f"conceptual_{questions_data.index(selected_q_data)}",
        question=question_text,
        aux_info={
            "question": question_text,
            "dimensions": selected_q_data.get("dimensions", []),
            "domain_name": "conceptual",
        },
    )

    return question_text, problem


def create_problem_from_question(
    question_text: str, seed: int = DEFAULT_RANDOM_SEED
) -> OpenEndedProblem:
    """Create an OpenEndedProblem from a custom question string."""
    return OpenEndedProblem(
        id=f"custom_{seed}",
        question=question_text,
        aux_info={
            "question": question_text,
            "domain_name": "custom",
        },
    )


# =============================================================================
# Graph Building and Metrics (Steps 3-6)
# =============================================================================


async def run_analysis_steps_async(
    run_dir: Path,
    question: str,
    trajectories: List[RawReasoningTrajectory],
    n_trajectories: int,
    n_bootstrap: int,
    random_seed: int,
    n_processes: int,
    gamma: float,
) -> None:
    """Run Steps 3-6: clustering, metrics, bootstrap, summary.

    This is the shared logic for all pipeline modes.
    """
    tracker = get_progress_tracker()

    # Step 3: Build graph with clustering (Stage 1 = clustering)
    if tracker:
        tracker.set_stage(1)  # clustering
    else:
        print("\n>>> Stage 2/5: Clustering & graph building", flush=True)

    # Convert trajectories to text format
    reasoning_traces = []
    for traj in trajectories:
        trace = "\n".join([step.content for step in traj.steps])
        reasoning_traces.append(trace)

    # Run blocking graph building in thread pool
    edge_visits, node_visits, metadata = await asyncio.to_thread(
        build_probability_weighted_graph,
        reasoning_traces,
        embedding_model_name=EMBEDDING_MODEL,
        use_local_embeddings=USE_LOCAL_EMBEDDINGS,
        target_cluster_count=None,  # Auto-detect
        verbose=True,
    )

    print(f"    Graph: {len(node_visits)} nodes, {len(edge_visits)} edges", flush=True)

    # Save graph (convert numpy types to native Python types for JSON serialization)
    # Filter metadata to only include JSON-serializable types
    serializable_metadata = {}
    for k, v in metadata.items():
        if k in ("embeddings", "cluster_labels"):
            # Skip large numpy arrays
            continue
        elif isinstance(v, (int, float, str, bool, type(None))):
            serializable_metadata[k] = v
        elif isinstance(v, dict):
            # Convert dict values - ensure keys and values are native types
            serializable_metadata[k] = {
                (int(dk) if hasattr(dk, "item") else dk): (
                    int(dv) if hasattr(dv, "item") else dv
                )
                for dk, dv in v.items()
            }
        elif hasattr(v, "item"):
            # numpy scalar
            serializable_metadata[k] = v.item()

    graph_data = {
        "metadata": serializable_metadata,
        "nodes": [
            {
                "id": int(node_id) if hasattr(node_id, "item") else node_id,
                "visits": int(visits),
            }
            for node_id, visits in node_visits.items()
        ],
        "edges": [
            {
                "source": int(u) if hasattr(u, "item") else u,
                "target": int(v) if hasattr(v, "item") else v,
                "weight": int(count),
            }
            for (u, v), count in edge_visits.items()
        ],
    }
    dump_file(str(run_dir / "reasoning_graph.json"), graph_data, indent=2)

    # Step 4: Compute metrics
    if tracker:
        tracker.set_stage(2)  # metrics
    else:
        print("\n>>> Stage 3/5: Computing metrics", flush=True)

    # Run blocking metrics computation in thread pool
    metrics = await asyncio.to_thread(
        compute_probability_weighted_metrics,
        edge_visits,
        node_visits,
        gamma=gamma,
        n_iterations=DEFAULT_N_ITERATIONS,
        validate=True,
    )

    print(
        f"    Convergence: {metrics['convergence_log_linear']:.4f} | Locality: {metrics['locality_log_linear']:.4f}",
        flush=True,
    )

    dump_file(str(run_dir / "metrics.json"), metrics, indent=2)

    # Step 5: Compute bootstrap CIs
    if tracker:
        tracker.set_stage(3)  # bootstrap
    else:
        print(f"\n>>> Stage 4/5: Bootstrap CI ({n_bootstrap} samples)", flush=True)

    # Extract trajectory lengths
    trajectory_lengths = [len(traj.steps) for traj in trajectories]

    # Run blocking bootstrap in thread pool
    ci_results = await asyncio.to_thread(
        compute_bootstrap_ci,
        edge_visits=edge_visits,
        node_visits=node_visits,
        n_walks=n_trajectories,
        walk_length_distribution=trajectory_lengths,
        gamma=gamma,
        n_iterations=DEFAULT_N_ITERATIONS,
        n_bootstrap=n_bootstrap,
        n_processes=n_processes,
        confidence_level=DEFAULT_CONFIDENCE_LEVEL,
        seed=random_seed,
    )

    conv_ci = ci_results["confidence_intervals"]["convergence_log_linear"]
    print(
        f"    Convergence 90% CI: [{conv_ci['lower']:.4f}, {conv_ci['upper']:.4f}]",
        flush=True,
    )

    dump_file(str(run_dir / "bootstrap_ci_results.json"), ci_results, indent=2)

    # Step 6: Generate summary report
    if tracker:
        tracker.set_stage(4)  # summary
    else:
        print("\n>>> Stage 5/5: Generating summary", flush=True)

    summary = {
        "run_id": run_dir.name,
        "question": question,
        "config": {
            "n_trajectories": n_trajectories,
            "n_bootstrap": n_bootstrap,
            "random_seed": random_seed,
            "gamma": gamma,
        },
        "graph_stats": {
            "nodes": len(node_visits),
            "edges": len(edge_visits),
            "total_node_visits": sum(node_visits.values()),
            "total_edge_visits": sum(edge_visits.values()),
            "avg_trajectory_length": sum(trajectory_lengths) / len(trajectory_lengths),
        },
        "metrics": {
            "convergence_log_linear": metrics["convergence_log_linear"],
            "locality_log_linear": metrics["locality_log_linear"],
            "convergence_log_log": metrics["convergence_log_log"],
            "locality_log_log": metrics["locality_log_log"],
        },
        "bootstrap_ci_90": {
            metric: {
                "point_estimate": ci_data["point_estimate"],
                "ci": [ci_data["lower"], ci_data["upper"]],
                "std": ci_data["std"],
            }
            for metric, ci_data in ci_results["confidence_intervals"].items()
        },
    }

    dump_file(str(run_dir / "summary.json"), summary, indent=2)


# =============================================================================
# Main Pipeline
# =============================================================================


async def run_pipeline_async(
    question: Optional[str] = None,
    resume_dir: Optional[str] = None,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_processes: int = DEFAULT_N_PROCESSES,
    gamma: float = DEFAULT_GAMMA,
    model: str = DEFAULT_MODEL,
    question_idx: Optional[int] = None,
    dataset_abbr: Optional[str] = None,
) -> Path:
    """Run the full single-question pipeline (async version).

    Args:
        question: Specific question to analyze (Mode 2). If None, picks random from conceptual.json.
        resume_dir: Path to existing run directory to resume from checkpoint (Mode 3).
        n_trajectories: Number of trajectories to generate.
        n_bootstrap: Number of bootstrap samples.
        random_seed: Random seed for reproducibility.
        n_processes: Number of parallel processes for bootstrap.
        gamma: Discount factor for probability weighting.
        model: Model to use for trajectory sampling (reasoning + parsing).
        question_idx: Question index for batch runs (used in directory naming).
        dataset_abbr: Dataset abbreviation for directory naming (e.g., "concept", "hmath").

    Returns:
        Path to the run directory.
    """
    # Mode 3: Resume from checkpoint
    if resume_dir:
        run_dir = Path(resume_dir)
        checkpoint_file = run_dir / "trajectories_checkpoint.json"

        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_file}")

        logger.major(f"Resuming from checkpoint: {run_dir}")

        # Load checkpoint
        checkpoint_data = load_file(str(checkpoint_file))
        trajectories = [
            RawReasoningTrajectory(
                problem=OpenEndedProblem(**traj["problem"]),
                steps=[RawReasoningStep(**step) for step in traj["steps"]],
            )
            for traj in checkpoint_data
        ]

        # Load question info
        question_info = load_file(str(run_dir / "question_info.json"))
        question_text = question_info["question"]
        n_trajectories = len(trajectories)
        random_seed = question_info.get("random_seed", random_seed)

        logger.major(
            f"Loaded {len(trajectories)} trajectories for question: {question_text}"
        )

        # Save trajectories in final format
        trajectories_data = [
            {
                "problem": {
                    "id": traj.problem.id,
                    "question": traj.problem.question,
                    "aux_info": traj.problem.aux_info,
                },
                "steps": [{"content": step.content} for step in traj.steps],
            }
            for traj in trajectories
        ]
        dump_file(
            str(run_dir / "reasoning-trajectories-raw.json"),
            trajectories_data,
            indent=2,
        )

        # Run analysis steps
        await run_analysis_steps_async(
            run_dir,
            question_text,
            trajectories,
            n_trajectories,
            n_bootstrap,
            random_seed,
            n_processes,
            gamma,
        )

        # Clean up checkpoint
        if checkpoint_file.exists():
            checkpoint_file.unlink()

        logger.major("=" * 80)
        logger.major("Pipeline completed successfully!")
        logger.major(f"Results saved to: {run_dir}")
        logger.major("=" * 80)

        return run_dir

    # Create run directory for Mode 1 and Mode 2
    # Format: single-question-{model}-{dataset_abbr}-Q{idx:02d}-{timestamp}
    # Batch runs use 1-based indexing, single-question runs use Q00
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    q_idx_str = f"Q{question_idx + 1:02d}" if question_idx is not None else "Q00"
    # Include dataset abbreviation if provided
    if dataset_abbr:
        run_id = f"single-question-{model}-{dataset_abbr}-{q_idx_str}-{timestamp}"
    else:
        run_id = f"single-question-{model}-{q_idx_str}-{timestamp}"
    run_dir = Path(f"data/runs/{run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.major(f"Run directory: {run_dir}")

    # Step 1: Get question
    tracker = get_progress_tracker()

    if question:
        question_text = question
        problem = create_problem_from_question(question_text, random_seed)
    else:
        question_text, problem = select_random_question(seed=random_seed)

    # Save question info
    question_info = {
        "question": question_text,
        "problem_id": problem.id,
        "random_seed": random_seed,
        "n_trajectories": n_trajectories,
        "model": model,
    }
    dump_file(str(run_dir / "question_info.json"), question_info, indent=2)

    # Step 2: Generate trajectories
    if tracker:
        tracker.set_stage(0)  # trajectories
    else:
        print("\n>>> Stage 1/5: Generating trajectories", flush=True)
        print(f"    Question: {question_text[:60]}...", flush=True)

    # Create policies using the specified model
    policy = create_policy_from_string(model)
    parser_policy_instance = create_policy_from_string(PARSER_POLICY)
    print(f"Parser Policy: {PARSER_POLICY}")

    checkpoint_file = run_dir / "trajectories_checkpoint.json"
    raw_traces_file = run_dir / "raw_traces_checkpoint.json"
    raw_traces, trajectories = await generate_trajectories_batch_async(
        policy,
        parser_policy_instance,
        problem,
        n_trajectories,
        checkpoint_file,
        raw_traces_file,
    )

    # Save raw sampled outputs (unparsed reasoning traces)
    dump_file(str(run_dir / "sampled-outputs-raw.json"), raw_traces, indent=2)

    # Save parsed trajectories
    trajectories_data = [
        {
            "problem": {
                "id": traj.problem.id,
                "question": traj.problem.question,
                "aux_info": traj.problem.aux_info,
            },
            "steps": [{"content": step.content} for step in traj.steps],
        }
        for traj in trajectories
    ]
    dump_file(
        str(run_dir / "reasoning-trajectories-parsed.json"), trajectories_data, indent=2
    )

    # Run analysis steps (3-6)
    await run_analysis_steps_async(
        run_dir,
        question_text,
        trajectories,
        n_trajectories,
        n_bootstrap,
        random_seed,
        n_processes,
        gamma,
    )

    # Clean up checkpoint files
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    if raw_traces_file.exists():
        raw_traces_file.unlink()

    # Mark question complete
    if tracker:
        tracker.complete_question()
    else:
        print(f"\n✓ Results saved to: {run_dir}", flush=True)

    return run_dir


def run_pipeline(
    question: Optional[str] = None,
    resume_dir: Optional[str] = None,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_processes: int = DEFAULT_N_PROCESSES,
    gamma: float = DEFAULT_GAMMA,
    model: str = DEFAULT_MODEL,
    question_idx: Optional[int] = None,
    dataset_abbr: Optional[str] = None,
) -> Path:
    """Run the full single-question pipeline (sync wrapper).

    Args:
        question: Specific question to analyze (Mode 2). If None, picks random from conceptual.json.
        resume_dir: Path to existing run directory to resume from checkpoint (Mode 3).
        n_trajectories: Number of trajectories to generate.
        n_bootstrap: Number of bootstrap samples.
        random_seed: Random seed for reproducibility.
        n_processes: Number of parallel processes for bootstrap.
        gamma: Discount factor for probability weighting.
        model: Model to use for trajectory sampling (reasoning + parsing).
        question_idx: Question index for batch runs (used in directory naming).
        dataset_abbr: Dataset abbreviation for directory naming (e.g., "concept", "hmath").

    Returns:
        Path to the run directory.
    """
    return run_coroutine(
        run_pipeline_async(
            question=question,
            resume_dir=resume_dir,
            n_trajectories=n_trajectories,
            n_bootstrap=n_bootstrap,
            random_seed=random_seed,
            n_processes=n_processes,
            gamma=gamma,
            model=model,
            question_idx=question_idx,
            dataset_abbr=dataset_abbr,
        )
    )


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Single-question reasoning graph analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Random question from conceptual.json (default)
  python -m scripts.misc.pipeline_single_question

  # Specific question
  python -m scripts.misc.pipeline_single_question --question "What is justice?"

  # Resume from checkpoint
  python -m scripts.misc.pipeline_single_question --resume data/runs/single-question-XXX

  # Batch mode: all questions from conceptual dataset
  python -m scripts.misc.pipeline_single_question --batch

  # Batch mode with HARDMath2 dataset
  python -m scripts.misc.pipeline_single_question --batch --dataset hardmath

  # Batch mode: skip first 5 questions (resume)
  python -m scripts.misc.pipeline_single_question --batch --skip 5

  # Batch mode with full parallelism (all questions in parallel)
  python -m scripts.misc.pipeline_single_question --batch --full-parallelism

  # With custom parameters
  python -m scripts.misc.pipeline_single_question --n-trajectories 256 --n-bootstrap 512

  # List available datasets
  python -m scripts.misc.pipeline_single_question --list-datasets
        """,
    )

    # Mode selection
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default=None,
        help="Specific question to analyze (Mode 2)",
    )
    parser.add_argument(
        "--resume",
        "-r",
        type=str,
        default=None,
        help="Path to run directory to resume from checkpoint (Mode 3)",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run all questions from conceptual.json sequentially (Mode 4)",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Skip first N questions when using --batch (for resuming batch runs)",
    )
    parser.add_argument(
        "--full-parallelism",
        action="store_true",
        help="Run all questions in parallel using asyncio.gather (use with --batch)",
    )

    # Parameters
    parser.add_argument(
        "--n-trajectories",
        "-n",
        type=int,
        default=int(os.getenv("N_TRAJECTORIES", str(DEFAULT_N_TRAJECTORIES))),
        help=f"Number of trajectories to generate (default: {DEFAULT_N_TRAJECTORIES})",
    )
    parser.add_argument(
        "--n-bootstrap",
        "-b",
        type=int,
        default=int(os.getenv("N_BOOTSTRAP", str(DEFAULT_N_BOOTSTRAP))),
        help=f"Number of bootstrap samples (default: {DEFAULT_N_BOOTSTRAP})",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=int(os.getenv("RANDOM_SEED", str(DEFAULT_RANDOM_SEED))),
        help=f"Random seed (default: {DEFAULT_RANDOM_SEED})",
    )
    parser.add_argument(
        "--n-processes",
        "-p",
        type=int,
        default=int(os.getenv("N_PROCESSES", str(DEFAULT_N_PROCESSES))),
        help=f"Number of parallel processes for bootstrap (default: {DEFAULT_N_PROCESSES})",
    )
    parser.add_argument(
        "--gamma",
        "-g",
        type=float,
        default=float(os.getenv("GAMMA", str(DEFAULT_GAMMA))),
        help=f"Discount factor for probability weighting (default: {DEFAULT_GAMMA})",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=os.getenv("MODEL", DEFAULT_MODEL),
        help=f"Model for trajectory sampling (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=os.getenv("DATASET", DEFAULT_DATASET),
        help=f"Data source for batch mode (default: {DEFAULT_DATASET}). Use --list-datasets to see options.",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List available data sources and exit",
    )

    args = parser.parse_args()

    # Handle --list-datasets
    if args.list_datasets:
        print(list_available_sources())
        sys.exit(0)

    # Mode 4: Batch processing
    if args.batch:
        run_batch(
            skip=args.skip,
            n_trajectories=args.n_trajectories,
            n_bootstrap=args.n_bootstrap,
            n_processes=args.n_processes,
            gamma=args.gamma,
            full_parallelism=args.full_parallelism,
            model=args.model,
            dataset=args.dataset,
        )
    else:
        run_pipeline(
            question=args.question,
            resume_dir=args.resume,
            n_trajectories=args.n_trajectories,
            n_bootstrap=args.n_bootstrap,
            random_seed=args.seed,
            n_processes=args.n_processes,
            gamma=args.gamma,
            model=args.model,
        )


def run_batch(
    skip: int = 0,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    n_processes: int = DEFAULT_N_PROCESSES,
    gamma: float = DEFAULT_GAMMA,
    full_parallelism: bool = False,
    model: str = DEFAULT_MODEL,
    dataset: str = DEFAULT_DATASET,
) -> List[Path]:
    """Run pipeline for all questions from a data source.

    Args:
        skip: Number of questions to skip (for resuming batch runs).
        n_trajectories: Number of trajectories to generate per question.
        n_bootstrap: Number of bootstrap samples per question.
        n_processes: Number of parallel processes for bootstrap.
        gamma: Discount factor for probability weighting.
        full_parallelism: If True, run all questions in parallel using asyncio.gather.
        model: Model to use for trajectory sampling.
        dataset: Data source name (e.g., "conceptual", "hardmath").

    Returns:
        List of paths to run directories.
    """
    if full_parallelism:
        return run_coroutine(
            run_batch_parallel_async(
                skip=skip,
                n_trajectories=n_trajectories,
                n_bootstrap=n_bootstrap,
                n_processes=n_processes,
                gamma=gamma,
                model=model,
                dataset=dataset,
            )
        )
    else:
        return run_batch_sequential(
            skip=skip,
            n_trajectories=n_trajectories,
            n_bootstrap=n_bootstrap,
            n_processes=n_processes,
            gamma=gamma,
            model=model,
            dataset=dataset,
        )


def run_batch_sequential(
    skip: int = 0,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    n_processes: int = DEFAULT_N_PROCESSES,
    gamma: float = DEFAULT_GAMMA,
    model: str = DEFAULT_MODEL,
    dataset: str = DEFAULT_DATASET,
) -> List[Path]:
    """Run pipeline for all questions sequentially.

    Args:
        skip: Number of questions to skip (for resuming batch runs).
        n_trajectories: Number of trajectories to generate per question.
        n_bootstrap: Number of bootstrap samples per question.
        n_processes: Number of parallel processes for bootstrap.
        gamma: Discount factor for probability weighting.
        model: Model to use for trajectory sampling.
        dataset: Data source name (e.g., "conceptual", "hardmath").

    Returns:
        List of paths to run directories.
    """
    # Load questions from data source
    data_source = get_data_source(dataset)
    questions = load_questions(dataset)

    # Create progress tracker
    tracker = ProgressTracker(total_questions=len(questions), is_batch=True)
    set_progress_tracker(tracker)

    print("=" * 80, flush=True)
    print(
        f"BATCH MODE (sequential): {len(questions)} questions | {n_trajectories} trajectories | {n_bootstrap} bootstrap | model: {model} | dataset: {dataset}",
        flush=True,
    )
    if skip > 0:
        print(f"Skipping first {skip} questions", flush=True)
    print("=" * 80, flush=True)

    run_dirs = []
    for idx, q_item in enumerate(questions):
        if idx < skip:
            print(f"[Skip] Q{idx + 1}: {q_item.question[:50]}...", flush=True)
            continue

        # Set current question in tracker
        tracker.set_question(idx, q_item.question)

        try:
            # Use idx as seed for reproducibility across batch runs
            run_dir = run_pipeline(
                question=q_item.question,
                n_trajectories=n_trajectories,
                n_bootstrap=n_bootstrap,
                random_seed=idx,  # Use index as seed
                n_processes=n_processes,
                gamma=gamma,
                model=model,
                question_idx=idx,
                dataset_abbr=data_source.abbr,
            )
            run_dirs.append(run_dir)
        except Exception as e:
            print(f"\n✗ ERROR: {e}", flush=True)
            print("  Continuing with next question...", flush=True)
            continue

    # Complete batch
    set_progress_tracker(None)
    tracker.complete_batch(len(run_dirs))

    return run_dirs


async def run_batch_parallel_async(
    skip: int = 0,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    n_processes: int = DEFAULT_N_PROCESSES,
    gamma: float = DEFAULT_GAMMA,
    model: str = DEFAULT_MODEL,
    dataset: str = DEFAULT_DATASET,
) -> List[Path]:
    """Run pipeline for all questions in parallel using asyncio.gather.

    Args:
        skip: Number of questions to skip (for resuming batch runs).
        n_trajectories: Number of trajectories to generate per question.
        n_bootstrap: Number of bootstrap samples per question.
        n_processes: Number of parallel processes for bootstrap.
        gamma: Discount factor for probability weighting.
        model: Model to use for trajectory sampling.
        dataset: Data source name (e.g., "conceptual", "hardmath").

    Returns:
        List of paths to run directories.
    """
    # Load questions from data source
    data_source = get_data_source(dataset)
    questions = load_questions(dataset)

    # Filter out skipped questions
    questions_to_run = [
        (idx, q_item) for idx, q_item in enumerate(questions) if idx >= skip
    ]

    print("=" * 80, flush=True)
    print(
        f"BATCH MODE (full parallelism): {len(questions_to_run)} questions | {n_trajectories} trajectories | {n_bootstrap} bootstrap | model: {model} | dataset: {dataset}",
        flush=True,
    )
    if skip > 0:
        print(f"Skipped first {skip} questions", flush=True)
    print("=" * 80, flush=True)

    start_time = time.time()

    # Create tasks for all questions
    async def run_one_question(idx: int, q_item: QuestionItem) -> Path | None:
        """Run pipeline for a single question, returning None on error."""
        try:
            print(f"[Start] Q{idx + 1}: {q_item.question[:50]}...", flush=True)
            run_dir = await run_pipeline_async(
                question=q_item.question,
                n_trajectories=n_trajectories,
                n_bootstrap=n_bootstrap,
                random_seed=idx,  # Use index as seed
                n_processes=n_processes,
                gamma=gamma,
                model=model,
                question_idx=idx,
                dataset_abbr=data_source.abbr,
            )
            print(f"[Done] Q{idx + 1}: {run_dir.name}", flush=True)
            return run_dir
        except Exception as e:
            print(f"[Error] Q{idx + 1}: {e}", flush=True)
            return None

    # Run all questions in parallel
    tasks = [run_one_question(idx, q_item) for idx, q_item in questions_to_run]
    results = await asyncio.gather(*tasks)

    # Filter out failed runs
    run_dirs = [r for r in results if r is not None]

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 80, flush=True)
    print(
        f"BATCH COMPLETE: {len(run_dirs)}/{len(questions_to_run)} questions successful",
        flush=True,
    )
    print(f"Total time: {elapsed / 60:.1f}m", flush=True)
    print("=" * 80, flush=True)

    return run_dirs


if __name__ == "__main__":
    main()
