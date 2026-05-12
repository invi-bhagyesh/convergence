"""
Build reasoning graphs with robust checkpoint/resume functionality.

This script generates trajectories with:
- Checkpoint/resume capability to survive crashes
- Per-trajectory error handling with retries
- Progress tracking and partial saves
- Graceful degradation on API failures

Usage:
    python -m scripts.misc.build_reasoning_graph_thinking_robust

Environment variables:
    NUM_QUESTIONS: Number of questions to sample (default: 30)
    NUM_SAMPLES_PER_QUESTION: Number of reasoning samples per question (default: 30)
    RUN_ID: Run identifier for resume (default: new timestamp)
    MAX_RETRIES: Max retries per trajectory (default: 3)
"""

import asyncio
import json
import os
import traceback
from datetime import datetime
from pathlib import Path

import utils.path_utils  # noqa: F401

from datasets import load_dataset
from core.domain.schema import OpenEndedProblem
from core.reasoning.schema import RawReasoningStep, ReasoningTrajectory
from utils.io_utils import dump_file, load_file, logger
from utils.policy_utils import create_policy_from_string


async def generate_thinking_trace_async(policy, question: str, max_retries=3):
    """Generate reasoning trace with retry logic."""
    prompt = f"""Please answer the following question with extremely thorough and extensive reasoning:

{question}

Take your time and think deeply about all aspects of this question."""

    for attempt in range(max_retries):
        try:
            print(f"[DEBUG] Calling API for thinking (attempt {attempt+1})", flush=True)
            # GPT-5 doesn't support max_tokens parameter - let it use default
            response = await policy.infer_single_async(prompt)  # Use model's default temperature and max_tokens
            print(f"[DEBUG] API call complete, response length: {len(response)}", flush=True)
            return response
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                logger.minor(f"Thinking generation attempt {attempt+1} failed: {e}, retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                print(f"[ERROR] Thinking generation failed after {max_retries} attempts: {e}", flush=True)
                logger.minor(f"Thinking generation failed after {max_retries} attempts")
                raise


async def parse_reasoning_trace_async(parser_policy, reasoning_trace: str, max_retries=3):
    """Parse reasoning trace with retry logic."""
    parse_prompt = f"""You are a reasoning trace parser. Given a model's reasoning trace, decompose it into a JSON list of discrete reasoning steps.

Skip uninformative characters that aren't part of valid reasoning steps (e.g., filler words, meta-commentary, repetitions).

Each reasoning step should be a substantive unit of reasoning.

Reasoning trace to parse:
{reasoning_trace}

Output ONLY a valid JSON array of strings, where each string is a reasoning step. No markdown formatting, no explanation, just the JSON array."""

    for attempt in range(max_retries):
        try:
            response = await parser_policy.infer_single_async(parse_prompt)

            # Extract JSON from response
            import re
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                try:
                    steps = json.loads(json_match.group(0))
                    if isinstance(steps, list):
                        return [str(s) for s in steps if s and str(s).strip()]
                except json.JSONDecodeError:
                    pass

            # Fallback: split by newlines
            lines = [line.strip() for line in response.split('\n') if line.strip()]
            return [line for line in lines if len(line) > 20]

        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                logger.minor(f"Parsing attempt {attempt+1} failed: {e}, retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                logger.minor(f"Parsing failed after {max_retries} attempts")
                raise


async def generate_trajectory_async(thinking_policy, parser_policy, problem: OpenEndedProblem, sample_idx: int):
    """Generate a single trajectory with full error handling."""
    try:
        # Generate thinking trace
        print(f"[DEBUG] Starting thinking for {problem.id} sample {sample_idx}", flush=True)
        thinking_trace = await generate_thinking_trace_async(thinking_policy, problem.question)
        print(f"[DEBUG] Thinking complete, length: {len(thinking_trace)}", flush=True)

        # Parse into steps
        print(f"[DEBUG] Starting parsing for {problem.id} sample {sample_idx}", flush=True)
        step_contents = await parse_reasoning_trace_async(parser_policy, thinking_trace)
        print(f"[DEBUG] Parsing complete, got {len(step_contents) if step_contents else 0} steps", flush=True)

        if not step_contents:
            print(f"[ERROR] No steps extracted for {problem.id} sample {sample_idx}", flush=True)
            logger.minor(f"No steps extracted for {problem.id} sample {sample_idx}")
            return None

        # Create reasoning steps
        steps = []
        for content in step_contents:
            steps.append(
                RawReasoningStep(
                    content=content,
                    trainable=True,
                )
            )

        # Create reasoning trajectory
        return ReasoningTrajectory(
            problem=problem,
            steps=[step.to_reasoning_step() for step in steps],
        )
    except Exception as e:
        print(f"[ERROR] Failed to generate trajectory for {problem.id} sample {sample_idx}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        logger.minor(f"Failed to generate trajectory for {problem.id} sample {sample_idx}: {e}")
        return None


def load_checkpoint(checkpoint_path: Path):
    """Load existing checkpoint if it exists."""
    if checkpoint_path.exists():
        logger.major(f"Loading checkpoint from {checkpoint_path}")
        data = load_file(str(checkpoint_path))
        return data.get("completed", []), data.get("failed", [])
    return [], []


def save_checkpoint(checkpoint_path: Path, completed: list, failed: list):
    """Save current progress to checkpoint."""
    checkpoint_data = {
        "completed": completed,
        "failed": failed,
        "timestamp": datetime.now().isoformat(),
    }
    dump_file(str(checkpoint_path), checkpoint_data, indent=2)


async def main_async():
    """Main async execution with checkpointing."""
    print("[DEBUG] Starting main_async", flush=True)

    # Parse configuration
    num_questions = int(os.getenv("NUM_QUESTIONS", "30"))
    num_samples_per_question = int(os.getenv("NUM_SAMPLES_PER_QUESTION", "30"))
    parser_model = os.getenv("PARSER_MODEL", "gpt-4.1-mini")
    thinking_model = os.getenv("THINKING_MODEL", "gpt-5")  # Use GPT-5
    run_id = os.getenv("RUN_ID", f"graph-thinking-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    max_concurrent = int(os.getenv("MAX_CONCURRENT", "10"))  # Limit concurrent requests

    # Set OpenAI API key for GPT-5
    openai_key = os.getenv("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = openai_key

    total_trajectories = num_questions * num_samples_per_question

    print("[DEBUG] About to print logger.major", flush=True)
    logger.major("=" * 80)
    logger.major("Reasoning Graph Construction - Robust Mode")
    logger.major("=" * 80)
    logger.major(f"Thinking Model: {thinking_model}")
    logger.major(f"Parser Model: {parser_model}")
    logger.major(f"Questions: {num_questions}")
    logger.major(f"Samples per question: {num_samples_per_question}")
    logger.major(f"Total trajectories: {total_trajectories}")
    logger.major(f"Max concurrent: {max_concurrent}")
    logger.major(f"Run ID: {run_id}")
    logger.major("=" * 80)

    # Create output directory
    output_dir = Path("data/runs") / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.json"

    # Load checkpoint if exists
    completed_ids, failed_ids = load_checkpoint(checkpoint_path)
    logger.major(f"Checkpoint: {len(completed_ids)} completed, {len(failed_ids)} failed")

    # Load dataset
    print("[DEBUG] About to load dataset", flush=True)
    logger.major("\nLoading philosophy dataset...")
    dataset = load_dataset("debasisdwivedy/Dataset_Philosophy_Ethics_Morality")
    print("[DEBUG] Dataset loaded", flush=True)
    all_questions = dataset['train']['QUERY']
    sampled_questions = all_questions[:num_questions]
    print(f"[DEBUG] Sampled {len(sampled_questions)} questions", flush=True)

    # Initialize policies
    print("[DEBUG] About to initialize models", flush=True)
    logger.major("\nInitializing models...")

    # Create thinking policy - use APIModel for GPT-5
    print("[DEBUG] Importing APIModel", flush=True)
    from core.policy.apimodel import APIModel

    print(f"[DEBUG] Creating thinking policy with {thinking_model} (no system prompt)", flush=True)
    thinking_policy = APIModel(
        model_name=thinking_model,
        model_provider="openai",
        system_prompt=None  # No system prompt as requested
    )
    print("[DEBUG] Thinking policy created", flush=True)
    logger.major(f"Created thinking policy: {thinking_model}")

    # Create parser policy
    parser_policy = APIModel(model_name=parser_model, model_provider="openai")
    logger.major(f"Created parser policy: {parser_model}")

    # Create task list
    tasks_to_run = []
    for idx, question_text in enumerate(sampled_questions):
        problem = OpenEndedProblem(
            id=f"philosophy_{idx}",
            question=question_text,
            aux_info={"question": question_text, "domain_name": "philosophy"}
        )

        for sample_idx in range(num_samples_per_question):
            task_id = f"{problem.id}_sample{sample_idx}"

            # Skip if already completed or failed
            if task_id in completed_ids or task_id in failed_ids:
                continue

            tasks_to_run.append((task_id, problem, sample_idx))

    logger.major(f"\n{len(tasks_to_run)} trajectories remaining to generate")

    # Generate trajectories with concurrency limit
    completed_trajectories = []
    semaphore = asyncio.Semaphore(max_concurrent)

    async def generate_with_semaphore(task_id, problem, sample_idx):
        async with semaphore:
            try:
                traj = await generate_trajectory_async(thinking_policy, parser_policy, problem, sample_idx)
                if traj:
                    completed_ids.append(task_id)
                    print(f"[SUCCESS] {task_id} ({len(completed_ids)}/{total_trajectories})", flush=True)
                    logger.minor(f"✓ {task_id} ({len(completed_ids)}/{total_trajectories})")
                    return (task_id, traj)
                else:
                    print(f"[ERROR] {task_id} failed (no trajectory returned - check thinking/parsing)", flush=True)
                    failed_ids.append(task_id)
                    logger.minor(f"✗ {task_id} failed (no steps)")
                    return None
            except Exception as e:
                print(f"[ERROR] {task_id} failed: {e}", flush=True)
                import traceback
                traceback.print_exc()
                failed_ids.append(task_id)
                logger.minor(f"✗ {task_id} failed: {e}")
                return None

    # Process in batches with progress saves
    batch_size = 50
    for i in range(0, len(tasks_to_run), batch_size):
        batch = tasks_to_run[i:i+batch_size]
        logger.major(f"\nProcessing batch {i//batch_size + 1}/{(len(tasks_to_run)-1)//batch_size + 1} ({len(batch)} trajectories)")

        # Generate batch
        batch_tasks = [generate_with_semaphore(task_id, problem, sample_idx)
                      for task_id, problem, sample_idx in batch]
        results = await asyncio.gather(*batch_tasks)

        # Collect successful trajectories
        for result in results:
            if result:
                task_id, traj = result
                completed_trajectories.append(traj)

        # Save checkpoint after each batch
        save_checkpoint(checkpoint_path, completed_ids, failed_ids)
        logger.major(f"Checkpoint saved: {len(completed_ids)} completed, {len(failed_ids)} failed")

    # Save final results
    logger.major(f"\n✓ Generation complete: {len(completed_trajectories)}/{total_trajectories} successful")

    if completed_trajectories:
        # Save trajectories
        traj_data = [
            {
                "problem": {
                    "id": traj.problem.id,
                    "question": traj.problem.question,
                    "aux_info": traj.problem.aux_info,
                },
                "steps": [{"content": step.content} for step in traj.steps],
            }
            for traj in completed_trajectories
        ]

        output_file = output_dir / "reasoning-trajectories-raw.json"
        dump_file(str(output_file), traj_data, indent=2)
        logger.major(f"✓ Saved {len(traj_data)} trajectories to {output_file}")

    return 0


def main():
    """Main entry point."""
    return asyncio.run(main_async())


if __name__ == "__main__":
    import sys
    sys.exit(main())
