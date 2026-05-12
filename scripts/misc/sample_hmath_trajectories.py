"""
Sample 5 random trajectories from each of the 4 models in the HMath verification dataset.
Shows raw trajectory text (last 2000 chars), ground truth solution, and GPT-5.2 judgment.
"""

import glob
import json
import os
import random

os.environ["HF_DATASETS_OFFLINE"] = "1"

import utils.path_utils  # noqa: E402, F401

from core.data_sources import load_questions  # noqa: E402

# Load ground truth
questions = load_questions("hardmath", max_questions=31)
assert len(questions) == 31, f"Expected 31 questions, got {len(questions)}"

# Model configurations: (model_key_in_judgments, dir_variant, display_name)
MODELS = [
    ("deepseek-r1", "deepseek-r1-reasoning-only", "DeepSeek-R1 (reasoning-only)"),
    ("gpt-5", "gpt-5-response-only", "GPT-5 (response-only)"),
    (
        "kimi-k2-thinking",
        "kimi-k2-thinking-reasoning-only",
        "Kimi-K2-Thinking (reasoning-only)",
    ),
    (
        "qwen-3-235b-a22b-thinking",
        "qwen-3-235b-a22b-thinking-reasoning-only",
        "Qwen-3-235B (reasoning-only)",
    ),
]

RUNS_DIR = "data/runs"
JUDGMENTS_DIR = "data/scratchpad/convergence_locality_analysis/hmath_verification"
SEED = 42
N_SAMPLES = 5
TAIL_CHARS = 2000


def find_run_dir(dir_variant: str, q_idx: int) -> str:
    """Find the run directory for a given model variant and question index."""
    pattern = os.path.join(
        RUNS_DIR, f"single-question-{dir_variant}-hmath-Q{q_idx:02d}-*"
    )
    matches = glob.glob(pattern)
    assert len(matches) == 1, f"Expected 1 match for {pattern}, got {len(matches)}"
    return matches[0]


def load_raw_trajectories(dir_variant: str, q_idx: int) -> list:
    """Load raw trajectories for a given model and question."""
    run_dir = find_run_dir(dir_variant, q_idx)
    raw_path = os.path.join(run_dir, "sampled-outputs-raw.json")
    with open(raw_path) as f:
        trajs = json.load(f)
    assert len(trajs) == 256, f"Expected 256 trajectories, got {len(trajs)} in {raw_path}"
    return trajs


def load_judgments(model_key: str, q_idx: int) -> list:
    """Load cached judgments for a given model and question."""
    path = os.path.join(JUDGMENTS_DIR, f"{model_key}_Q{q_idx:02d}.json")
    with open(path) as f:
        judgments = json.load(f)
    assert (
        len(judgments) == 256
    ), f"Expected 256 judgments, got {len(judgments)} in {path}"
    return judgments


def main():
    rng = random.Random(SEED)

    sample_num = 0
    for model_key, dir_variant, display_name in MODELS:
        print("=" * 120)
        print(f"MODEL: {display_name}")
        print("=" * 120)

        # First, find all unextractable trajectories across all questions for this model
        unextractable_pairs = []  # (q_idx, traj_idx)
        all_pairs = []  # (q_idx, traj_idx)

        for q_idx in range(1, 32):
            judgments = load_judgments(model_key, q_idx)
            for traj_idx, j in enumerate(judgments):
                all_pairs.append((q_idx, traj_idx))
                if j["verdict"] == "unextractable":
                    unextractable_pairs.append((q_idx, traj_idx))

        # Strategy: pick at least 1 unextractable if any exist, then fill remaining randomly
        selected = []
        if unextractable_pairs:
            # Pick 1 random unextractable
            chosen_unext = rng.choice(unextractable_pairs)
            selected.append(chosen_unext)
            print(
                f"  [Found {len(unextractable_pairs)} unextractable trajectories across all questions; "
                f"including 1 in sample]\n"
            )
        else:
            print("  [No unextractable trajectories found for this model]\n")

        # Pick remaining randomly from all pairs (excluding already selected)
        remaining_pool = [p for p in all_pairs if p not in selected]
        rng.shuffle(remaining_pool)
        needed = N_SAMPLES - len(selected)
        selected.extend(remaining_pool[:needed])

        # Shuffle the final selection for display
        rng.shuffle(selected)

        for q_idx, traj_idx in selected:
            sample_num += 1
            q = questions[q_idx - 1]  # questions are 0-indexed, q_idx is 1-indexed
            solution = q.metadata["solution"]
            question_text = q.question

            trajs = load_raw_trajectories(dir_variant, q_idx)
            raw_text = trajs[traj_idx]

            judgments = load_judgments(model_key, q_idx)
            judgment = judgments[traj_idx]

            tail = raw_text[-TAIL_CHARS:] if len(raw_text) > TAIL_CHARS else raw_text
            was_truncated = len(raw_text) > TAIL_CHARS

            print("-" * 120)
            print(f"SAMPLE {sample_num} | {display_name} | Question Q{q_idx:02d} | Trajectory #{traj_idx}")
            print("-" * 120)
            print(f"\nQUESTION (first 300 chars): {question_text[:300]}{'...' if len(question_text) > 300 else ''}")
            print(f"\nGROUND TRUTH SOLUTION: {solution}")
            print(f"\nJUDGMENT VERDICT: {judgment['verdict']}")
            print(f"EXTRACTED ANSWER: {judgment['extracted_answer']}")
            print(f"\nRAW TRAJECTORY (last {TAIL_CHARS} chars{', truncated from ' + str(len(raw_text)) + ' chars' if was_truncated else ''}):")
            print(tail)
            print()

    print("=" * 120)
    print(f"Total samples shown: {sample_num}")
    print("=" * 120)


if __name__ == "__main__":
    main()
