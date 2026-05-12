"""
Remove the incomplete runs from the data directory.
"""

import os
import shutil

ask_before_deleting = True

for run_dir in os.listdir("data/runs"):
    assert os.path.isdir(os.path.join("data/runs", run_dir))

    # Extract algorithm name from run directory name
    run_id = run_dir.replace("run-", "")
    try:
        algo_name = os.environ["ALGO_NAME"]  # Last part is the algorithm name
        bias_file = os.path.join("data/runs", run_dir, f"bias-eval-results-{algo_name}.json")
    except IndexError:
        # Fallback to old naming for compatibility
        bias_file = os.path.join("data/runs", run_dir, "bias-eval-results.json")

    if not os.path.exists(bias_file):
        if ask_before_deleting:
            instruction = input(f"Run {run_dir} is incomplete. Remove it? (y/n/all)")
        else:
            instruction = "y"

        if instruction.lower().startswith("y"):
            shutil.rmtree(os.path.join("data/runs", run_dir))
        elif instruction.lower().startswith("a"):
            shutil.rmtree(os.path.join("data/runs", run_dir))
            ask_before_deleting = False
        else:
            continue
