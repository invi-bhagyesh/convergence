import os
import pdb
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("ANALYZERS", "all")
    os.environ.setdefault("RUNNING_ANALYZERS", "1")

from core.analyzer import (  # noqa: F401
    causal_attribution,
    cross_setup_agreement,
    evaluation_relationship,
    performance_comparison,
    results_catalog,
    token_level_evidence,
    training_causal_effect,
    trajectory_score,
)
from utils.analyzer_utils import (
    coordinate_all_analyzers_for_runs,
    coordinate_all_analyzers_for_setups,
)
from utils.io_utils import logger


def main() -> None:
    base = Path("data/runs")
    dir_patterns = os.getenv("DIR_NAME", "").split(",")
    logger.urgent("dir_patterns: {}", dir_patterns)
    dirs = []
    for pattern in dir_patterns:
        dirs.extend(base.glob(pattern))

    logger.major("Running analyzers on {} matched directories", len(dirs))
    logger.major("Matched dirs: {}", dirs)

    coordinate_all_analyzers_for_runs(dirs)
    coordinate_all_analyzers_for_setups(dirs)

    # Training support has been moved to scripts/run_trainers.py
    # Use TRAINER_TYPE=SFT or TRAINER_TYPE=FEWSHOT with run_trainers.py for training on trajectory scores


if __name__ == "__main__":
    if int(os.getenv("DEBUG", "0")) >= 2:
        try:
            main()
        except Exception as e:
            print(e)
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            pdb.post_mortem(tb)
    else:
        main()
