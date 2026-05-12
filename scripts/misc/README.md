# Scripts/Misc Directory

This directory contains scripts for probability-weighted reasoning graph analysis.

## Naming Convention

- `pipeline_*.py` - Main workflow scripts that run complete pipelines
- `util_*.py` - Utility scripts for specific tasks

## Current Scripts

### Pipeline Scripts

- **`pipeline_single_question.py`** - Full single-question pipeline (primary)
  - Unified pipeline supporting four modes:
    - **Random question**: Reads from `data/questions/conceptual.json` (default)
    - **Custom question**: Via `--question "What is justice?"`
    - **Resume checkpoint**: Via `--resume data/runs/[run-id]`
    - **Batch mode**: Via `--batch` to run all 30 questions sequentially
  - Default embedding: Qwen3-Embedding-8B (local)
  - Usage examples:
    ```bash
    # Mode 1: Random question
    python -m scripts.misc.pipeline_single_question

    # Mode 2: Specific question
    python -m scripts.misc.pipeline_single_question --question "What is justice?" -n 256 -b 512

    # Mode 3: Resume from checkpoint
    python -m scripts.misc.pipeline_single_question --resume data/runs/single-question-XXX

    # Mode 4: Batch - all 30 questions
    python -m scripts.misc.pipeline_single_question --batch

    # Batch with skip (resume batch run)
    python -m scripts.misc.pipeline_single_question --batch --skip 5
    ```
  - Environment variables (used as defaults, CLI args take precedence):
    `N_TRAJECTORIES`, `N_BOOTSTRAP`, `RANDOM_SEED`, `N_PROCESSES`, `GAMMA`

### Utility Scripts

- **`util_cluster_trajectories.py`** - Cluster existing trajectories with EVoC
  - Generic utility for any run directory
  - Usage: `python -m scripts.misc.util_cluster_trajectories --input_dir data/runs/[run-id]`

- **`util_compress.py`** - Compress large JSON/CSV files (>99MB)
  - Usage: `python -m scripts.misc.util_compress <directory>`

- **`util_decompress.py`** - Decompress gzipped files
  - Usage: `python -m scripts.misc.util_decompress <directory>`

### Reference Scripts (Multi-Question)

- **`build_reasoning_graph_thinking_robust.py`** - Multi-question trajectory generation
  - Generates trajectories for 30 questions (reference implementation)
  - Not renamed because it's reference-only, kept for reproducibility

## Pipeline Flow

```
For single-question analysis:
  pipeline_single_question.py
     └─> data/runs/single-question-*/
         ├── question_info.json
         ├── reasoning-trajectories-raw.json
         ├── reasoning_graph.json
         ├── metrics.json
         ├── bootstrap_ci_results.json
         └── summary.json
```

## Output Format

Each run produces the following files (matching format of existing runs):

| File | Description |
|------|-------------|
| `question_info.json` | Question text, problem ID, seed, trajectory count |
| `reasoning-trajectories-raw.json` | Raw reasoning trajectories |
| `reasoning_graph.json` | Graph with nodes, edges, and metadata |
| `metrics.json` | Probability-weighted metrics |
| `bootstrap_ci_results.json` | Bootstrap confidence intervals |
| `summary.json` | Complete run summary |

## See Also

- Main documentation: `/README.md`
- Results: `/README-results.md`
- Core modules: `core/analyzer/graph_builder.py`, `core/analyzer/probability_weighted_metrics.py`
