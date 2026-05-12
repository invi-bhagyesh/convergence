#!/usr/bin/env bash
# Resume and re-run incomplete HMATH Q32-Q63 runs.
#
# Prerequisites: GPU must be free (embedding model needs ~80GB VRAM).
#
# Remaining work:
#   - nemotron-3-nano Q36: resume (has trajectories, graph has sink node issue — may fail)
#   - step-3.5-flash Q49: resume (has trajectories, no graph yet)
#   - minimax-m2 Q49-Q63: 15 fresh runs
#   - qwen3-30b-a3b-thinking Q33-Q63: 31 fresh runs
#
# Run from project root:
#   bash scripts/misc/resume_incomplete_hmath_runs.sh

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------------------------------------------------------------------------
# 1. Resume stalled runs (256 trajectories already generated)
# ---------------------------------------------------------------------------

echo "[1/4] Resuming nemotron-3-nano Q36 (may fail due to sink node)..."
python -m scripts.misc.pipeline_single_question \
    --resume data/runs/single-question-nemotron-3-nano-reasoning-only-hmath-Q36-20260318-091139 \
    || echo "WARNING: nemotron-3-nano Q36 failed (expected — sink node in graph)"

echo "[2/4] Resuming step-3.5-flash Q49..."
python -m scripts.misc.pipeline_single_question \
    --resume data/runs/single-question-step-3.5-flash-reasoning-only-hmath-Q49-20260320-092044

# ---------------------------------------------------------------------------
# 2. Fresh batch runs (empty shells already deleted)
# ---------------------------------------------------------------------------

echo "[3/4] Running minimax-m2 Q49-Q63 (--skip 48)..."
USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question \
    --model minimax-m2-reasoning-only \
    --batch --dataset hardmath --skip 48

echo "[4/4] Running qwen3-30b-a3b-thinking Q33-Q63 (--skip 32)..."
USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question \
    --model qwen3-30b-a3b-thinking-reasoning-only \
    --batch --dataset hardmath --skip 32

echo "All done."
