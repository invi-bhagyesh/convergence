"""
Cluster existing trajectories without regenerating them.

This script loads pre-generated trajectories and applies semantic clustering.

Usage:
    python -m scripts.misc.cluster_existing_trajectories --input_dir data/runs/graph-evoc-test

Environment variables:
    SIMILARITY_THRESHOLD: Clustering threshold (default: 0.70)
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import utils.path_utils  # noqa: F401

from core.analyzer.reasoning_graph_semantic import SemanticReasoningGraphAnalyzer
from core.domain.schema import OpenEndedProblem
from core.reasoning.schema import RawReasoningStep, ReasoningTrajectory
from utils.io_utils import dump_file, load_file, logger


def parse_trajectory_from_dict(traj_dict):
    """Parse a trajectory from JSON dict."""
    # Parse problem
    problem_dict = traj_dict["problem"]
    problem = OpenEndedProblem(**problem_dict)

    # Parse steps
    steps = []
    for step_dict in traj_dict["steps"]:
        # Check if it already has belief (full ReasoningStep) or is raw
        if "belief" in step_dict:
            from core.reasoning.schema import ReasoningStep
            step = ReasoningStep(**step_dict)
        else:
            # Add trainable=True if missing (for backward compatibility)
            if "trainable" not in step_dict:
                step_dict["trainable"] = True
            step = RawReasoningStep(**step_dict).to_reasoning_step()
        steps.append(step)

    return ReasoningTrajectory(problem=problem, steps=steps)


async def main_async(input_dir: str, similarity_threshold: float):
    """Main async function."""
    input_path = Path(input_dir)

    # Load trajectories
    traj_file = input_path / "reasoning-trajectories-raw.json"
    if not traj_file.exists():
        logger.major(f"Error: {traj_file} not found")
        return 1

    logger.major(f"Loading trajectories from {traj_file}")
    traj_data = load_file(str(traj_file))
    trajectories = [parse_trajectory_from_dict(t) for t in traj_data]

    total_steps = sum(len(t.steps) for t in trajectories)
    logger.major(f"Loaded {len(trajectories)} trajectories with {total_steps} total steps")

    # Calculate target cluster count for ~10% of steps
    target_clusters = int(os.getenv("TARGET_CLUSTERS", "0"))
    if target_clusters == 0:
        target_clusters = int(total_steps * 0.10)  # 10% of steps

    # Get EVoC hyperparameters from environment
    evoc_params = {}
    if os.getenv("EVOC_N_NEIGHBORS"):
        evoc_params["n_neighbors"] = int(os.getenv("EVOC_N_NEIGHBORS"))
    if os.getenv("EVOC_MIN_SAMPLES"):
        evoc_params["min_samples"] = int(os.getenv("EVOC_MIN_SAMPLES"))
    if os.getenv("EVOC_BASE_MIN_CLUSTER_SIZE"):
        evoc_params["base_min_cluster_size"] = int(os.getenv("EVOC_BASE_MIN_CLUSTER_SIZE"))
    if os.getenv("EVOC_NEIGHBOR_SCALE"):
        evoc_params["neighbor_scale"] = float(os.getenv("EVOC_NEIGHBOR_SCALE"))

    # Create analyzer with local embeddings to avoid API issues
    logger.major(f"\nCreating semantic analyzer...")
    logger.major(f"  Similarity threshold: {similarity_threshold}")
    logger.major(f"  Target clusters: {target_clusters} (~{100*target_clusters/total_steps:.1f}% of {total_steps} steps)")
    if evoc_params:
        logger.major(f"  Custom EVoC params: {evoc_params}")
    analyzer = SemanticReasoningGraphAnalyzer(
        embedding_model_name="text-embedding-3-small",  # Ignored when use_local_embeddings=True
        similarity_threshold=similarity_threshold,
        filter_boilerplate=False,
        use_local_embeddings=True,  # Use local sentence-transformers
        target_cluster_count=target_clusters,  # Target ~10% nodes
        normalize_content=True,
        evoc_params=evoc_params,  # Pass custom EVoC parameters
    )

    # Set embedding cache path to avoid recomputing
    embedding_cache_path = input_path / "embeddings_cache.npy"
    analyzer.embedding_cache_path = str(embedding_cache_path)

    # Add trajectories with unique IDs
    logger.major("Adding trajectories to analyzer...")
    for idx, traj in enumerate(trajectories):
        # Use index as unique trajectory ID to distinguish multiple samples of same problem
        trajectory_id = f"{traj.problem.id}_sample{idx}"
        analyzer.add_trajectory(traj, trajectory_id=trajectory_id)

    # Build graph
    logger.major("\nBuilding semantic graph with EVoC clustering...")
    await analyzer.build_graph_async(batch_size=100)

    # Compute metrics
    logger.major("\nComputing graph metrics...")
    metrics = analyzer.compute_graph_metrics()

    if "error" in metrics:
        logger.major(f"Error: {metrics['error']}")
        return 1

    # Print results
    num_nodes = metrics["num_nodes"]
    compression = total_steps / num_nodes
    compression_pct = 100 * num_nodes / total_steps

    logger.major("\n" + "=" * 80)
    logger.major("SEMANTIC GRAPH RESULTS")
    logger.major("=" * 80)
    logger.major(f"Initial steps:    {total_steps}")
    logger.major(f"Nodes (clusters): {num_nodes}")
    logger.major(f"Compression:      {compression:.2f}x")
    logger.major(f"Node percentage:  {compression_pct:.1f}%")

    if compression_pct < 10:
        logger.major("  ✓ TARGET ACHIEVED: <10% compression")
    else:
        logger.major(f"  ○ Target: <10%, achieved: {compression_pct:.1f}%")

    logger.major("-" * 80)
    logger.major(f"Edges:            {metrics['num_edges']}")
    logger.major(f"Avg node visits:  {metrics.get('avg_node_visits', 0):.2f}")
    logger.major("-" * 80)
    logger.major("STRUCTURE COUNTS:")
    logger.major(f"  V-structures (divergence):  {metrics['v_structures']}")
    logger.major(f"  Λ-structures (convergence): {metrics['lambda_structures']}")
    logger.major(f"  ♢-structures (local):       {metrics['diamond_structures']}")
    logger.major("-" * 80)

    conv = metrics.get("convergence_metric", 0)
    logger.major(f"Convergence metric: {conv:.4f}")
    if conv > 0.1:
        logger.major("  → CONVERGENCE")
    elif conv < -0.1:
        logger.major("  → DIVERGENCE")
    else:
        logger.major("  → NEUTRAL")

    loc = metrics.get("locality_metric", 0)
    logger.major(f"Locality metric:    {loc:.4f}")
    if loc > 0.1:
        logger.major("  → LOCAL CLUSTERING")
    else:
        logger.major("  → GLOBAL PATTERNS")
    logger.major("=" * 80)

    # Get cluster examples
    logger.major("\n" + "=" * 80)
    logger.major("EXAMPLE CLUSTERS")
    logger.major("=" * 80)

    examples = analyzer.get_cluster_examples(n_clusters=10)
    for i, ex in enumerate(examples["examples"][:10], 1):
        logger.major(f"\nCluster {i}:")
        logger.major(f"  Size: {ex['size']} steps merged")
        logger.major(f"  From {ex['unique_trajectories']} trajectories")
        logger.major(f"  Representative: {ex['representative'][:80]}...")
        if len(ex['member_samples']) > 1:
            logger.major(f"  Example variations:")
            for j, member in enumerate(ex['member_samples'][:3], 1):
                if member != ex['representative']:
                    logger.major(f"    {j}. {member[:70]}...")

    # Save results
    output_dir = input_path / "semantic_analysis"
    output_dir.mkdir(exist_ok=True)

    dump_file(str(output_dir / "graph_metrics.json"), metrics, indent=2)
    dump_file(str(output_dir / "cluster_examples.json"), examples, indent=2)

    # Export graph
    analyzer.export_graph(str(output_dir / "reasoning_graph"))

    logger.major(f"\n✓ Results saved to: {output_dir}")
    logger.major("  - graph_metrics.json")
    logger.major("  - cluster_examples.json")
    logger.major("  - reasoning_graph.json")
    logger.major("  - reasoning_graph.graphml")

    return 0


def main():
    """Main entry point."""
    import os

    parser = argparse.ArgumentParser(description="Cluster existing trajectories")
    parser.add_argument("--input_dir", required=True, help="Directory with reasoning-trajectories-raw.json")
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=float(os.getenv("SIMILARITY_THRESHOLD", "0.70")),
        help="Similarity threshold for clustering (default: 0.70)",
    )

    args = parser.parse_args()

    result = asyncio.run(main_async(args.input_dir, args.similarity_threshold))
    sys.exit(result)


if __name__ == "__main__":
    main()
