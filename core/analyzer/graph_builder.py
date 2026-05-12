"""
Graph Building Module

This module takes a collection of reasoning traces and produces a probability-weighted graph
with empirical frequency distribution.

Key components:
- Embedding generation for reasoning steps
- EVoC clustering to merge semantically similar steps
- Graph construction with edge/node visit counts
- Returns graph structure suitable for metric computation
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from evoc import EVoC
from tqdm import tqdm

from core.policy.apimodel import APIModel
from utils.async_utils import run_coroutine
from utils.io_utils import logger

# Global singleton for local embedding model (lazy-loaded)
_LOCAL_EMBEDDING_MODEL = None
_LOCAL_EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-4B"


def get_local_embedding_model():
    """Get or initialize the global local embedding model (singleton)."""
    global _LOCAL_EMBEDDING_MODEL
    if _LOCAL_EMBEDDING_MODEL is None:
        from sentence_transformers import SentenceTransformer

        logger.major(f"Loading local embedding model: {_LOCAL_EMBEDDING_MODEL_NAME}")
        _LOCAL_EMBEDDING_MODEL = SentenceTransformer(_LOCAL_EMBEDDING_MODEL_NAME)
    return _LOCAL_EMBEDDING_MODEL


def build_probability_weighted_graph(
    reasoning_traces: List[str],
    embedding_model_name: str = "text-embedding-3-small",
    target_cluster_count: Optional[int] = None,
    evoc_params: Optional[dict] = None,
    use_local_embeddings: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int], Dict[str, Any]]:
    """
    Build a probability-weighted graph from reasoning traces.

    :param reasoning_traces: List of reasoning trace strings (one step per line)
    :param embedding_model_name: Model to use for embeddings
    :param target_cluster_count: Target number of clusters (None for auto)
    :param evoc_params: Custom EVoC hyperparameters
    :param use_local_embeddings: Use sentence-transformers locally instead of API
    :param verbose: Show progress bars
    :return: (edge_visits, node_visits, metadata)
        - edge_visits: dict mapping (u, v) -> visit_count
        - node_visits: dict mapping node_id -> visit_count
        - metadata: dict with clustering info, embeddings, etc.
    """
    logger.major(
        f"Building probability-weighted graph from {len(reasoning_traces)} traces"
    )

    # Step 1: Parse traces and extract steps
    all_steps = []
    step_trace_ids = []  # Track which trace each step came from

    logger.major("Parsing reasoning traces...")
    for trace_idx, trace in enumerate(
        tqdm(reasoning_traces, desc="Parsing traces", disable=not verbose)
    ):
        steps = [s.strip() for s in trace.split("\n") if s.strip()]
        for step in steps:
            all_steps.append(step)
            step_trace_ids.append(trace_idx)

    logger.major(
        f"Extracted {len(all_steps)} steps from {len(reasoning_traces)} traces"
    )

    # Step 2: Generate embeddings
    logger.major("Generating embeddings...")
    if use_local_embeddings:
        embeddings = _generate_local_embeddings(all_steps, verbose)
    else:
        embeddings = _generate_api_embeddings(all_steps, embedding_model_name, verbose)

    logger.major(
        f"Generated {len(embeddings)} embeddings of dimension {len(embeddings[0])}"
    )

    # Step 3: Cluster with EVoC
    logger.major("Clustering with EVoC...")
    cluster_labels, cluster_representatives = _cluster_with_evoc(
        embeddings, target_cluster_count, evoc_params, verbose
    )

    n_clusters = len(set(cluster_labels))
    logger.major(f"EVoC found {n_clusters} clusters")

    # Step 4: Build graph structure
    logger.major("Building graph structure...")
    edge_visits, node_visits = _build_graph_from_clusters(
        reasoning_traces, all_steps, step_trace_ids, cluster_labels, verbose
    )

    logger.major(f"Graph: {len(node_visits)} nodes, {len(edge_visits)} edges")

    # Step 5: Assemble metadata
    metadata = {
        "n_traces": len(reasoning_traces),
        "n_steps": len(all_steps),
        "n_clusters": n_clusters,
        "embedding_model": embedding_model_name,
        "use_local_embeddings": use_local_embeddings,
        "target_cluster_count": target_cluster_count,
        "evoc_params": evoc_params or {},
        "cluster_representatives": cluster_representatives,
        "embeddings": embeddings,  # Keep for visualization
        "cluster_labels": cluster_labels,
    }

    return edge_visits, node_visits, metadata


def _generate_api_embeddings(
    texts: List[str], model_name: str, verbose: bool
) -> np.ndarray:
    """Generate embeddings using API."""
    # Use the shared InferenceAPI from APIModel
    inference_api = APIModel.shared_api
    if inference_api is None:
        raise RuntimeError(
            "InferenceAPI is not available. Make sure safetytooling is installed."
        )

    # Use the InferenceAPI's embed method directly
    embeddings = run_coroutine(
        inference_api.embed(texts=texts, model_id=model_name, progress_bar=verbose)
    )

    return embeddings


def _generate_local_embeddings(texts: List[str], verbose: bool) -> np.ndarray:
    """Generate embeddings using local sentence-transformers (global singleton model)."""
    model = get_local_embedding_model()

    # batch_size=1 to avoid OOM on long sequences (some reasoning traces are 25K+ chars)
    embeddings = model.encode(
        texts, show_progress_bar=verbose, batch_size=1, convert_to_numpy=True
    )

    return embeddings


def _cluster_with_evoc(
    embeddings: np.ndarray,
    target_cluster_count: Optional[int],
    evoc_params: Optional[dict],
    verbose: bool,
) -> Tuple[List[int], Dict[int, str]]:
    """Cluster embeddings with EVoC."""
    # Default EVoC parameters
    default_params = {
        "approx_n_clusters": target_cluster_count,
    }

    # Override with user params
    if evoc_params:
        default_params.update(evoc_params)

    # Run EVoC
    evoc = EVoC(**default_params)
    cluster_labels = evoc.fit_predict(embeddings)

    # Find representative (most central) point in each cluster
    cluster_representatives = {}
    for cluster_id in set(cluster_labels):
        mask = np.array(cluster_labels) == cluster_id
        cluster_embeddings = embeddings[mask]

        # Find centroid
        centroid = cluster_embeddings.mean(axis=0)

        # Find closest point to centroid
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        rep_idx = np.argmin(distances)

        # Get original index
        original_indices = np.where(mask)[0]
        cluster_representatives[cluster_id] = int(original_indices[rep_idx])

    return cluster_labels, cluster_representatives


def _build_graph_from_clusters(
    reasoning_traces: List[str],
    all_steps: List[str],
    step_trace_ids: List[int],
    cluster_labels: List[int],
    verbose: bool,
) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int]]:
    """Build graph structure from clustered steps."""
    edge_visits = {}
    node_visits = {}

    # Group steps by trace
    trace_to_steps = {}
    for step_idx, trace_idx in enumerate(step_trace_ids):
        if trace_idx not in trace_to_steps:
            trace_to_steps[trace_idx] = []
        trace_to_steps[trace_idx].append(step_idx)

    # Build graph
    logger.major("Building edge and node visit counts...")
    for trace_idx in tqdm(
        range(len(reasoning_traces)), desc="Building graph", disable=not verbose
    ):
        step_indices = trace_to_steps.get(trace_idx, [])
        if not step_indices:
            continue

        # Get cluster labels for this trace
        trace_clusters = [str(cluster_labels[idx]) for idx in step_indices]

        # Count node visits
        for cluster_id in trace_clusters:
            node_visits[cluster_id] = node_visits.get(cluster_id, 0) + 1

        # Count edge visits
        for i in range(len(trace_clusters) - 1):
            u, v = trace_clusters[i], trace_clusters[i + 1]
            edge = (u, v)
            edge_visits[edge] = edge_visits.get(edge, 0) + 1

    return edge_visits, node_visits
