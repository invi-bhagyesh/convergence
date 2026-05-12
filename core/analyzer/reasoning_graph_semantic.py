"""
Reasoning Graph Construction with Semantic Clustering

This module extends the basic reasoning graph analyzer with:
1. Semantic clustering using embeddings (instead of exact string matching)
2. LLM-based filtering to remove boilerplate/structural elements
3. Support for reasoning trace models (not just CoT in responses)
"""

import asyncio
import json
import re
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
from evoc import EVoC
from tqdm import tqdm

from core.analyzer.reasoning_graph import ReasoningGraphAnalyzer
from core.reasoning.schema import ReasoningTrajectory
from utils.async_utils import run_coroutine
from utils.io_utils import logger
from utils.policy_utils import create_policy_from_string


class SemanticReasoningGraphAnalyzer(ReasoningGraphAnalyzer):
    """
    Reasoning graph analyzer with semantic clustering.

    Uses embeddings to merge semantically similar reasoning steps into single nodes,
    achieving much higher compression ratios than exact matching.
    """

    def __init__(
        self,
        embedding_model_name: str = "text-embedding-3-small",
        similarity_threshold: float = 0.85,
        filter_boilerplate: bool = True,
        filter_model_name: str = "gpt-4.1-mini",
        use_local_embeddings: bool = False,
        target_cluster_count: Optional[int] = None,
        evoc_params: Optional[dict] = None,
        **kwargs,
    ):
        """
        Initialize semantic reasoning graph analyzer.

        :param embedding_model_name: Model to use for embeddings
        :param similarity_threshold: Cosine similarity threshold for merging (0-1)
        :param filter_boilerplate: Whether to filter structural/boilerplate text
        :param filter_model_name: Model to use for boilerplate filtering
        :param use_local_embeddings: Use sentence-transformers locally instead of API
        :param evoc_params: Custom EVoC hyperparameters to override defaults
        """
        super().__init__(**kwargs)
        self.embedding_model_name = embedding_model_name
        self.similarity_threshold = similarity_threshold
        self.filter_boilerplate = filter_boilerplate
        self.filter_model_name = filter_model_name
        self.use_local_embeddings = use_local_embeddings
        self.target_cluster_count = target_cluster_count
        self.evoc_params = evoc_params or {}

        # Initialize embedding model
        self.embedding_policy = None
        self.local_embedding_model = None
        if use_local_embeddings:
            self._initialize_local_embedding_model()
        else:
            self._initialize_embedding_model()

        # Initialize filter model
        self.filter_policy = None
        if filter_boilerplate:
            self._initialize_filter_model()

        # Storage for steps before clustering
        self.all_steps = []  # List of (content, step_info) tuples
        self.step_embeddings = []  # Corresponding embeddings

    def _initialize_embedding_model(self):
        """Initialize the embedding model."""
        try:
            self.embedding_policy = create_policy_from_string(self.embedding_model_name)
            logger.major(f"Initialized embedding model: {self.embedding_model_name}")
        except Exception as e:
            logger.minor(f"Failed to initialize embedding model: {e}")
            raise

    def _initialize_local_embedding_model(self):
        """Initialize local sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer

            # Use Qwen3-Embedding-8B - SOTA multilingual embedding model
            model_name = "Qwen/Qwen3-Embedding-8B"  # 8B params, 4096 dims, #1 on MTEB
            logger.major(f"Loading local embedding model: {model_name}")
            # Try with flash_attention_2 first, fall back to eager if not available
            try:
                self.local_embedding_model = SentenceTransformer(
                    model_name,
                    model_kwargs={
                        "attn_implementation": "flash_attention_2",
                        "device_map": "auto",
                    },
                    tokenizer_kwargs={"padding_side": "left"},
                )
            except Exception:
                logger.major("flash_attention_2 not available, using eager attention")
                self.local_embedding_model = SentenceTransformer(
                    model_name,
                    model_kwargs={"device_map": "auto"},
                    tokenizer_kwargs={"padding_side": "left"},
                )
            logger.major(f"Initialized local embedding model: {model_name}")
        except Exception as e:
            logger.minor(f"Failed to initialize local embedding model: {e}")
            raise

    def _initialize_filter_model(self):
        """Initialize the LLM filter model."""
        try:
            self.filter_policy = create_policy_from_string(self.filter_model_name)
            logger.major(f"Initialized filter model: {self.filter_model_name}")
        except Exception as e:
            logger.minor(f"Failed to initialize filter model: {e}")
            raise

    async def _filter_boilerplate_async(self, steps: list[str]) -> list[bool]:
        """
        Use LLM to identify which steps are boilerplate/structural.

        :param steps: List of step contents
        :return: List of booleans (True = keep, False = filter out)
        """
        if not steps:
            return []

        prompt = f"""You are analyzing reasoning steps from an LLM's philosophical reasoning process.

Your task: Identify which steps are substantive reasoning vs. boilerplate/structural elements.

KEEP (mark as True):
- Steps with actual philosophical arguments, analysis, or insights
- Steps that engage with the question substantively
- Steps that present evidence, considerations, or reasoning

FILTER OUT (mark as False):
- Formatting markers (---, ###, etc.)
- Generic acknowledgments ("Certainly! Here is...", "Thank you for...")
- Section headers without content ("Introduction:", "Conclusion:")
- Meta-commentary about the reasoning process itself
- Placeholder or transition text

Respond with a JSON array of booleans, one per step. For example:
[true, false, true, true, false, true]

Here are the steps to analyze:

{json.dumps(steps[:50], indent=2)}

Respond ONLY with the JSON array, no other text."""

        try:
            response = await self.filter_policy.infer_single_async(prompt)
            # Parse JSON response
            # Handle cases where LLM adds markdown code blocks
            response = response.strip()
            if response.startswith("```"):
                # Remove markdown code block
                response = re.sub(r"```json\s*", "", response)
                response = re.sub(r"```\s*", "", response)

            keep_flags = json.loads(response)

            # Ensure we have the right number of flags
            if len(keep_flags) != len(steps):
                logger.minor(
                    f"Filter returned {len(keep_flags)} flags for {len(steps)} steps, using all"
                )
                return [True] * len(steps)

            return keep_flags
        except Exception as e:
            logger.minor(f"Boilerplate filtering failed: {e}, keeping all steps")
            return [True] * len(steps)

    async def _get_embeddings_async(
        self, texts: list[str], max_retries: int = 3
    ) -> np.ndarray:
        """Get embeddings for a list of texts with retry logic."""
        if not texts:
            return np.array([])

        # Use local embeddings if enabled
        if self.use_local_embeddings:
            return self._get_local_embeddings(texts)

        # Otherwise use API with retry logic
        for attempt in range(max_retries):
            try:
                embeddings = await self.embedding_policy.embed_async(texts)
                return np.array(embeddings)
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2**attempt
                    logger.minor(
                        f"Embedding attempt {attempt + 1} failed: {e}, retrying in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.minor(f"Embedding failed after {max_retries} attempts: {e}")
                    raise

    def _get_local_embeddings(self, texts: list[str]) -> np.ndarray:
        """Get embeddings using local sentence-transformers model (synchronous)."""
        if not texts:
            return np.array([])

        # For Qwen3-Embedding, use instruction-aware prompting
        # The "query" prompt is designed for semantic similarity/clustering tasks
        embeddings = self.local_embedding_model.encode(
            texts,
            prompt_name="query",  # Use task-specific instruction for better embeddings
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings

    def _is_formatting_artifact(self, content: str) -> bool:
        """
        Check if a step is just a formatting artifact or non-informative.

        Returns True if the step should be filtered out.
        """
        content_stripped = content.strip()

        # Empty or very short
        if len(content_stripped) < 10:
            return True

        # Just punctuation or markers
        if content_stripped in ["---", "***", "...", "###", "----", "====", "****"]:
            return True

        # Just section numbers or markers
        if (
            content_stripped.startswith(
                ("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10.")
            )
            and len(content_stripped) < 50
        ):
            # Check if it's ONLY a number and header without content
            if (
                content_stripped.count("**") >= 2
                and len(content_stripped.split("**")) <= 3
            ):
                return True

        # Common boilerplate openings (complete sentences only)
        boilerplate_patterns = [
            "Certainly!",
            "Certainly! Here",
            "Of course!",
            "Sure!",
            "Absolutely!",
        ]

        # Check if the ENTIRE step is just boilerplate (not part of longer reasoning)
        for pattern in boilerplate_patterns:
            if content_stripped.startswith(pattern) and len(content_stripped) < 150:
                # It's a short boilerplate opening, filter it
                return True

        # Steps that are just "Conclusion:" without content
        if content_stripped in [
            "Conclusion:",
            "Conclusion",
            "Summary:",
            "Summary",
            "Final thoughts:",
            "In summary:",
            "To summarize:",
        ]:
            return True

        # Steps that are just numbered headers without substantive content
        # Example: "1. **Define the terms:**" (without the actual definition)
        if content_stripped.endswith((":", ":**")) and len(content_stripped) < 80:
            word_count = len(content_stripped.split())
            if word_count <= 6:  # Very short headers
                return True

        return False

    def add_trajectory(
        self, trajectory: ReasoningTrajectory, trajectory_id: Optional[str] = None
    ) -> None:
        """
        Add a reasoning trajectory to the collection (doesn't build graph yet).

        In semantic mode, we collect all steps first, then cluster them.
        Filters out formatting artifacts before adding.
        """
        if not trajectory.steps:
            return

        trajectory_id = trajectory_id or trajectory.problem.id

        for i, step in enumerate(trajectory.steps):
            # Filter out formatting artifacts
            if self._is_formatting_artifact(step.content):
                continue

            step_info = {
                "content": step.content,
                "step_index": i,
                "trajectory_id": trajectory_id,
                "belief": step.belief,
                "trainable": step.trainable,
                "problem_id": trajectory.problem.id,
            }
            self.all_steps.append(step_info)

    async def build_graph_async(self, batch_size: int = 20):
        """
        Build the graph with semantic clustering.

        Steps:
        1. Filter boilerplate
        2. Get embeddings for all steps
        3. Cluster similar steps
        4. Build graph with clustered nodes
        """
        if not self.all_steps:
            logger.major("No steps to cluster")
            return

        logger.major(f"\nBuilding semantic graph from {len(self.all_steps)} steps...")

        # Step 1: Filter boilerplate
        if self.filter_boilerplate:
            logger.major("Filtering boilerplate elements...")
            step_contents = [s["content"] for s in self.all_steps]

            # Process in batches to avoid overwhelming the LLM
            keep_flags = []
            for i in range(0, len(step_contents), batch_size):
                batch = step_contents[i : i + batch_size]
                batch_flags = await self._filter_boilerplate_async(batch)
                keep_flags.extend(batch_flags)
                logger.minor(
                    f"Filtered batch {i//batch_size + 1}/{(len(step_contents)-1)//batch_size + 1}"
                )

            # Filter steps
            filtered_steps = [s for s, keep in zip(self.all_steps, keep_flags) if keep]
            logger.major(
                f"Kept {len(filtered_steps)}/{len(self.all_steps)} steps "
                f"({100*len(filtered_steps)/len(self.all_steps):.1f}%)"
            )
            self.all_steps = filtered_steps

        # Step 2: Get embeddings (with caching support)
        embedding_cache_path = getattr(self, "embedding_cache_path", None)

        if embedding_cache_path and Path(embedding_cache_path).exists():
            logger.major(f"Loading cached embeddings from {embedding_cache_path}...")
            self.step_embeddings = np.load(embedding_cache_path)
            logger.major(f"Loaded embeddings with shape {self.step_embeddings.shape}")
        else:
            logger.major("Computing embeddings...")
            step_contents = [s["content"] for s in self.all_steps]

            all_embeddings = []
            for i in range(0, len(step_contents), batch_size):
                batch = step_contents[i : i + batch_size]
                batch_embeddings = await self._get_embeddings_async(batch)
                all_embeddings.append(batch_embeddings)
                logger.minor(
                    f"Embedded batch {i//batch_size + 1}/{(len(step_contents)-1)//batch_size + 1}"
                )
                # Add small delay between batches to avoid rate limits
                await asyncio.sleep(0.5)

            self.step_embeddings = np.vstack(all_embeddings)
            logger.major(f"Got embeddings with shape {self.step_embeddings.shape}")

            # Save embeddings to cache if path specified
            if embedding_cache_path:
                logger.major(f"Saving embeddings to {embedding_cache_path}...")
                Path(embedding_cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.save(embedding_cache_path, self.step_embeddings)
                logger.major("Embeddings cached")

        # Step 3: Cluster steps
        logger.major(
            f"Clustering with similarity threshold {self.similarity_threshold}..."
        )
        cluster_labels = self._cluster_embeddings(self.step_embeddings)

        num_clusters = len(set(cluster_labels))
        logger.major(
            f"Created {num_clusters} clusters from {len(self.all_steps)} steps "
            f"(compression: {len(self.all_steps)/num_clusters:.2f}x)"
        )

        # Step 4: Build graph
        logger.major("Building graph from clusters...")
        self._build_graph_from_clusters(cluster_labels)

    def _cluster_embeddings(self, embeddings: np.ndarray) -> list[int]:
        """
        Cluster embeddings using EVoC (Evidential Clustering).

        EVoC is designed for text clustering and provides:
        - Automatic cluster number selection
        - Noise detection (outliers assigned to -1)
        - Better handling of semantic similarity

        :param embeddings: Array of shape (n_steps, embedding_dim)
        :return: Array of cluster labels
        """
        logger.major("Clustering with EVoC...")

        # EVoC clustering
        # noise_level controls how similar points must be to cluster together
        # Lower noise_level = more aggressive merging (fewer, larger clusters)
        # Map similarity_threshold (0-1) to noise_level (0-1)
        # similarity_threshold 0.85 -> noise_level 0.15 (low noise, aggressive merging)
        # similarity_threshold 0.55 -> noise_level 0.45 (moderate noise)
        noise_level = 1.0 - self.similarity_threshold

        # Determine cluster count parameters
        if self.target_cluster_count is not None:
            # Use target cluster count
            base_n_clusters = self.target_cluster_count
            approx_n_clusters = self.target_cluster_count
            min_num_clusters = max(2, self.target_cluster_count // 2)
        else:
            # Auto-determine based on noise level
            base_n_clusters = None
            approx_n_clusters = None
            min_num_clusters = 2

        # Build EVoC parameters with defaults and custom overrides
        evoc_kwargs = {
            "noise_level": noise_level,
            "base_min_cluster_size": 2,  # Allow small clusters
            "base_n_clusters": base_n_clusters,  # Target cluster count
            "approx_n_clusters": approx_n_clusters,  # Approximate target
            "min_num_clusters": min_num_clusters,  # Minimum clusters
            "n_neighbors": 15,
            "min_samples": 2,
        }

        # Apply custom EVoC parameters if provided
        evoc_kwargs.update(self.evoc_params)

        logger.major(f"EVoC parameters: {evoc_kwargs}")
        clusterer = EVoC(**evoc_kwargs)

        cluster_labels = clusterer.fit_predict(embeddings)

        # EVoC may assign some points to -1 (noise/outliers)
        # Reassign these to their nearest cluster
        if -1 in cluster_labels:
            noise_mask = cluster_labels == -1
            n_noise = np.sum(noise_mask)
            logger.minor(
                f"Found {n_noise} outlier points, reassigning to nearest clusters..."
            )

            # For each noise point, find nearest non-noise point and use its cluster
            for i in np.where(noise_mask)[0]:
                distances = np.linalg.norm(embeddings - embeddings[i], axis=1)
                distances[noise_mask] = np.inf  # Don't match to other noise points
                nearest = np.argmin(distances)
                cluster_labels[i] = cluster_labels[nearest]

        return cluster_labels.tolist()

    def _build_graph_from_clusters(self, cluster_labels: list[int]):
        """Build the graph using cluster assignments."""
        # Map cluster ID to representative step and all member steps
        cluster_info = {}
        for step, cluster_id in zip(self.all_steps, cluster_labels):
            if cluster_id not in cluster_info:
                cluster_info[cluster_id] = {
                    "representative": step["content"],
                    "members": [],
                }
            cluster_info[cluster_id]["members"].append(step)

        # Create nodes for each cluster
        cluster_to_node_id = {}
        for cluster_id, info in cluster_info.items():
            node_id = f"cluster_{cluster_id}"
            cluster_to_node_id[cluster_id] = node_id

            # Use the most common content as representative
            contents = [m["content"] for m in info["members"]]
            representative = max(set(contents), key=contents.count)

            # Add node with member steps
            member_steps_info = [
                {
                    "content": m["content"],
                    "trajectory_id": m["trajectory_id"],
                    "step_idx": m["step_index"],
                    "problem_id": m.get("problem_id", ""),
                }
                for m in info["members"]
            ]

            self.graph.add_node(
                node_id,
                content=representative,
                cluster_size=len(info["members"]),
                metadata={
                    "cluster_id": cluster_id,
                    "member_count": len(info["members"]),
                    "unique_trajectories": len(
                        set(m["trajectory_id"] for m in info["members"])
                    ),
                    "member_steps": member_steps_info,  # Include all constituent steps
                },
            )

            # Track visits
            self.node_visits[node_id] = len(info["members"])

        # Create edges based on sequential transitions in trajectories
        # Group steps by trajectory
        trajectory_steps = {}
        for step, cluster_id in zip(self.all_steps, cluster_labels):
            traj_id = step["trajectory_id"]
            if traj_id not in trajectory_steps:
                trajectory_steps[traj_id] = []
            trajectory_steps[traj_id].append((step["step_index"], cluster_id))

        # Add edges
        for traj_id, steps in trajectory_steps.items():
            # Sort by step index
            steps.sort(key=lambda x: x[0])

            # CRITICAL FIX: Merge consecutive occurrences of the same cluster
            # This matches the paper's methodology and prevents self-loops
            merged_clusters = []
            for idx, cluster_id in steps:
                if not merged_clusters or merged_clusters[-1] != cluster_id:
                    merged_clusters.append(cluster_id)

            # Create edges between consecutive DISTINCT clusters
            for i in range(len(merged_clusters) - 1):
                cluster_i = merged_clusters[i]
                cluster_j = merged_clusters[i + 1]

                node_i = cluster_to_node_id[cluster_i]
                node_j = cluster_to_node_id[cluster_j]

                # Note: cluster_i != cluster_j guaranteed by merging above
                edge_key = (node_i, node_j)
                self.edge_visits[edge_key] += 1

                if self.graph.has_edge(node_i, node_j):
                    self.graph[node_i][node_j]["weight"] += 1
                else:
                    self.graph.add_edge(
                        node_i,
                        node_j,
                        weight=1.0,
                        metadata={"trajectory_ids": [traj_id]},
                    )

        logger.major(
            f"Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges"
        )

    def get_cluster_examples(self, n_clusters: int = 10) -> dict:
        """
        Get examples of clusters to show what steps were merged.

        :param n_clusters: Number of example clusters to return
        :return: Dict with cluster info
        """
        examples = []

        # Get clusters sorted by size
        cluster_sizes = [
            (node, self.graph.nodes[node].get("cluster_size", 1))
            for node in self.graph.nodes()
        ]
        cluster_sizes.sort(key=lambda x: x[1], reverse=True)

        for node_id, size in cluster_sizes[:n_clusters]:
            node_data = self.graph.nodes[node_id]

            # Find all steps in this cluster
            cluster_id = node_data["metadata"]["cluster_id"]
            member_steps = [
                s["content"]
                for s, cid in zip(self.all_steps, self._get_cluster_labels())
                if cid == cluster_id
            ]

            examples.append(
                {
                    "cluster_id": cluster_id,
                    "node_id": node_id,
                    "size": size,
                    "representative": node_data["content"],
                    "member_samples": member_steps[:5],  # Show up to 5 examples
                    "unique_trajectories": node_data["metadata"]["unique_trajectories"],
                }
            )

        return {"examples": examples, "total_clusters": len(cluster_sizes)}

    def _get_cluster_labels(self) -> list[int]:
        """Reconstruct cluster labels from graph."""
        # This is a workaround - in practice we'd store this
        labels = []
        for step in self.all_steps:
            # Find which cluster this step belongs to by checking graph nodes
            for node_id in self.graph.nodes():
                members = (
                    self.graph.nodes[node_id].get("metadata", {}).get("member_count", 0)
                )
                if members > 0:
                    # Simplified - would need better tracking in production
                    labels.append(int(node_id.split("_")[1]))
                    break
        return labels

    def build_graph(self, batch_size: int = 20):
        """Synchronous wrapper for build_graph_async."""
        return run_coroutine(self.build_graph_async(batch_size))

    # =========================================================================
    # Probability-Weighted Graph Construction and Motif Counting
    # =========================================================================

    def build_probability_weighted_graph(self) -> nx.DiGraph:
        """
        Build probability-weighted graph where edge weights = P(v|u).

        Edge weight from u to v = (# visits from u to v) / (# total visits to u)

        All edges with non-zero weight are included (no threshold).

        :return: DiGraph with probability-weighted edges
        """
        prob_graph = nx.DiGraph()

        # Add all nodes
        for node_id in self.graph.nodes():
            prob_graph.add_node(node_id, **self.graph.nodes[node_id])

        # Count total outgoing visits from each node
        node_outgoing_counts = {}
        for (u, v), count in self.edge_visits.items():
            if u not in node_outgoing_counts:
                node_outgoing_counts[u] = 0
            node_outgoing_counts[u] += count

        # Add probability-weighted edges
        for (u, v), count in self.edge_visits.items():
            if count > 0:  # Include all non-zero edges
                prob = count / node_outgoing_counts[u]
                prob_graph.add_edge(u, v, weight=prob, visit_count=count)

        logger.major(
            f"Built probability-weighted graph: {prob_graph.number_of_nodes()} nodes, "
            f"{prob_graph.number_of_edges()} edges"
        )

        return prob_graph

    def compute_probability_weighted_metrics(
        self, gamma: float = 0.985, n_iterations: int = 100
    ) -> dict:
        """
        Compute graph metrics using probability-weighted motif counting.

        This implements the new triangle-counting methodology with:
        - Discount factor γ applied to all edges
        - Iterative matrix computation: W_{n+1} := (I + W_n) × W_n
        - Multiple probability distributions (starting, projected, empirical)
        - New formulas for diamond, V, and Λ counts

        :param gamma: Discount factor (default 0.985)
        :param n_iterations: Number of iterations for matrix computation (default 100)
        :return: Dictionary of metrics
        """
        logger.major(
            f"\nComputing probability-weighted metrics (γ={gamma}, n={n_iterations})..."
        )

        # Build probability-weighted graph
        prob_graph = self.build_probability_weighted_graph()

        # Get node list for consistent indexing
        nodes = list(prob_graph.nodes())
        n = len(nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}

        logger.major(f"Building weight matrix W_1 ({n}×{n})...")

        # Build initial weight matrix W_1 with discount factor
        W = np.zeros((n, n))
        for u, v, data in prob_graph.edges(data=True):
            i, j = node_to_idx[u], node_to_idx[v]
            W[i, j] = data["weight"] * gamma  # Apply discount factor

        # Verify initial matrix properties
        row_sums = W.sum(axis=1)
        logger.major(f"W_1 row sum range: [{row_sums.min():.6f}, {row_sums.max():.6f}]")

        # Iteratively compute W_n using the corrected recurrence:
        # U_1 := W_1
        # U_{n+1} := U_n × U_n
        # W_{n+1} := (I + U_n) × W_n
        logger.major(f"Iterating matrix computation for {n_iterations} iterations...")
        I = np.eye(n)
        U = W.copy()  # U_1 = W_1

        for iteration in tqdm(range(n_iterations), desc="Matrix iterations"):
            # Check for overflow/NaN before continuing
            if (
                np.any(np.isnan(W))
                or np.any(np.isinf(W))
                or np.any(np.isnan(U))
                or np.any(np.isinf(U))
            ):
                logger.major(
                    f"WARNING: Numerical instability detected at iteration {iteration}. "
                    f"Stopping early."
                )
                break

            # Update: W_{n+1} = (I + U_n) × W_n
            W_new = (I + U) @ W

            # Update: U_{n+1} = U_n × U_n
            U = U @ U

            W = W_new

        logger.major(f"Matrix W_{n_iterations} computed")

        # Check for NaN/Inf in final matrix
        if np.any(np.isnan(W)) or np.any(np.isinf(W)):
            raise ValueError(
                f"Matrix contains NaN or Inf values after {n_iterations} iterations. "
                f"This indicates numerical overflow. Consider using fewer iterations or "
                f"a larger discount factor (current γ={gamma})."
            )

        # Verify sum of entries
        # With the corrected recurrence, W converges to sum ≈ |V| × γ/(1-γ)
        total_sum = W.sum()
        expected_sum = n * gamma / (1 - gamma)
        sum_error = abs(total_sum - expected_sum) / expected_sum

        logger.major(
            f"W_{n_iterations} sum: {total_sum:.2f}, expected: {expected_sum:.2f}, error: {sum_error:.6f}"
        )

        if sum_error > 0.01:  # 1% tolerance
            raise ValueError(
                f"W_{n_iterations} sum validation failed: got {total_sum:.2f}, "
                f"expected {expected_sum:.2f} (error: {sum_error:.2%})"
            )

        # Compute W' = W × W
        logger.major(
            f"Computing W'_{n_iterations} = W_{n_iterations} × W_{n_iterations}..."
        )
        W_prime = W @ W

        # =====================================================================
        # Compute probability distributions
        # =====================================================================

        logger.major("Computing probability distributions...")

        # (a) Empirical starting distribution f
        # Probability of starting at each node
        trajectory_steps = {}
        for step in self.all_steps:
            traj_id = step["trajectory_id"]
            if traj_id not in trajectory_steps:
                trajectory_steps[traj_id] = []
            trajectory_steps[traj_id].append(step)

        # Sort each trajectory by step_index
        for traj_id in trajectory_steps:
            trajectory_steps[traj_id].sort(key=lambda s: s["step_index"])

        # Count first nodes (need to map steps to cluster nodes)
        # Rebuild step-to-cluster mapping
        step_to_cluster = {}
        for node_id in self.graph.nodes():
            metadata = self.graph.nodes[node_id].get("metadata", {})
            cluster_id = metadata.get("cluster_id")
            member_steps = metadata.get("member_steps", [])
            if cluster_id is not None:
                for member in member_steps:
                    key = (member["trajectory_id"], member["step_idx"])
                    step_to_cluster[key] = node_id

        starting_counts = np.zeros(n)
        for traj_id, steps in trajectory_steps.items():
            if steps:
                first_step = steps[0]
                key = (first_step["trajectory_id"], first_step["step_index"])
                if key in step_to_cluster:
                    node_id = step_to_cluster[key]
                    idx = node_to_idx[node_id]
                    starting_counts[idx] += 1

        logger.major(
            f"Starting counts: {starting_counts.sum()}/{len(trajectory_steps)} trajectories mapped"
        )

        if starting_counts.sum() == 0:
            logger.major("WARNING: No starting nodes found, using uniform distribution")
            starting_counts = np.ones(n)

        f = starting_counts / starting_counts.sum()

        # (b) Projected anypoint distribution g = f^T · (I + W), normalized
        g = f @ (I + W)
        g = g / g.sum()

        # (c) Empirical anypoint distribution h
        # Number of visits to each node / total steps
        visit_counts = np.zeros(n)
        for node_id in nodes:
            idx = node_to_idx[node_id]
            visit_counts[idx] = self.node_visits.get(node_id, 0)

        h = visit_counts / visit_counts.sum()

        # Verify all distributions sum to 1
        logger.major(
            f"Distribution sums: f={f.sum():.6f}, g={g.sum():.6f}, h={h.sum():.6f}"
        )
        assert abs(f.sum() - 1.0) < 1e-6, f"f does not sum to 1: {f.sum()}"
        assert abs(g.sum() - 1.0) < 1e-6, f"g does not sum to 1: {g.sum()}"
        assert abs(h.sum() - 1.0) < 1e-6, f"h does not sum to 1: {h.sum()}"

        # Compute distance metrics between g and h
        from scipy.stats import pearsonr
        from sklearn.metrics.pairwise import cosine_similarity

        cosine_sim = cosine_similarity([g], [h])[0, 0]

        # Mean entry-wise relative error (avoiding division by zero)
        mask = h > 1e-10
        relative_errors = np.abs(g[mask] - h[mask]) / h[mask]
        mean_relative_error = relative_errors.mean()

        # Correlation coefficient
        correlation, _ = pearsonr(g, h)

        logger.major(
            f"g vs h: cosine={cosine_sim:.6f}, rel_error={mean_relative_error:.6f}, corr={correlation:.6f}"
        )

        # =====================================================================
        # Compute motif counts
        # =====================================================================

        logger.major("Computing motif counts...")

        diamond_count_outgoing = 0.0
        v_count = 0.0
        diamond_count_incoming = 0.0
        lambda_count = 0.0

        # (iv) For outgoing destinations of each node (row) i
        logger.major("Computing outgoing-based counts...")
        for i in tqdm(range(n), desc="Outgoing nodes"):
            # Verify row sum ≈ γ / (1 - γ)
            row_sum = W[i, :].sum()
            expected_row_sum = gamma / (1 - gamma)
            row_error = abs(row_sum - expected_row_sum) / expected_row_sum

            if row_error > 0.01:  # 1% tolerance
                raise ValueError(
                    f"Row {i} sum validation failed: got {row_sum:.6f}, "
                    f"expected {expected_row_sum:.6f} (error: {row_error:.2%})"
                )

            # Diamond count: g[i]^2 * sum_j(W'[i,j]^2)
            diamond_count_outgoing += (g[i] ** 2) * (W_prime[i, :] ** 2).sum()

            # V-count: g[i]^2 * ((γ / (1 - γ))^2 - sum_j(W[i,j]^2))
            v_count += (g[i] ** 2) * ((gamma / (1 - gamma)) ** 2 - (W[i, :] ** 2).sum())

        # (v) For incoming sources of each node (column) j
        logger.major("Computing incoming-based counts...")
        for j in tqdm(range(n), desc="Incoming nodes"):
            # Compute weight vectors s[i] = g[i] * W[i,j] and s'[i] = g[i] * W'[i,j]
            s = g * W[:, j]
            s_prime = g * W_prime[:, j]

            # Diamond count: sum_i(s'[i]^2)
            diamond_count_incoming += (s_prime**2).sum()

            # Λ-count: (sum_i(s[i]))^2 - sum_i(s[i]^2)
            lambda_count += (s.sum() ** 2) - (s**2).sum()

        # (vi) Verify diamond counts are approximately equal
        diamond_error = (
            abs(diamond_count_outgoing - diamond_count_incoming)
            / diamond_count_outgoing
        )
        logger.major(
            f"Diamond counts: outgoing={diamond_count_outgoing:.2f}, "
            f"incoming={diamond_count_incoming:.2f}, error={diamond_error:.6f}"
        )

        if diamond_error > 0.01:  # 1% tolerance
            logger.major(
                f"WARNING: Diamond count mismatch exceeds 1% tolerance (error: {diamond_error:.2%})"
            )

        # Use average of two diamond counts
        diamond_count = (diamond_count_outgoing + diamond_count_incoming) / 2.0

        # =====================================================================
        # Normalization and final metrics
        # =====================================================================

        W_sum = W.sum()

        log_diamond = np.log(diamond_count)
        log_v = np.log(v_count)
        log_lambda = np.log(lambda_count)

        # Log-linear metrics
        convergence_log_linear = log_lambda - log_v
        locality_log_linear = log_diamond - (log_v + log_lambda)

        # Log-log metrics
        convergence_log_log = np.log(np.abs(log_lambda)) - np.log(np.abs(log_v))
        locality_log_log = np.log(np.abs(log_v + log_lambda)) - np.log(
            np.abs(log_diamond)
        )

        logger.major(
            f"Probability-weighted metrics:\n"
            f"  Diamond (raw): {diamond_count:.2f}\n"
            f"  V (raw): {v_count:.2f}\n"
            f"  Λ (raw): {lambda_count:.2f}\n"
            f"  Convergence (log-linear): {convergence_log_linear:.6f}\n"
            f"  Locality (log-linear): {locality_log_linear:.6f}\n"
            f"  Convergence (log-log): {convergence_log_log:.6f}\n"
            f"  Locality (log-log): {locality_log_log:.6f}"
        )

        return {
            "method": "probability_weighted",
            "gamma": gamma,
            "n_iterations": n_iterations,
            # Raw counts
            "diamond_count_raw": float(diamond_count),
            "v_count_raw": float(v_count),
            "lambda_count_raw": float(lambda_count),
            # Diamond verification
            "diamond_count_outgoing": float(diamond_count_outgoing),
            "diamond_count_incoming": float(diamond_count_incoming),
            "diamond_count_error": float(diamond_error),
            # Log values
            "log_diamond": float(log_diamond),
            "log_v": float(log_v),
            "log_lambda": float(log_lambda),
            # Final metrics - log-linear
            "convergence_log_linear": float(convergence_log_linear),
            "locality_log_linear": float(locality_log_linear),
            # Final metrics - log-log
            "convergence_log_log": float(convergence_log_log),
            "locality_log_log": float(locality_log_log),
            # Backward compatibility (keep old names pointing to log-linear)
            "convergence_metric": float(convergence_log_linear),
            "locality_metric": float(locality_log_linear),
            # Distribution comparison
            "distribution_cosine_similarity": float(cosine_sim),
            "distribution_mean_relative_error": float(mean_relative_error),
            "distribution_correlation": float(correlation),
            # Validation
            "W_sum": float(W_sum),
            "W_sum_expected": float(expected_sum),
            "W_sum_error": float(sum_error),
        }
