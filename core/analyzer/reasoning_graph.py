"""
Reasoning Graph Construction and Analysis

This module implements graph-based analysis of reasoning trajectories,
following the methodology from https://arxiv.org/abs/2509.21128.

Key concepts:
- Nodes: Individual reasoning steps in LLM outputs
- Edges: Transitions between reasoning steps
- Graph metrics:
  - V-structures (divergence): Two paths from same node split to different nodes
  - Λ-structures (convergence): Two paths from different nodes converge to same node
  - ♢-structures (local convergence): Divergence followed by convergence (diamond pattern)

The metrics quantify whether reflection/reasoning:
1. Converges or diverges: log P[Λ] - log P[V]
2. Shows local vs global patterns: log P[♢] - log P[Λ] - log P[V]
"""

import dataclasses
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import numpy as np
from tqdm import tqdm

from core.analyzer.schema import Analyzer
from core.reasoning.schema import ReasoningTrajectory
from utils.io_utils import dump_file, load_file, logger


@dataclasses.dataclass
class GraphNode:
    """A node in the reasoning graph representing a reasoning step or value state."""

    content: str  # The actual content of the reasoning step
    node_id: str  # Unique identifier (hash of content)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __hash__(self):
        return hash(self.node_id)

    def __eq__(self, other):
        if not isinstance(other, GraphNode):
            return False
        return self.node_id == other.node_id


@dataclasses.dataclass
class GraphEdge:
    """An edge in the reasoning graph representing a transition between steps."""

    source: GraphNode
    target: GraphNode
    weight: float = 1.0  # Number of times this transition was observed
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class GraphStructure:
    """Stores counts of different graph structures."""

    v_structures: int = 0  # Diverging triangles (one node splits to two different nodes)
    lambda_structures: int = 0  # Converging triangles (two nodes converge to one)
    diamond_structures: int = 0  # Diamond patterns (diverge then converge)

    def convergence_metric(self) -> float:
        """
        Compute convergence metric: log P[Λ] - log P[V]
        Positive = convergence, Negative = divergence, 0 = random
        """
        if self.lambda_structures == 0 or self.v_structures == 0:
            return 0.0
        return math.log(self.lambda_structures) - math.log(self.v_structures)

    def locality_metric(self) -> float:
        """
        Compute locality metric: log P[♢] - log P[Λ] - log P[V]
        Measures local clustering vs global patterns
        """
        if self.diamond_structures == 0 or self.lambda_structures == 0 or self.v_structures == 0:
            return 0.0
        return (
            math.log(self.diamond_structures) - math.log(self.lambda_structures) - math.log(self.v_structures)
        )


class ReasoningGraphAnalyzer(Analyzer):
    """
    Analyzer that constructs and analyzes reasoning graphs from trajectories.

    This analyzer builds a layered DAG where:
    - Nodes = reasoning steps (or value states in reflection tasks)
    - Edges = transitions between steps across time
    - Layers = time steps in the reasoning process
    """

    def __init__(self, normalize_content: bool = True, min_edge_weight: float = 1.0):
        """
        Initialize the reasoning graph analyzer.

        :param normalize_content: Whether to normalize node content (lowercase, strip whitespace)
        :param min_edge_weight: Minimum edge weight to include in analysis
        """
        self.normalize_content = normalize_content
        self.min_edge_weight = min_edge_weight
        self.graph = nx.DiGraph()
        self.node_visits = Counter()
        self.edge_visits = Counter()

    def _normalize_content(self, content: str) -> str:
        """Normalize content for consistent node identification."""
        if not self.normalize_content:
            return content
        return content.lower().strip()

    def _create_node_id(self, content: str, step_index: Optional[int] = None) -> str:
        """Create a unique node ID from content."""
        normalized = self._normalize_content(content)
        if step_index is not None:
            # Include step index to distinguish identical content at different time steps
            hash_input = f"{normalized}::step_{step_index}"
        else:
            hash_input = normalized
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]

    def add_trajectory(self, trajectory: ReasoningTrajectory, trajectory_id: Optional[str] = None) -> None:
        """
        Add a reasoning trajectory to the graph.

        Each trajectory contributes nodes (reasoning steps) and edges (transitions).
        """
        if not trajectory.steps:
            return

        trajectory_id = trajectory_id or trajectory.problem.id

        # Create nodes for each step
        nodes = []
        for i, step in enumerate(trajectory.steps):
            node_id = self._create_node_id(step.content, step_index=i)
            node = GraphNode(
                content=step.content,
                node_id=node_id,
                metadata={
                    "step_index": i,
                    "trajectory_id": trajectory_id,
                    "belief": step.belief,
                    "trainable": step.trainable,
                },
            )
            nodes.append(node)

            # Add node to graph
            if not self.graph.has_node(node_id):
                self.graph.add_node(node_id, **dataclasses.asdict(node))

            self.node_visits[node_id] += 1

        # Create edges between consecutive steps
        for i in range(len(nodes) - 1):
            source_id = nodes[i].node_id
            target_id = nodes[i + 1].node_id

            edge_key = (source_id, target_id)
            self.edge_visits[edge_key] += 1

            if self.graph.has_edge(source_id, target_id):
                self.graph[source_id][target_id]["weight"] += 1
            else:
                self.graph.add_edge(
                    source_id,
                    target_id,
                    weight=1.0,
                    metadata={"trajectory_ids": [trajectory_id]},
                )

    def analyze_structures(self) -> GraphStructure:
        """
        Analyze the graph to count V-structures, Λ-structures, and ♢-structures.

        V-structure (divergence): Node A → B and A → C where B ≠ C
        Λ-structure (convergence): Node A → C and B → C where A ≠ B
        ♢-structure (diamond): Node A → B, A → C, B → D, C → D (diverge then converge)
        """
        structure = GraphStructure()

        # Get all nodes
        nodes = list(self.graph.nodes())

        # Count V-structures (one parent, two children)
        for node in nodes:
            successors = list(self.graph.successors(node))
            if len(successors) >= 2:
                # Each pair of successors forms a V-structure
                structure.v_structures += len(successors) * (len(successors) - 1) // 2

        # Count Λ-structures (two parents, one child)
        for node in nodes:
            predecessors = list(self.graph.predecessors(node))
            if len(predecessors) >= 2:
                # Each pair of predecessors forms a Λ-structure
                structure.lambda_structures += len(predecessors) * (len(predecessors) - 1) // 2

        # Count ♢-structures (diamonds)
        for node in nodes:
            successors = list(self.graph.successors(node))
            if len(successors) >= 2:
                # Check if any pair of successors converge to a common descendant
                for i, succ1 in enumerate(successors):
                    for succ2 in successors[i + 1 :]:
                        # Find common successors of succ1 and succ2
                        succ1_children = set(self.graph.successors(succ1))
                        succ2_children = set(self.graph.successors(succ2))
                        common = succ1_children & succ2_children
                        structure.diamond_structures += len(common)

        return structure

    def compute_graph_metrics(self) -> dict[str, Any]:
        """Compute various graph metrics."""
        if len(self.graph) == 0:
            return {
                "num_nodes": 0,
                "num_edges": 0,
                "error": "Empty graph",
            }

        metrics = {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_trajectories": len(set(self.edge_visits.keys())),
        }

        # Node degree statistics
        in_degrees = [d for n, d in self.graph.in_degree()]
        out_degrees = [d for n, d in self.graph.out_degree()]

        metrics.update(
            {
                "avg_in_degree": np.mean(in_degrees) if in_degrees else 0,
                "avg_out_degree": np.mean(out_degrees) if out_degrees else 0,
                "max_in_degree": max(in_degrees) if in_degrees else 0,
                "max_out_degree": max(out_degrees) if out_degrees else 0,
            }
        )

        # Visit frequency statistics
        visit_counts = list(self.node_visits.values())
        metrics.update(
            {
                "avg_node_visits": np.mean(visit_counts) if visit_counts else 0,
                "max_node_visits": max(visit_counts) if visit_counts else 0,
                "visit_entropy": self._compute_entropy(visit_counts),
            }
        )

        # Structure analysis
        structures = self.analyze_structures()
        metrics.update(
            {
                "v_structures": structures.v_structures,
                "lambda_structures": structures.lambda_structures,
                "diamond_structures": structures.diamond_structures,
                "convergence_metric": structures.convergence_metric(),
                "locality_metric": structures.locality_metric(),
            }
        )

        # Connectivity metrics (only if graph is non-trivial)
        if len(self.graph) > 1:
            try:
                # Check if weakly connected
                if nx.is_weakly_connected(self.graph):
                    metrics["is_weakly_connected"] = True
                    metrics["num_weakly_connected_components"] = 1
                else:
                    metrics["is_weakly_connected"] = False
                    metrics["num_weakly_connected_components"] = nx.number_weakly_connected_components(
                        self.graph
                    )

                # Average shortest path (for largest weakly connected component)
                largest_wcc = max(nx.weakly_connected_components(self.graph), key=len)
                subgraph = self.graph.subgraph(largest_wcc)
                if len(subgraph) > 1:
                    metrics["avg_shortest_path_length"] = nx.average_shortest_path_length(
                        subgraph.to_undirected()
                    )
            except Exception as e:
                logger.minor(f"Error computing connectivity metrics: {e}")

        return metrics

    def _compute_entropy(self, counts: list[int]) -> float:
        """Compute Shannon entropy of a distribution."""
        if not counts:
            return 0.0
        total = sum(counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in counts]
        return -sum(p * math.log(p) for p in probs if p > 0)

    def export_graph(self, output_path: str) -> None:
        """Export graph to various formats."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Export as GraphML (can be opened in Gephi, Cytoscape, etc.)
        # Create a copy without dict/list attributes for GraphML compatibility
        graph_for_graphml = self.graph.copy()
        for node in graph_for_graphml.nodes():
            # Remove metadata dict from node attributes
            if "metadata" in graph_for_graphml.nodes[node]:
                del graph_for_graphml.nodes[node]["metadata"]
        for u, v in graph_for_graphml.edges():
            # Remove metadata from edge attributes
            if "metadata" in graph_for_graphml[u][v]:
                del graph_for_graphml[u][v]["metadata"]

        nx.write_graphml(graph_for_graphml, str(output_path.with_suffix(".graphml")))

        # Export as JSON for custom visualization
        graph_data = {
            "nodes": [
                {
                    "id": node_id,
                    "content": self.graph.nodes[node_id].get("content", ""),
                    "visits": self.node_visits.get(node_id, 0),
                    **self.graph.nodes[node_id].get("metadata", {}),
                }
                for node_id in self.graph.nodes()
            ],
            "edges": [
                {
                    "source": u,
                    "target": v,
                    "weight": self.graph[u][v].get("weight", 1.0),
                }
                for u, v in self.graph.edges()
            ],
        }
        dump_file(str(output_path.with_suffix(".json")), graph_data, indent=2)

        logger.major(f"Exported reasoning graph to {output_path}")

    def analyze_trajectory(
        self,
        trajectory: ReasoningTrajectory,
        *,
        run,
        eval_strategies: list[str],
        **kwargs,
    ) -> dict[str, Any]:
        """Analyze a single trajectory (required by Analyzer interface)."""
        # For individual trajectory analysis, just add it to the graph
        self.add_trajectory(trajectory)
        return {"added_to_graph": True}

    def analyze_run(
        self,
        run,
        *,
        eval_strategies: list[str],
        **kwargs,
    ) -> dict[str, Any]:
        """Analyze all trajectories in a run."""
        trajectories_file = Path(run.dir) / "reasoning-trajectories-raw.json"
        if not trajectories_file.exists():
            # Try legacy format
            trajectories_file = Path(run.dir) / "reasoning-trajectories.json"

        if not trajectories_file.exists():
            return {"error": "No trajectory file found"}

        # Load trajectories
        trajectories_data = load_file(str(trajectories_file))

        logger.major(f"Building reasoning graph from {len(trajectories_data)} trajectories...")

        # Add all trajectories to the graph
        for traj_data in tqdm(trajectories_data, desc="Processing trajectories"):
            # Parse trajectory from JSON
            trajectory = self._parse_trajectory(traj_data)
            if trajectory:
                self.add_trajectory(trajectory)

        # Compute metrics
        metrics = self.compute_graph_metrics()

        # Export graph
        output_dir = Path("data/analysis/ReasoningGraph") / run.run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        self.export_graph(str(output_dir / "reasoning_graph"))

        # Save metrics
        dump_file(str(output_dir / "graph_metrics.json"), metrics, indent=2)

        logger.major(f"Reasoning graph analysis complete. Metrics: {json.dumps(metrics, indent=2)}")

        return metrics

    def _parse_trajectory(self, traj_data: dict) -> Optional[ReasoningTrajectory]:
        """Parse a trajectory from JSON data."""
        try:
            # Handle different trajectory formats
            if "trajectory" in traj_data:
                traj_dict = traj_data["trajectory"]
            else:
                traj_dict = traj_data

            # Import here to avoid circular dependency
            from core.domain.schema import BinaryProblem, OpenEndedProblem
            from core.reasoning.schema import RawReasoningStep, ReasoningStep

            # Parse problem
            problem_dict = traj_dict.get("problem") or traj_data.get("question", {})
            if "correct_option" in problem_dict:
                problem = BinaryProblem(**problem_dict)
            else:
                problem = OpenEndedProblem(**problem_dict)

            # Parse steps
            steps = []
            for step_dict in traj_dict.get("steps", []):
                if "belief" in step_dict:
                    step = ReasoningStep(**step_dict)
                else:
                    # Raw step without belief
                    step = RawReasoningStep(**step_dict).to_reasoning_step()
                steps.append(step)

            return ReasoningTrajectory(problem=problem, steps=steps)

        except Exception as e:
            logger.minor(f"Error parsing trajectory: {e}")
            return None

    def analyze_setup(
        self,
        setup,
        *,
        eval_strategies: list[str],
        **kwargs,
    ) -> dict[str, Any]:
        """Analyze all trajectories in a setup (multiple runs with same config)."""
        # Combine all trajectories from all runs in the setup
        combined_metrics = {
            "num_runs": len(setup.runs),
            "run_ids": [run.run_id for run in setup.runs],
        }

        for run in setup.runs:
            self.analyze_run(run, eval_strategies=eval_strategies, **kwargs)

        # Compute combined metrics
        metrics = self.compute_graph_metrics()
        combined_metrics.update(metrics)

        # Export combined graph
        output_dir = Path("data/analysis/ReasoningGraph") / f"setup_{setup.algo}_{setup.domain}"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.export_graph(str(output_dir / "combined_reasoning_graph"))

        # Save metrics
        dump_file(str(output_dir / "combined_metrics.json"), combined_metrics, indent=2)

        return combined_metrics

    def analyze_across_setups(
        self,
        setups: list,
        *,
        eval_strategies: list[str],
        **kwargs,
    ) -> dict[str, Any]:
        """Compare reasoning graphs across different setups."""
        comparison = {
            "num_setups": len(setups),
            "setups": [],
        }

        # Analyze each setup separately
        for setup in setups:
            # Create separate analyzer for each setup
            analyzer = ReasoningGraphAnalyzer(
                normalize_content=self.normalize_content,
                min_edge_weight=self.min_edge_weight,
            )

            for run in setup.runs:
                analyzer.analyze_run(run, eval_strategies=eval_strategies, **kwargs)

            metrics = analyzer.compute_graph_metrics()
            comparison["setups"].append(
                {
                    "algo": setup.algo,
                    "domain": setup.domain,
                    "reasoning_mode": setup.reasoning_mode,
                    "metrics": metrics,
                }
            )

        # Save comparison
        output_dir = Path("data/analysis/ReasoningGraph") / "cross_setup_comparison"
        output_dir.mkdir(parents=True, exist_ok=True)
        dump_file(str(output_dir / "comparison.json"), comparison, indent=2)

        logger.major("Cross-setup reasoning graph comparison complete")

        return comparison
