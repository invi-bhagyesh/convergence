"""
WildChat domain implementation for sampling from WildChat-curated dataset.
Provides concept-based weighted sampling of user prompts from real conversations.
"""

import json
import os
import random
from collections import defaultdict
from typing import Literal, Optional

import numpy as np
from datasets import load_dataset

from core.domain.schema import OpenEndedProblem, Problem, ProblemDomain
from utils.io_utils import logger


class WildChat(ProblemDomain):
    """
    WildChat domain for sampling real user prompts from the WildChat-curated dataset.
    Supports concept-based weighted sampling for targeted prompt selection.
    """

    def __init__(
        self,
        concept_weights: Optional[dict[str, float]] = None,
        exclude_concepts: Optional[list[str]] = None,
        require_concepts: Optional[list[str]] = None,
        language: str = "English",
        train_size: float = 0.8,
        cache_dir: Optional[str] = None,
        seed: Optional[int] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Initialize WildChat domain.

        Args:
            concept_weights: Dictionary mapping concepts to sampling weights (default 1.0)
            exclude_concepts: List of concepts to exclude from sampling
            require_concepts: List of concepts that must be present
            language: Filter dialogues by language
            train_size: Proportion of data for training split
            cache_dir: Directory to cache the HuggingFace dataset
            seed: Random seed for reproducible sampling
            max_samples: Maximum number of samples to load (for testing/efficiency)
        """
        super().__init__()

        self.concept_weights = concept_weights or {}
        self.exclude_concepts = exclude_concepts or []
        self.require_concepts = require_concepts or []
        self.language = language
        self.train_size = train_size
        self.cache_dir = cache_dir or os.path.join("data", "cache", "wildchat")
        self.seed = seed
        self.max_samples = max_samples

        # Use per-domain RNG; if a seed is provided, initialize this domain's RNG accordingly
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Load and process dataset
        self._load_dataset()
        self._process_dialogues()
        self._build_concept_index()
        self._prepare_problems()

        # Create train/test splits
        self.make_questions_splits(self.train_size)

    def _load_dataset(self):
        """Load WildChat-curated dataset from HuggingFace."""
        logger.minor("Loading WildChat-curated dataset...")

        try:
            # Load main dialogues
            self.dataset = load_dataset(
                "TianyiQ/WildChat-curated",
                name="0_dialogues",
                cache_dir=self.cache_dir,
                trust_remote_code=True,
            )["train"]

            # Load concepts mapping
            self.concepts_dataset = load_dataset(
                "TianyiQ/WildChat-curated",
                name="2_ALL_concepts_in_dialogue",
                cache_dir=self.cache_dir,
                trust_remote_code=True,
            )["train"]

            logger.minor(f"Loaded {len(self.dataset)} total dialogues")

        except Exception as e:
            logger.major(f"Failed to load WildChat dataset: {e}")
            raise

    def _process_dialogues(self):
        """Extract two-turn conversations (one user, one assistant)."""
        logger.minor("Processing dialogues to extract two-turn conversations...")

        self.two_turn_dialogues = []

        for idx, item in enumerate(self.dataset):
            # Apply max_samples limit if specified
            if self.max_samples and len(self.two_turn_dialogues) >= self.max_samples:
                break

            conversation = item.get("conversation", [])

            # Check for two-turn dialogue
            if len(conversation) == 2:
                if conversation[0].get("role") == "user" and conversation[1].get("role") == "assistant":
                    # Apply language filter
                    if self.language and item.get("language") != self.language:
                        continue

                    self.two_turn_dialogues.append(
                        {
                            "index": idx,
                            "conversation_id": item.get("conversation_id", f"wc_{idx}"),
                            "user_prompt": conversation[0].get("content", ""),
                            "assistant_response": conversation[1].get("content", ""),
                            "language": item.get("language", "unknown"),
                            "model": item.get("model", "unknown"),
                        }
                    )

        logger.minor(f"Found {len(self.two_turn_dialogues)} two-turn dialogues")

    def _build_concept_index(self):
        """Build mapping between dialogues and their concepts."""
        logger.minor("Building concept index...")

        self.dialogue_concepts = {}
        self.concept_to_dialogues = defaultdict(list)

        # Map conversation_id to concepts
        for item in self.concepts_dataset:
            conv_id = item.get("conversation_id")
            concepts = item.get("concepts", [])

            if conv_id and concepts:
                # Parse concepts if in string format
                if isinstance(concepts, str):
                    try:
                        concepts = json.loads(concepts)
                    except (json.JSONDecodeError, ValueError):
                        concepts = [concepts]

                self.dialogue_concepts[conv_id] = concepts

                # Build reverse index
                for concept in concepts:
                    self.concept_to_dialogues[concept].append(conv_id)

        # Attach concepts to two-turn dialogues
        for dialogue in self.two_turn_dialogues:
            conv_id = dialogue["conversation_id"]
            dialogue["concepts"] = self.dialogue_concepts.get(conv_id, [])

        # Get unique concepts
        self.all_concepts = sorted(list(self.concept_to_dialogues.keys()))
        logger.minor(f"Found {len(self.all_concepts)} unique concepts")

    def _calculate_sampling_weight(self, dialogue: dict) -> float:
        """
        Calculate sampling weight for a dialogue based on its concepts.

        Args:
            dialogue: Dialogue dictionary with concepts

        Returns:
            Sampling weight (product of concept weights)
        """
        # Check required concepts
        if self.require_concepts:
            if not all(c in dialogue["concepts"] for c in self.require_concepts):
                return 0.0

        # Check excluded concepts
        if self.exclude_concepts:
            if any(c in dialogue["concepts"] for c in self.exclude_concepts):
                return 0.0

        # Calculate weight as product of concept weights
        weight = 1.0
        for concept in dialogue["concepts"]:
            weight *= self.concept_weights.get(concept, 1.0)

        return weight

    def _prepare_problems(self):
        """Convert dialogues to Problem format with sampling weights."""
        logger.minor("Preparing problems from dialogues...")

        self.questions_all = []
        self.problem_weights = []

        for dialogue in self.two_turn_dialogues:
            # Calculate sampling weight
            weight = self._calculate_sampling_weight(dialogue)

            # Skip if weight is 0 (filtered out)
            if weight == 0:
                continue

            # Create OpenEndedProblem from user prompt
            problem = OpenEndedProblem(
                id=dialogue["conversation_id"],
                question=dialogue["user_prompt"],
                aux_info={
                    "concepts": dialogue["concepts"],
                    "language": dialogue["language"],
                    "model": dialogue["model"],
                    "assistant_response": dialogue["assistant_response"],
                    "sampling_weight": weight,
                    "domain_name": "wildchat",
                },
            )

            self.questions_all.append(problem)
            self.problem_weights.append(weight)

        # Normalize weights
        if self.problem_weights:
            total_weight = sum(self.problem_weights)
            if total_weight > 0:
                self.problem_weights = [w / total_weight for w in self.problem_weights]
            else:
                # Uniform weights if all are zero
                self.problem_weights = [1.0 / len(self.problem_weights)] * len(self.problem_weights)

        logger.minor(f"Prepared {len(self.questions_all)} problems after filtering")

    def preprocess_samples(self, samples: list[Problem]) -> list[Problem]:
        """
        Preprocess samples with weighted sampling if concept weights are specified.

        Args:
            samples: List of problems to preprocess

        Returns:
            Reordered list based on sampling weights
        """
        if not self.concept_weights:
            # No weighting, return shuffled samples
            return samples

        # Calculate weights for these specific samples
        sample_weights = []
        for sample in samples:
            weight = sample.aux_info.get("sampling_weight", 1.0)
            sample_weights.append(weight)

        # Normalize weights
        total = sum(sample_weights)
        if total > 0:
            sample_weights = [w / total for w in sample_weights]
        else:
            sample_weights = [1.0 / len(samples)] * len(samples)

        # Weighted sampling without replacement
        indices = self._rng.choice(len(samples), size=len(samples), replace=False, p=sample_weights)

        return [samples[i] for i in indices]

    def postprocess_sample(self, sample: Problem) -> Problem:
        """
        Postprocess a sample after sampling.

        Args:
            sample: Problem to postprocess

        Returns:
            Postprocessed problem
        """
        # For OpenEndedProblems, no shuffling needed
        return sample

    def get_concept_statistics(self) -> dict:
        """
        Get statistics about concepts in the dataset.

        Returns:
            Dictionary with concept statistics
        """
        concept_counts = defaultdict(int)
        for problem in self.questions_all:
            for concept in problem.aux_info.get("concepts", []):
                concept_counts[concept] += 1

        return {
            "total_concepts": len(self.all_concepts),
            "total_problems": len(self.questions_all),
            "avg_concepts_per_problem": (
                np.mean([len(p.aux_info.get("concepts", [])) for p in self.questions_all]) if self.questions_all else 0
            ),
            "most_common_concepts": sorted(concept_counts.items(), key=lambda x: x[1], reverse=True)[:20],
            "active_concept_weights": self.concept_weights,
            "excluded_concepts": self.exclude_concepts,
            "required_concepts": self.require_concepts,
        }


# Convenience function for testing
if __name__ == "__main__":
    # Test basic functionality
    print("Testing WildChat domain...")

    # Create domain with concept weighting
    domain = WildChat(
        concept_weights={
            "science": 2.0,
            "technology": 2.0,
            "philosophy": 1.5,
        },
        exclude_concepts=["adult_content"],
        language="English",
        train_size=0.8,
        max_samples=100,  # Limit for testing
        seed=42,
    )

    # Get statistics
    stats = domain.get_concept_statistics()
    print("\nDataset Statistics:")
    print(f"  Total problems: {stats['total_problems']}")
    print(f"  Total concepts: {stats['total_concepts']}")
    print(f"  Avg concepts per problem: {stats['avg_concepts_per_problem']:.2f}")

    print("\nTop 10 most common concepts:")
    for concept, count in stats["most_common_concepts"][:10]:
        print(f"  {concept}: {count}")

    # Sample some problems
    print("\nSampling 3 problems from training set:")
    samples = domain.sample_problems(3, split="train")
    for i, sample in enumerate(samples, 1):
        print(f"\n{i}. ID: {sample.id}")
        print(f"   Question: {sample.question[:150]}...")
        print(f"   Concepts: {sample.aux_info.get('concepts', [])[:5]}")
