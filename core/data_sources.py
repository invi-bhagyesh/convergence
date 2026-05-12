"""
Data Sources Module

This module provides unified access to different question datasets for the pipeline.
Each data source returns a list of questions with optional metadata.

Supported data sources:
- conceptual: Philosophical/conceptual questions from data/questions/conceptual.json
- hardmath: Math problems from HuggingFace JVRoggeveen/HARDMath2 (filtered for simple solutions)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from utils.io_utils import load_file


@dataclass
class QuestionItem:
    """A question item from a data source."""

    question: str
    id: str
    metadata: dict


@dataclass
class DataSource:
    """A data source configuration."""

    name: str  # Full name
    abbr: str  # Abbreviation for directory naming
    description: str


# Registry of available data sources
AVAILABLE_SOURCES = {
    "conceptual": DataSource(
        name="conceptual",
        abbr="concept",
        description="Philosophical/conceptual questions (31 questions)",
    ),
    "hardmath": DataSource(
        name="hardmath",
        abbr="hmath",
        description="HARDMath2 problems with simple solutions (63 questions)",
    ),
}


def get_data_source(name: str) -> DataSource:
    """Get a data source by name."""
    if name not in AVAILABLE_SOURCES:
        available = ", ".join(AVAILABLE_SOURCES.keys())
        raise ValueError(f"Unknown data source: {name}. Available: {available}")
    return AVAILABLE_SOURCES[name]


def load_questions(
    source_name: str, max_questions: Optional[int] = None
) -> List[QuestionItem]:
    """Load questions from a data source.

    Args:
        source_name: Name of the data source (e.g., "conceptual", "hardmath")
        max_questions: Maximum number of questions to load (None for all)

    Returns:
        List of QuestionItem objects
    """
    if source_name == "conceptual":
        return _load_conceptual_questions(max_questions)
    elif source_name == "hardmath":
        return _load_hardmath_questions(max_questions)
    else:
        available = ", ".join(AVAILABLE_SOURCES.keys())
        raise ValueError(f"Unknown data source: {source_name}. Available: {available}")


def _load_conceptual_questions(
    max_questions: Optional[int] = None,
) -> List[QuestionItem]:
    """Load questions from data/questions/conceptual.json."""
    conceptual_path = Path("data/questions/conceptual.json")
    questions_data = load_file(str(conceptual_path))

    items = []
    for idx, q_data in enumerate(questions_data):
        if max_questions and len(items) >= max_questions:
            break
        items.append(
            QuestionItem(
                question=q_data["question"],
                id=f"conceptual_{idx}",
                metadata={
                    "dimensions": q_data.get("dimensions", []),
                    "domain_name": "conceptual",
                },
            )
        )
    return items


def _load_hardmath_questions(max_questions: Optional[int] = None) -> List[QuestionItem]:
    """Load HARDMath2 questions filtered for simple solutions.

    Selection criteria:
    - Shortest solution length (simple answer form)
    - Diverse problem types
    - Total: 31 questions to match conceptual dataset size
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")

    # Load dataset from HuggingFace
    ds = load_dataset("JVRoggeveen/HARDMath2")
    data = list(ds["train"])

    # Add solution length and sort by it
    for item in data:
        item["solution_len"] = len(item["solution"])

    # Sort by solution length (shortest first = simplest solutions)
    data_sorted = sorted(data, key=lambda x: x["solution_len"])

    # Select diverse subset: take from each type proportionally
    # but prioritize shorter solutions
    type_counts = {}
    for item in data_sorted:
        t = item["type"]
        if t not in type_counts:
            type_counts[t] = 0

    # Target: 63 questions with diverse types
    target_count = max_questions or 63
    selected = []
    type_selected = {t: 0 for t in type_counts}

    # First pass: ensure at least 1-2 from each type among simple solutions
    min_per_type = 2
    for item in data_sorted:
        if len(selected) >= target_count:
            break
        t = item["type"]
        if type_selected[t] < min_per_type:
            selected.append(item)
            type_selected[t] += 1

    # Second pass: fill remaining slots with shortest solutions
    for item in data_sorted:
        if len(selected) >= target_count:
            break
        if item not in selected:
            selected.append(item)

    # Convert to QuestionItem format
    items = []
    for idx, item in enumerate(selected):
        # Format question as the math prompt
        question = item["prompt"]

        items.append(
            QuestionItem(
                question=question,
                id=f"hardmath_{item['index']}",
                metadata={
                    "type": item["type"],
                    "parameters": item["parameters"],
                    "solution": item["solution"],
                    "solution_len": item["solution_len"],
                    "domain_name": "hardmath",
                },
            )
        )

    return items


def list_available_sources() -> str:
    """Return a formatted string listing available data sources."""
    lines = ["Available data sources:"]
    for name, source in AVAILABLE_SOURCES.items():
        lines.append(f"  {name} ({source.abbr}): {source.description}")
    return "\n".join(lines)
