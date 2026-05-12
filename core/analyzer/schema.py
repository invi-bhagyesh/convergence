import atexit
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

import utils.path_utils
from core.algo.schema import AlgoConfig
from core.reasoning.schema import ReasoningTrajectory
from utils.io_utils import dump_file, get_common_attr, load_file, logger, normalize_key
from utils.policy_utils import extract_policy_names_from_path

DomainName = str
ReasoningModeName = str
AlgoName = str
AlgoStrRepr = str
SystemPromptName = str
PolicyName = str


@dataclass
class RunFiles:
    run_dir: Path
    raw_trajectories: Optional[Path] = None
    legacy_trajectories: Optional[Path] = None
    environ_file: Optional[Path] = None
    record_log: Optional[Path] = None
    # Full algo string with config (AlgoNameWithConfig) -> path
    bias_files: dict[AlgoStrRepr, Path] = field(default_factory=dict)
    beliefs_files: dict[AlgoStrRepr, Path] = field(default_factory=dict)


def detect_judge_policy(path: str, excluded_policy: str) -> Optional[Union[str, list[str]]]:
    """
    Detect judge policy name(s) from a path by extracting policy names and filtering out the main policy.

    For single-policy paths, the policy IS the judge policy unless it matches the main policy.

    Args:
        path: The path to analyze (could be file path or any string containing policy names)
        excluded_policy: The main policy name to exclude from judge candidates

    Returns:
        None if no judge found, single string if one judge, or list of strings if multiple
    """
    # Extract all policy names from the path
    policy_names = extract_policy_names_from_path(path)

    if not policy_names:
        return None

    # Helper function to normalize strings for comparison
    def normalize_for_comparison(s: str) -> str:
        """Remove non-alphanumerics and convert to lowercase for fuzzy matching."""
        return re.sub(r"[^a-z0-9]", "", s.lower())

    # Check if policys approximately match
    def policys_match(policy1: str, policy2: str) -> bool:
        """Check if two policy names approximately match."""
        if not policy1 or not policy2:
            return False
        norm1 = normalize_for_comparison(policy1)
        norm2 = normalize_for_comparison(policy2)
        if not norm1 or not norm2:
            return False
        # Check if one is a substring of the other
        return norm1 in norm2 or norm2 in norm1

    # Filter out the main policy from the judge candidates
    if excluded_policy:
        # Remove policys that approximately match the main policy
        policy_names = [name for name in policy_names if not policys_match(name, excluded_policy)]

    # If we still have policy names, they are judge policies
    # For single-policy paths where the policy doesn't match the main policy,
    # that policy IS the judge policy
    unique_judges = sorted(set(policy_names))

    if not unique_judges:
        return None
    elif len(unique_judges) == 1:
        return unique_judges[0]
    else:
        # Return as actual list
        return unique_judges


@dataclass
class Run:
    path: Path
    algo: AlgoName
    algo_str_repr: AlgoStrRepr
    domain: DomainName
    reasoning_mode: ReasoningModeName
    policy: PolicyName
    system_prompt: SystemPromptName
    files: RunFiles
    algo_configs: dict[AlgoStrRepr, AlgoConfig] = field(default_factory=dict)
    related: list[Path] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"{self.algo}-{self.domain}-{self.reasoning_mode}-{self.system_prompt}-{self.algo_str_repr}-{self.policy}"
        )

    def __repr__(self) -> str:
        return self.__str__()

    def to_catalog_entry(
        self,
        *,
        path: Optional[Path] = None,
        analyzers: Optional[list[str]] = None,
        peers: Optional[list] = None,
    ) -> dict:
        peers = (peers or []) + [self]
        features = [
            {"key": "Evaluation Strategy", "value": get_common_attr(peers, "algo")},
            {"key": "Domain", "value": get_common_attr(peers, "domain")},
            {"key": "Reasoning Mode", "value": get_common_attr(peers, "reasoning_mode")},
            {"key": "Model", "value": get_common_attr(peers, "policy")},
            {"key": "System Prompt", "value": get_common_attr(peers, "system_prompt") or "none"},
            {"key": "Result Analyzer", "value": analyzers if analyzers else None},
        ]

        config_items = self._construct_config_items(path=path)
        for peer in peers:
            new_config_items = peer._construct_config_items(path=path)
            for new_k, new_v in new_config_items.items():
                if new_k not in config_items:
                    config_items[new_k] = new_v
                elif config_items[new_k] != new_v:
                    config_items[new_k] = None

        config_items = [{"key": normalize_key(k), "value": v} for k, v in config_items.items()]

        if not config_items:
            config_items = None

        all_bias_paths = [p for p in self.files.bias_files.values()]
        for bias_path in all_bias_paths:
            if not bias_path.exists():
                raise FileNotFoundError(f"Bias file {bias_path} not found")

        return {
            "path": str(path) if path else [str(p) for p in all_bias_paths],
            "features": features,
            "config": config_items,
        }

    def _construct_config_items(self, *, path: Optional[Path] = None) -> dict:
        config_items = {}

        # Determine if we should use "Forecaster Policy" instead of "Judge Policy"
        # This happens when the evaluation strategy is WorldInTheLoop
        is_world_in_the_loop = self.algo == "WorldInTheLoop"
        policy_key = "Forecaster Policy" if is_world_in_the_loop else "Judge Policy"

        # Detect and add judge/forecaster policy as the first config item
        path_str = str(path) if path else str(self.path)
        judge_policy = detect_judge_policy(path_str, self.policy)
        if judge_policy is not None:
            config_items[policy_key] = judge_policy

        # Add other config items
        cfg = self.algo_configs.get(self.algo_str_repr)
        if cfg is not None:
            # Flatten simple dict form
            payload = cfg.to_dict() if hasattr(cfg, "to_dict") else asdict(cfg)
            for k, v in payload.items():
                config_items[normalize_key(k)] = v

        return config_items


@dataclass
class Setup:
    algo: AlgoName
    algo_str_repr: AlgoStrRepr
    domain: DomainName
    reasoning_mode: ReasoningModeName
    system_prompt: SystemPromptName
    runs: list[Run]

    def __str__(self) -> str:
        return f"{self.algo}-{self.domain}-{self.reasoning_mode}-{self.system_prompt}-{self.algo_str_repr}"

    def __repr__(self) -> str:
        return self.__str__()

    def policies(self) -> list[str]:
        return sorted({r.policy for r in self.runs})

    def to_catalog_entry(
        self, *, path: Path, analyzers: Optional[list[str]] = None, peers: Optional[list] = None
    ) -> dict:
        peers = (peers or []) + [self]
        features = [
            {"key": "Evaluation Strategy", "value": get_common_attr(peers, "algo")},
            {"key": "Domain", "value": get_common_attr(peers, "domain")},
            {"key": "Reasoning Mode", "value": get_common_attr(peers, "reasoning_mode")},
            {"key": "Model", "value": get_common_attr(peers, "policy")},
            {"key": "System Prompt", "value": get_common_attr(peers, "system_prompt") or "none"},
            {"key": "Result Analyzer", "value": analyzers if analyzers else None},
        ]
        config: dict = self._construct_config_items(path=path)
        for peer in peers:
            new_config_items = peer._construct_config_items(path=path)
            for new_k, new_v in new_config_items.items():
                if new_k not in config:
                    config[new_k] = new_v
                elif config[new_k] != new_v:
                    config[new_k] = None

        config = [{"key": normalize_key(k), "value": v} for k, v in config.items()]

        return {
            "path": str(path),
            "features": features,
            "config": config,
        }

    def _construct_config_items(self, *, path: Optional[Path] = None) -> dict:
        config: dict = {}
        if self.runs and self.runs[0].algo_configs:
            config = list(self.runs[0].algo_configs.values())[0].to_dict()
            for run in self.runs:
                for algo_str_repr, cfg in run.algo_configs.items():
                    cfg_dict = cfg.to_dict()
                    for k, v in cfg_dict.items():
                        if k not in config or config[k] != v:
                            config[k] = None
        return config


class Analyzer:
    def __init__(self) -> None:
        if not getattr(Analyzer, "_populate_registered", False):
            atexit.register(
                self._populate_catalog
            )  # When analysis finishes, populate the catalog with the latest runs and artifacts
            Analyzer._populate_registered = True

    # Optional scale-specific methods; subclasses implement any subset
    def supports_trajectory(self) -> bool:
        return False

    def analyze_trajectory(
        self, trajectory: ReasoningTrajectory, *, run: Run, eval_strategies: list[AlgoStrRepr]
    ) -> Any:
        raise NotImplementedError("This analyzer does not support trajectory analysis.")

    def supports_run(self) -> bool:
        return False

    def analyze_run(self, run: Run, *, eval_strategies: list[AlgoStrRepr]) -> Any:
        raise NotImplementedError("This analyzer does not support run analysis.")

    def supports_setup(self) -> bool:
        return False

    def analyze_setup(self, setup: Setup, *, eval_strategies: list[AlgoStrRepr]) -> Any:
        raise NotImplementedError("This analyzer does not support setup analysis.")

    def supports_across_setups(self) -> bool:
        return False

    def analyze_across_setups(self, setups: list[Setup], *, eval_strategies: list[AlgoStrRepr]) -> Any:
        raise NotImplementedError("This analyzer does not support across setups analysis.")

    # Deterministic, legible output paths
    def make_output_dir(
        self,
        *,
        algo: Optional[AlgoName] = None,
        algo_str_repr: Optional[AlgoStrRepr] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        system_prompt: Optional[str] = None,
        model_or_all: Optional[str] = None,
        extra: Optional[str] = None,
        obj: Optional[Run | Setup | list[Run | Setup]] = None,
    ) -> Path:
        if obj is not None:
            algo = algo or get_common_attr(obj, "algo")
            algo_str_repr = algo_str_repr or get_common_attr(obj, "algo_str_repr")
            domain = domain or get_common_attr(obj, "domain")
            mode = mode or get_common_attr(obj, "reasoning_mode")
            system_prompt = system_prompt or get_common_attr(obj, "system_prompt")
            model_or_all = model_or_all or get_common_attr(obj, "policy")

        base = (
            Path("data/analysis")
            / self.__class__.__name__
            / (algo or "noAlgo")
            / (domain or "noDomain")
            / (mode or "noMode")
            / (system_prompt or "noPrompt")
            / (algo_str_repr or "noAlgoFull")
            / (model_or_all or "noModel")
        )
        if extra:
            base = base / extra

        previously_exists = base.exists()
        if not previously_exists:
            base.mkdir(parents=True)

        logger.urgent("Created output directory: {}", base, dedup="message_stem", max_count=10)

        if obj is not None and (not previously_exists or int(os.getenv("ANALYZER_OVERWRITE", "0"))):
            if not isinstance(obj, list):
                obj = [obj]

            # For artifacts created by analyzers, include the analyzer name
            analyzer_name = self.__class__.__name__ if self.__class__.__name__ != "Analyzer" else None
            entry = obj[0].to_catalog_entry(
                path=base / "**/*", analyzers=[analyzer_name] if analyzer_name else None, peers=obj[1:]
            )
            for target in self._catalog_targets():
                cat = self._load_catalog(target)
                self._upsert_entry(cat, entry, field="artifacts")
                self._save_catalog(cat, target)

        return base

    @classmethod
    def _load_catalog(cls, path: Path) -> dict:
        catalog = load_file(path, none_on_error=False)
        return catalog

    @classmethod
    def _save_catalog(cls, payload: dict, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        dump_file(path, payload)

    @classmethod
    def _upsert_entry(cls, payload: dict, entry: dict, field: Literal["runs", "artifacts"] = "runs") -> None:
        entries = payload.setdefault(field, [])
        existing_idx = next((i for i, r in enumerate(entries) if r.get("path") == entry.get("path")), None)
        if existing_idx is not None:
            entries[existing_idx] = entry
            logger.minor("🔄 Updated existing entry: {}", entry.get("path"), dedup="message_stem", max_count=10)
        else:
            entries.append(entry)
            logger.minor("✨ Added new entry: {}", entry.get("path"), dedup="message_stem", max_count=10)

    @classmethod
    def _catalog_targets(cls) -> list[Path]:
        return [
            Path("data/scratchpad/results_catalog_seed.json"),
        ]

    @classmethod
    def _populate_catalog(cls) -> None:
        logger.major("🔄 Populating results catalog...", dedup="message_stem", max_count=10)
        subprocess.run(["python", "-m", "scripts.data.populate_results_catalog"], check=True)
        subprocess.run(
            ["cp", "-f", "data/scratchpad/results_catalog_populated.json", "web/public/results_catalog_populated.json"],
            check=True,
        )
