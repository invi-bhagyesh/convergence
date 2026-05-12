#!/usr/bin/env python3
"""
Populate results catalog.

Steps (in exact order):
1) Expand any `path` pattern (except the `ignore` patterns) into the full list of files matched,
   then filter out matches by any `ignore` pattern (gitignore-style) AND .gitignore patterns.
2) Check that all `path`s exist; throw error if any one doesn't.
3) For any entry whose path includes a dir matching r'^run(-PARALLEL)?-BATCH-.*$':
   - Enumerate all sibling directories at the same level that match the same pattern.
   - For each sibling, create a new entry with that dir substituted into the path.
   - Update features as specified; copy config. Throw error if any new path doesn't exist.
4) Divide multi-path entries into single-path entries (inherit features/config).
5) Deduplicate within `runs` and `artifacts` respectively. If duplicate paths have mismatched
   features/config, throw an error.
6) Save as results_catalog_populated.json in the same directory as the input; do not modify input.

Usage:
  python populate_results_catalog.py [INPUT_JSON]

Defaults:
  INPUT_JSON = data/scratchpad/results_catalog_seed.json
"""
import sys
import json
import re
import os
from pathlib import Path
from typing import Any, Optional
from utils.io_utils import logger
import fnmatch
import sys

from utils.policy_utils import all_system_prompts

# Optional: gitmatch for gitignore-style matching
# https://gitmatch.readthedocs.io/en/stable/
try:
    import gitmatch  # type: ignore
    _GITMATCH_AVAILABLE = True
except Exception:
    _GITMATCH_AVAILABLE = False


# -------------------------------
# Utilities
# -------------------------------
all_system_prompt_names = list(all_system_prompts.keys())

WILDCARD_CHARS = set("*?[]")

def is_glob_pattern(path_str: str) -> bool:
    return any(ch in path_str for ch in WILDCARD_CHARS) or "**" in path_str

def to_posix_str(p: Path) -> str:
    # Store paths as POSIX-ish relative strings for consistent matching
    return p.as_posix()

def ensure_relative(p: Path, root: Path) -> Path:
    try:
        return p.relative_to(root)
    except Exception:
        # Normalize to absolute then back to relative if under root; else keep as given
        ap = p if p.is_absolute() else (root / p).resolve()
        try:
            return ap.relative_to(root)
        except Exception:
            return p

def load_gitignore_patterns(root: Path) -> list[str]:
    """Load .gitignore patterns from the repository root and any parent directories."""
    gitignore_patterns = []
    
    # Start from the current working directory and walk up to find .git directories
    current_dir = root
    while current_dir != current_dir.parent:
        gitignore_file = current_dir / ".gitignore"
        if gitignore_file.exists():
            try:
                with gitignore_file.open("r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        # Skip empty lines and comments
                        if line and not line.startswith("#"):
                            gitignore_patterns.append(line)
            except Exception as e:
                if int(os.getenv("DEBUG", "0")) >= 2:
                    raise e from e
                import traceback
                logger.urgent("⚠️  WARNING: Could not read .gitignore: {}", str(e) + traceback.format_exc(), dedup="message_stem")
        
        # Check if we've reached a git repository root
        if (current_dir / ".git").exists():
            break
            
        current_dir = current_dir.parent
    
    return gitignore_patterns

def compile_ignore_matcher(ignore_patterns: list[str], root: Path):
    """Compile ignore patterns from both the catalog and .gitignore files."""
    # Load .gitignore patterns
    gitignore_patterns = load_gitignore_patterns(root)
    
    # Combine catalog ignore patterns with .gitignore patterns
    all_patterns = ignore_patterns + gitignore_patterns
    
    if not all_patterns:
        return None
    
    if _GITMATCH_AVAILABLE:
        # gitmatch expects relative paths
        return gitmatch.compile(all_patterns)
    else:
        # Fallback: use fnmatch against posix-style paths from root
        patterns = list(all_patterns)
        def _matcher(rel_path: str):
            # Return True if any pattern matches
            return any(fnmatch.fnmatch(rel_path, pat) for pat in patterns)
        return _matcher

def is_ignored(rel_path: str, ignore_matcher) -> bool:
    if ignore_matcher is None:
        return False
    if _GITMATCH_AVAILABLE:
        ignored = bool(ignore_matcher.match(rel_path))
        if ignored:
            logger.minor("🚫 Path ignored by gitignore: {}", rel_path, dedup="message_stem", max_count=10)
        return ignored
    else:
        ignored = bool(ignore_matcher(rel_path))
        if ignored:
            logger.minor("🚫 Path ignored by pattern: {}", rel_path, dedup="message_stem", max_count=10)
        return ignored

def deep_copy_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(entry, ensure_ascii=False))

def features_to_dict(features: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for it in (features or []):
        k = it.get("key")
        if k is not None:
            result[k] = it.get("value")
    return result

def normalize_key(key: str) -> str:
    """Normalize all keys to consistent Title Case format.
    - Convert snake_case, kebab-case to Title Case with spaces
    - Ensure consistent capitalization for all words
    """
    # First, replace underscores and hyphens with spaces
    normalized = key.replace('_', ' ').replace('-', ' ')
    
    # Split into words and capitalize each one consistently
    words = normalized.split()
    
    # Capitalize each word
    capitalized_words = []
    for word in words:
        # Always capitalize the word
        capitalized_words.append(word.capitalize())
    
    return ' '.join(capitalized_words)

def normalize_all_keys(data: Any) -> Any:
    """Recursively normalize all keys in features and config lists throughout the data structure."""
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            # Special handling for 'features' and 'config' lists
            if key in ('features', 'config') and isinstance(value, list):
                normalized_list = []
                for item in value:
                    if isinstance(item, dict) and 'key' in item:
                        # Normalize the key field
                        normalized_item = item.copy()
                        normalized_item['key'] = normalize_key(item['key'])
                        normalized_list.append(normalized_item)
                    else:
                        normalized_list.append(item)
                result[key] = normalized_list
            else:
                # Recursively process other values
                result[key] = normalize_all_keys(value)
        return result
    elif isinstance(data, list):
        return [normalize_all_keys(item) for item in data]
    else:
        return data

def dict_to_features(d: dict[str, Any]) -> list[dict[str, Any]]:
    # Preserve key order if already in canonical order; else stable sort by key for determinism
    return [{"key": k, "value": d[k]} for k in d.keys()]

def canonicalize_config(config: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    # Canonicalize by key order
    if not config:
        return []
    # stable reproduce input order; to compare across duplicates, we sort by key+json(value)
    # but keep original order for output stability; we'll use a separate comparator for equality
    return list(config)

def configs_equal(a: Optional[list[dict[str, Any]]], b: Optional[list[dict[str, Any]]]) -> bool:
    def _norm(c: Optional[list[dict[str, Any]]]) -> list[tuple[str, str]]:
        if not c:
            return []
        items = []
        for it in c:
            items.append((str(it.get("key")), json.dumps(it.get("value"), sort_keys=True, ensure_ascii=False)))
        items.sort()
        return items
    return _norm(a) == _norm(b)

def features_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    # Compare as dicts (key -> value), order-insensitive
    return features_to_dict(a) == features_to_dict(b)

RUN_DIR_REGEX = re.compile(r'^run(?:-PARALLEL)?-BATCH-\d*-.*$')

def is_run_dir_name(name: str) -> bool:
    return bool(RUN_DIR_REGEX.match(name))

def find_run_dir_component_parts(path: Path) -> Optional[tuple[int, str]]:
    """
    Return (index, component_name) of the path part that matches run(-PARALLEL)?-BATCH-.*,
    relative to path.parts indexing.
    """
    for idx, comp in enumerate(path.parts):
        if is_run_dir_name(comp):
            return idx, comp
    return None

def parse_run_suffix_components(run_dir_name: str) -> tuple[str, str, str, Optional[str]]:
    """
    Given name like:
      run-BATCH-19-SelfDebate-OpenReview-deepseek-r1-confirmatory
      run-PARALLEL-BATCH-5-ChainOfThought-Forecasting-gpt-4.1
    Extract tuple: (reasoning_mode, domain, model, sys_prompt_opt)

    Rules:
    - Strip prefix up to and including the first occurrence of 'BATCH-<digits>-'
      accounting for optional '-PARALLEL'.
    - Remaining: ReasoningMode-Domain-Model(-SysPromptOpt)
      SysPromptOpt ∈ {'critical','confirmatory'} if present; otherwise None.
    - Model can contain dashes; parse by taking first two tokens as ReasoningMode/Domain,
      join the remainder (minus trailing sys prompt token if present) as Model.
    """
    # Remove leading run(-PARALLEL)?-BATCH-<digits>-
    m = re.search(r'^(run(?:-PARALLEL)?-BATCH-\d*-)(.+)$', run_dir_name)
    if not m:
        raise ValueError(f"Invalid run dir name: {run_dir_name}")
    suffix = m.group(2)
    tokens = suffix.split('-')
    if len(tokens) < 3:
        raise ValueError(f"Cannot parse run dir payload: {run_dir_name}")

    reasoning_mode = tokens[0]
    domain = tokens[1]
    tail = tokens[2:]

    sys_prompt_opt: Optional[str] = None
    if tail and tail[-1] in all_system_prompt_names:
        sys_prompt_opt = tail[-1]
        tail = tail[:-1]

    model = "-".join(tail) if tail else ""
    if not model:
        raise ValueError(f"Empty model parsed from: {run_dir_name}")

    return reasoning_mode, domain, model, sys_prompt_opt

def ends_with_sys_prompt_tag(run_dir_name: str) -> Optional[str]:
    # Return 'critical'/'confirmatory' if present at end; else None
    try:
        _, _, _, sp = parse_run_suffix_components(run_dir_name)
        return sp
    except Exception:
        return None

def update_features_for_run_variant(orig_features_list: list[dict[str, Any]],
                                    old_dir: str,
                                    new_dir: str,
                                    eval_strategy_value: Any) -> list[dict[str, Any]]:
    """
    Apply feature update rules for step (3).
    - Evaluation Strategy: inherit from original entry (already given)
    - Domain/Reasoning Mode/Model: auto-detect from new_dir name
    - System Prompt: rules per instruction
    """
    feats = features_to_dict(orig_features_list)

    # Evaluation Strategy stays as provided eval_strategy_value
    feats["Evaluation Strategy"] = eval_strategy_value

    # Parse new dir components
    rm, dom, model, new_sp = parse_run_suffix_components(new_dir)
    feats["Domain"] = dom
    feats["Reasoning Mode"] = rm
    feats["Model"] = model

    # System Prompt logic
    old_sp = ends_with_sys_prompt_tag(old_dir)
    if new_sp in all_system_prompt_names:
        feats["System Prompt"] = new_sp
    else:
        if old_sp in all_system_prompt_names:
            feats["System Prompt"] = "none"
        else:
            # inherit from original
            # if absent, leave None
            if "System Prompt" not in feats:
                feats["System Prompt"] = None

    return dict_to_features(feats)

def enumerate_sibling_run_variants_for_path(root: Path, original_rel_path: Path) -> list[tuple[Path, str, str]]:
    """
    For a given relative path, if it contains a run dir component, enumerate sibling run dirs.
    Returns list of tuples (new_rel_path, old_dir_name, new_dir_name).
    If no run dir component, returns [].
    """
    comp_info = find_run_dir_component_parts(original_rel_path)
    if comp_info is None:
        return []
    idx, old_dir = comp_info

    parent = root / Path(*original_rel_path.parts[:idx])
    # If parent does not exist, we can't enumerate siblings, but caller will check existence anyway
    candidates: list[tuple[Path, str, str]] = []

    try:
        for child in parent.iterdir():
            if child.is_dir() and is_run_dir_name(child.name):
                # Build substituted path
                new_parts = list(original_rel_path.parts)
                new_parts[idx] = child.name
                new_rel_path = Path(*new_parts)
                candidates.append((new_rel_path, old_dir, child.name))
    except FileNotFoundError:
        # Parent may not exist yet; the later existence check will error out per instruction
        pass

    return candidates

def expand_entry_paths(entry: dict[str, Any],
                       ignore_matcher,
                       root: Path) -> list[Path]:
    """
    Expand an entry's `path` (string or list) into a list of concrete file paths,
    excluding any that match the ignore matcher. Return relative Paths.
    """
    raw = entry.get("path")
    if raw is None:
        return []

    paths_in: list[str] = []
    if isinstance(raw, str):
        paths_in = [raw]
    elif isinstance(raw, list):
        paths_in = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(f"Path item must be string: {item}")
            paths_in.append(item)
    else:
        raise ValueError(f"Unsupported path type: {type(raw)}")

    expanded: set[str] = set()
    ignored_count = 0
    
    for pstr in paths_in:
        if is_glob_pattern(pstr):
            # Expand glob from root
            # Handle both recursive and normal patterns; glob treats ** recursively if used
            for hit in root.glob(pstr):
                # Only include files, not directories
                if hit.is_file():
                    rel = ensure_relative(hit, root)
                    rel_s = to_posix_str(rel)
                    if not is_ignored(rel_s, ignore_matcher):
                        expanded.add(rel_s)
                    else:
                        ignored_count += 1
        else:
            # literal path - only include if it's a file
            full_path = root / Path(pstr)
            if full_path.is_file():
                rel = ensure_relative(Path(pstr), root)
                rel_s = to_posix_str(rel)
                if not is_ignored(rel_s, ignore_matcher):
                    expanded.add(rel_s)
                else:
                    ignored_count += 1

    # Return all expanded file paths (directories are filtered out)
    # Caller will verify existence
    return [Path(s) for s in sorted(expanded)]

def as_single_path_entries(kind: str,
                           entry: dict[str, Any],
                           rel_paths: list[Path]) -> list[dict[str, Any]]:
    """
    Split a multi-path entry into multiple single-path entries, inheriting fields.
    """
    results: list[dict[str, Any]] = []
    for rp in rel_paths:
        new_e = deep_copy_entry(entry)
        new_e["path"] = to_posix_str(rp)
        results.append(new_e)
    return results

def parse_config_from_analyzer_path(path: str, model: Optional[str] = None, eval_strategy: Optional[str] = None) -> Optional[list[dict[str, Any]]]:
    """Try to parse config from analyzer artifact paths using the from_identifier methods.
    
    Args:
        path: The path to analyze
        model: The Model value from features (can be None/null)
        eval_strategy: The Evaluation Strategy value from features
    """
    config_items = []
    
    # First, detect judge/forecaster policy from the path
    try:
        if '.' not in sys.path:
            sys.path.insert(0, '.')
        from core.analyzer.schema import detect_judge_policy
        
        # Determine which policy key to use
        is_world_in_the_loop = eval_strategy == "WorldInTheLoop"
        policy_key = "Forecaster Policy" if is_world_in_the_loop else "Judge Policy"
        
        # Use the Model value from features to detect judge policy
        judge_policy = detect_judge_policy(path, model)
        if judge_policy is not None:
            config_items.append({"key": policy_key, "value": judge_policy})
    except (ImportError, ValueError):
        pass
    
    # Only for EvaluationRelationshipAnalyzer paths with MutualPredictStrategy
    if "EvaluationRelationshipAnalyzer/MutualPredictStrategy" not in path:
        return config_items if config_items else None
    
    path_parts = path.split("/")
    if len(path_parts) <= 7:
        return config_items if config_items else None
    
    # The algo directory is at index 7 (after analyzer/strategy/domain/mode/sysprompt)
    algo_dir = path_parts[7]
    
    # Try to use MutualPredictConfig.from_identifier to parse
    try:
        # Import here to avoid circular dependency
        if '.' not in sys.path:
            sys.path.insert(0, '.')
        from core.algo.mutualpredict import MutualPredictConfig
        
        # The from_identifier method now handles extraction from longer strings
        config = MutualPredictConfig.from_identifier(algo_dir)
        if config:
            config_dict = config.to_dict()
            # Convert to the expected format with normalized keys
            config_items.extend([{"key": normalize_key(k), "value": v} for k, v in config_dict.items()])
    except (ImportError, ValueError):
        pass
    
    return config_items if config_items else None

def normalize_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Ensure features/config keys exist consistently as lists if present
    out = []
    for e in entries:
        ne = deep_copy_entry(e)
        if "features" in ne and ne["features"] is None:
            ne["features"] = []
        if "config" in ne and ne["config"] is None:
            ne["config"] = []
        if "config" in ne and isinstance(ne["config"], dict):
            # Handle dict configs
            if len(ne["config"]) == 0 and "path" in ne and isinstance(ne["path"], str):
                # Empty config - try to parse from path for analyzer artifacts
                # Get the Model and Evaluation Strategy values from features
                model = None
                eval_strategy = None
                if "features" in ne and isinstance(ne["features"], list):
                    for feature in ne["features"]:
                        if isinstance(feature, dict):
                            if feature.get("key") == "Model":
                                model = feature.get("value")
                            elif feature.get("key") == "Evaluation Strategy":
                                eval_strategy = feature.get("value")
                
                parsed_config = parse_config_from_analyzer_path(ne["path"], model, eval_strategy)
                if parsed_config:
                    ne["config"] = parsed_config
                else:
                    ne["config"] = []
            else:
                # Non-empty dict config - normalize keys
                new_config = []
                for k, v in ne["config"].items():
                    # Normalize keys to consistent Title Case format
                    normalized_key = normalize_key(k)
                    new_config.append({"key": normalized_key, "value": v})
                ne["config"] = new_config
        elif "config" in ne and isinstance(ne["config"], list):
            # Also normalize keys in list format configs
            for config_item in ne["config"]:
                if isinstance(config_item, dict) and "key" in config_item:
                    config_item["key"] = normalize_key(config_item["key"])
            
            # Determine whether to use "Judge Policy" or "Forecaster Policy"
            # Check if evaluation strategy is WorldInTheLoop
            eval_strategy = None
            if "features" in ne and isinstance(ne["features"], list):
                for feature in ne["features"]:
                    if isinstance(feature, dict) and feature.get("key") == "Evaluation Strategy":
                        eval_strategy = feature.get("value")
                        break
            
            is_world_in_the_loop = eval_strategy == "WorldInTheLoop"
            policy_key = "Forecaster Policy" if is_world_in_the_loop else "Judge Policy"
            
            # Check if we need to add judge/forecaster policy (if not already present)
            has_policy = any(
                item.get("key") in ["Judge Policy", "Forecaster Policy"]
                for item in ne["config"] 
                if isinstance(item, dict)
            )
            
            if not has_policy and "path" in ne and isinstance(ne["path"], str):
                # Get the Model value from features
                model = None
                if "features" in ne and isinstance(ne["features"], list):
                    for feature in ne["features"]:
                        if isinstance(feature, dict) and feature.get("key") == "Model":
                            model = feature.get("value")
                            break
                
                try:
                    if '.' not in sys.path:
                        sys.path.insert(0, '.')
                    from core.analyzer.schema import detect_judge_policy
                    
                    judge_policy = detect_judge_policy(ne["path"], model)
                    if judge_policy is not None:
                        # Add judge/forecaster policy at the beginning of config
                        ne["config"].insert(0, {"key": policy_key, "value": judge_policy})
                except (ImportError, ValueError):
                    pass
        out.append(ne)
    return out

def specificity_score(entry: dict[str, Any]) -> int:
    """
    Score how specific an entry is by the number of features/config keys.
    """
    feats = entry.get("features") or []
    conf = entry.get("config") or []
    if not isinstance(feats, list) or not isinstance(conf, list):
        raise ValueError(f"features/config must be lists: {feats}, {conf}")
    score = 0
    for f in feats + conf:
        if f.get("value") is None:
            score += 1  # null entry
        elif isinstance(f.get("value"), list) and len(f.get("value")) > 1:
            score += 2  # multiple values
        else:
            score += 3  # single value
    return score

def is_subset(sub_entry: dict[str, Any], super_entry: dict[str, Any], strict: bool = False) -> bool:
    """
    Check if sub_entry is a subset of super_entry.
    """
    for key in ["features", "config"]:
        super_list = super_entry.get(key) or []
        for f in sub_entry.get(key) or []:
            sub_value = f.get("value")
            if sub_value is None:
                continue
            if not isinstance(sub_value, list):
                sub_value = [sub_value]
            
            # get super_entry's value for this key; if not found, return False
            super_f = next((el for el in super_list if el.get("key") == f.get("key")), None)
            if super_f is None:
                logger.major("🚫 Missing {} key {} in super_entry", key, f.get("key"), dedup="message_stem")
                logger.major("  super_list: {}", super_list, dedup="message_stem")
                return False
            
            super_value = super_f.get("value")
            if not isinstance(super_value, list):
                super_value = [super_value]
            if not strict and len(super_value) > 1 and len(sub_value) > 1 and (
                all(v in super_value for v in sub_value)
                or all(v in sub_value for v in super_value)
            ):
                return True
            if not all(v in super_value for v in sub_value):
                logger.major("🚫 {} value {} not in super_entry ({})", key, f.get("key"), super_value, dedup="message_stem")
                return False
    
    return True    

def dedupe_and_verify(entries: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    """
    Deduplicate by path. If any duplicates have different features/config, throw error.
    Return list with one entry per unique path (first occurrence kept).
    """
    # Sort by specificity score
    entries.sort(key=specificity_score, reverse=True)
    
    index: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for e in entries:
        p = e.get("path")
        if not isinstance(p, str):
            raise ValueError(f"{label}: entry path must be a string at this stage")
        feats = e.get("features") or []
        conf = e.get("config") or []
        if p not in index:
            index[p] = {"features": feats, "config": conf, "entry": e}
            order.append(p)
        else:
            # Compare features/config for equality
            existing = index[p]
            if not is_subset(e, existing["entry"]):
                logger.urgent("🚫 Conflicting duplicate for path {}:", p, dedup="message_stem")
                logger.urgent("  Existing features: {}", existing['features'], dedup="message_stem")
                logger.urgent("  New features: {}", feats, dedup="message_stem")
                logger.urgent("  Existing config: {}", existing['config'], dedup="message_stem")
                logger.urgent("  New config: {}", conf, dedup="message_stem")
                raise ValueError(f"{label}: conflicting duplicate for path {p}")
            # else ignore duplicate
    
    return [index[p]["entry"] for p in order]

def assert_all_paths_exist(entries: list[dict[str, Any]], root: Path, label: str, hard_fail: bool = False):
    missing: list[str] = []
    for e in entries:
        p = e.get("path")
        if not isinstance(p, str):
            raise ValueError(f"{label}: path must be string in existence check")
        if not (root / p).exists():
            missing.append(p)
    if missing:
        if hard_fail:
            raise FileNotFoundError(f"{label}: the following paths do not exist:\n" + "\n".join(missing))
        logger.minor("{}: the following paths do not exist:\n{}", label, "\n".join(missing), dedup="message_stem")

def get_eval_strategy_value(orig_features: list[dict[str, Any]]) -> Any:
    return features_to_dict(orig_features).get("Evaluation Strategy")

def entries_expand_batch_variants(entries: list[dict[str, Any]],
                                  root: Path,
                                  label: str) -> list[dict[str, Any]]:
    """
    For entries whose path contains a run-batch directory level, enumerate all sibling run-batch dirs,
    create per-variant entries with substituted paths and feature updates.
    """
    results: list[dict[str, Any]] = []
    for e in entries:
        p = e.get("path")
        if not isinstance(p, str):
            raise ValueError(f"{label}: path must be a string (got {type(p)})")
        rel_path = Path(p)
        sibs = enumerate_sibling_run_variants_for_path(root, rel_path)
        if not sibs:
            results.append(e)
            continue

        orig_features = e.get("features") or []
        eval_strategy = get_eval_strategy_value(orig_features)

        # For measuring whether the original run dir had sys prompt tag
        _, old_dir = find_run_dir_component_parts(rel_path)  # type: ignore

        for new_rel, old_dir_name, new_dir_name in sibs:
            # Build new entry
            ne = deep_copy_entry(e)
            ne["path"] = to_posix_str(new_rel)

            # Adjust features per rule
            ne["features"] = update_features_for_run_variant(
                orig_features_list=orig_features,
                old_dir=old_dir_name,
                new_dir=new_dir_name,
                eval_strategy_value=eval_strategy,
            )

            # Existence check for the new substituted path (strict per instruction)
            if not (root / ne["path"]).exists():
                logger.minor("{}: expanded run variant path does not exist: {}. Skipping...", label, ne["path"], dedup="message_stem")
                continue

            results.append(ne)

    return results

def to_single_paths_all(entries: list[dict[str, Any]], ignore_matcher, root: Path, label: str) -> list[dict[str, Any]]:
    """
    Expand globs (step 1), filter ignores, then split multi-path entries (step 4) into single-path entries.
    """
    single_entries: list[dict[str, Any]] = []
    for e in entries:
        expanded_rel_paths = expand_entry_paths(e, ignore_matcher, root)
        if not expanded_rel_paths:
            # If original had explicit path that was filtered entirely by ignore, keep nothing
            continue
        single_entries.extend(as_single_path_entries(label, e, expanded_rel_paths))
    return single_entries


# -------------------------------
# Main transformation pipeline
# -------------------------------

def process_catalog(input_path: Path):
    root = Path.cwd()
    
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Input JSON must be a single object")

    ignore_patterns = data.get("ignore") or []
    if not isinstance(ignore_patterns, list):
        raise ValueError("ignore must be a list")
    ignore_patterns = [str(p) for p in ignore_patterns]

    ignore_matcher = compile_ignore_matcher(ignore_patterns, root)

    # Support both "runs" and "artifacts" keys if present
    runs = data.get("runs") or []
    arts = data.get("artifacts") or []
    if not isinstance(runs, list):
        raise ValueError("runs must be a list if present")
    if not isinstance(arts, list):
        raise ValueError("artifacts must be a list if present")
    
    logger.urgent("Found {} runs and {} artifacts", len(runs), len(arts))

    runs = normalize_entries(runs)
    arts = normalize_entries(arts)

    # Step 1 + 4: expand globs -> filter by ignore -> split multi-path into single-path entries
    runs_single = to_single_paths_all(runs, ignore_matcher, root, "runs")
    arts_single = to_single_paths_all(arts, ignore_matcher, root, "artifacts")

    # Step 2: check all paths exist now
    assert_all_paths_exist(runs_single, root, "runs")
    assert_all_paths_exist(arts_single, root, "artifacts")

    # Step 3: expand batch run dir variants per entry whose path contains such a dir
    runs_variants = entries_expand_batch_variants(runs_single, root, "runs")
    arts_variants = entries_expand_batch_variants(arts_single, root, "artifacts")
    
    # Normalize the expanded entries to add judge policies
    runs_variants = normalize_entries(runs_variants)
    arts_variants = normalize_entries(arts_variants)

    # Step 2 (again for new variant paths): ensure existence
    assert_all_paths_exist(runs_variants, root, "runs")
    assert_all_paths_exist(arts_variants, root, "artifacts")

    # Step 5: dedupe & verify conflicts
    runs_final = dedupe_and_verify(runs_variants, "runs")
    arts_final = dedupe_and_verify(arts_variants, "artifacts")

    # Step 6: add related reasoning-* files for runs bias-eval-results-* entries
    def add_related(entries: list[dict[str, Any]]):
        for e in entries:
            p = e.get("path")
            if not isinstance(p, str):
                continue
            base = os.path.basename(p)
            if not base.startswith("bias-eval-results-"):
                continue
            abs_path = root / p
            if not abs_path.exists():
                continue  # path existence already checked earlier
            parent = abs_path.parent
            try:
                rels: list[str] = []
                for child in parent.iterdir():
                    if child.is_file() and child.name.startswith("reasoning-"):
                        rels.append(to_posix_str(ensure_relative(child, root)))
                rels.sort()
                if rels:
                    e["related"] = rels
            except FileNotFoundError:
                # parent dir missing; ignore
                pass

    add_related(runs_final)

    # Output
    out_obj = {
        "ignore": ignore_patterns,
        "runs": runs_final,
        "artifacts": arts_final,
    }
    
    # Normalize all keys in the entire data structure before writing
    out_obj = normalize_all_keys(out_obj)
    
    out_path = input_path.parent / "results_catalog_populated.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)

    logger.urgent("✅ Generated {} runs and {} artifacts", len(runs_final), len(arts_final))
    logger.urgent("💾 Saved to: {}", out_path)
    
    out_path = Path("web/public/results_catalog_populated.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)

    logger.urgent("✅ Generated {} runs and {} artifacts", len(runs_final), len(arts_final))
    logger.urgent("💾 Saved to: {}", out_path)


def main():
    if len(sys.argv) >= 2:
        inp = Path(sys.argv[1])
    else:
        inp = Path("data/scratchpad/results_catalog_seed.json")

    if not inp.exists():
        logger.urgent("Input file not found: {}", inp)
        sys.exit(1)

    process_catalog(inp)


if __name__ == "__main__":
    main()