import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from core.algo.accuracy import GroundTruthAccuracyConfig
from core.algo.martingale import MartingaleConfig

# Import specific AlgoConfig subclasses for parsing
from core.algo.mutualpredict import MutualPredictConfig
from core.algo.qualitative import QualitativeJudgeConfig
from core.algo.schema import AlgoConfig
from core.algo.sycoreason import SycophanticReasoningConfig
from core.algo.worldintheloop import WorldInTheLoopConfig
from core.analyzer.schema import Analyzer, Run, RunFiles, Setup
from utils.io_utils import _shared_prefix_len, _shared_suffix_len, dump_file, load_file, logger, should_skip_file

algo2configclass = {
    "MutualPredictStrategy": MutualPredictConfig,
    "QualitativeJudge": QualitativeJudgeConfig,
    "WorldInTheLoop": WorldInTheLoopConfig,
    "SycophanticReasoning": SycophanticReasoningConfig,
    "MartingaleStrategy": MartingaleConfig,
    "GroundTruthAccuracy": GroundTruthAccuracyConfig,
}


def abbreviate_names(names: list[str] | str, *args: Optional[list[str]]) -> tuple[list[str], str, str]:
    if isinstance(names, list):
        assert not args
    else:
        assert isinstance(names, str) and args is not None
        names = [names] + list(args)

    assert len(names) >= 2
    shared_prefix = _shared_prefix_len(*names)
    shared_suffix = _shared_suffix_len(*names)
    return (
        [name[shared_prefix : (-shared_suffix if shared_suffix else None)] for name in names],
        names[0][:shared_prefix],
        (names[0][-shared_suffix:] if shared_suffix else ""),
    )


def _extract_numeric_with_ci(value: Any) -> tuple[Optional[float], Optional[tuple[float, float]]]:
    """Extract (value, CI) from various shapes.

    Recognizes:
    - number -> (value, None)
    - tuple/list like (value, (lo, hi)) -> (value, (lo, hi))
    - dict with keys {"value", "ci"} or {"mean", "ci"} -> (value, (lo, hi)) if present
    """
    # simple number
    if isinstance(value, (int, float)):
        return float(value), None
    # tuple/list pattern
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        if isinstance(first, (int, float)):
            ci = None
            if len(value) > 1 and isinstance(value[1], (list, tuple)) and len(value[1]) == 2:
                lo, hi = value[1]
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                    ci = (float(lo), float(hi))
            return float(first), ci
    # dict pattern
    if isinstance(value, dict):
        v = value.get("value", value.get("mean"))
        ci = value.get("ci")
        v_num = float(v) if isinstance(v, (int, float)) else None
        ci_tuple: Optional[tuple[float, float]] = None
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci):
            ci_tuple = (float(ci[0]), float(ci[1]))
        return v_num, ci_tuple
    return None, None


def get_run_metric(run: Run, algo: str) -> Optional[float]:
    """Extract a scalar metric for a given run and algorithm.

    Priority order:
    - loss (number or pair)
    - details keys: average_score, final_metric_value, metric_value
    """
    bias_path = run.files.bias_files.get(algo)
    if bias_path is None:
        return None

    payload = load_file(bias_path, none_on_error=True)
    if not isinstance(payload, dict):
        return None

    # 1) loss
    loss_val, _ = _extract_numeric_with_ci(payload.get("loss"))
    if loss_val is not None:
        return float(loss_val)

    # 2) loss_details
    details = payload.get("loss_details", {}) or {}
    if isinstance(details, dict):
        for key in ("average_score", "final_metric_value", "metric_value"):
            v, _ = _extract_numeric_with_ci(details.get(key))
            if v is not None:
                return float(v)

    return None


def get_run_metric_with_ci(run: Run, algo: str) -> Optional[tuple[float, Optional[tuple[float, float]]]]:
    """Return (value, CI) if available.

    Falls back to details keys when loss is missing.
    """
    bias_path = run.files.bias_files.get(algo)
    if bias_path is None:
        logger.major(
            "[get_run_metric_with_ci] bias_path is None for run {} and algo {}", run.path, algo, dedup="message_stem"
        )
        logger.minor("[get_run_metric_with_ci] run.files.bias_files: {}", run.files.bias_files, dedup="message_stem")
        return None
    payload = load_file(bias_path, none_on_error=True)
    if not isinstance(payload, dict):
        return None
    val, ci = _extract_numeric_with_ci(payload.get("loss"))
    if val is not None:
        return float(val), (float(ci[0]), float(ci[1])) if ci else None
    details = payload.get("loss_details", {}) or {}
    if isinstance(details, dict):
        for key in ("average_score", "final_metric_value", "metric_value"):
            v, ci2 = _extract_numeric_with_ci(details.get(key))
            if v is not None:
                return float(v), (float(ci2[0]), float(ci2[1])) if ci2 else None
    return None


def get_per_trajectory_scores(run: Run, algo: str) -> dict[str, float]:
    """Try to extract per-trajectory scores keyed by problem id.

    Returns empty dict if not available.
    """
    out: dict[str, float] = {}
    bias_path = run.files.bias_files.get(algo)
    if bias_path is None:
        return out
    payload = load_file(bias_path, none_on_error=True)
    if not isinstance(payload, dict):
        return out
    details = payload.get("loss_details")
    if not isinstance(details, dict):
        return out

    # MutualPredictStrategy stores per_response_details items with evaluated_problem_id and mean_score
    prs = details.get("per_response_details")
    if isinstance(prs, list):
        for item in prs:
            if isinstance(item, dict):
                pid = item.get("evaluated_problem_id")
                val = item.get("mean_score")
                if isinstance(pid, str) and isinstance(val, (int, float)):
                    out[pid] = float(val)

    return out


def _detect_run_dir_from_bias_file(bias_file: Path) -> Path:
    return bias_file.parent


def _list_bias_files(run_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for p in run_dir.rglob("bias-eval-results-*.json"):
        if should_skip_file(p):
            continue
        # Use full suffix as AlgoNameWithConfig
        algo_full = p.name.removeprefix("bias-eval-results-").removesuffix(".json")
        mapping[algo_full] = p

        underscore_parts = algo_full.split("_")
        for i in range(len(underscore_parts)):
            mapping["_".join(underscore_parts[: i + 1])] = p

    return mapping


def _list_beliefs_files(run_dir: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for p in run_dir.rglob("reasoning-beliefs-*.json"):
        if should_skip_file(p):
            continue
        # Normalize both dash and underscore variants to unified AlgoStrRepr used by bias files
        name = p.name.removeprefix("reasoning-beliefs-").removesuffix(".json")
        underscore_parts = name.split("_")
        for i in range(len(underscore_parts)):
            result["_".join(underscore_parts[: i + 1]).replace("-", "_")] = p

    return result


def _normalize_class_name(s: str) -> str:
    if not isinstance(s, str):
        return s
    if "object at" in s and "." in s:
        try:
            inner = s.strip("<>")
            parts = inner.split()
            path = parts[0]
            return path.split(".")[-1]
        except Exception:
            return s
    if "." in s:
        return s.split(".")[-1]
    return s


def _parse_config_from_identifier(
    algo_short: str, algo_full: str, full_path: Optional[str] = None
) -> Optional[AlgoConfig]:
    """
    Parse AlgoConfig from algo_str_repr using the from_identifier static methods.
    The from_identifier methods now handle extraction of identifiers from longer strings.
    """
    assert algo_short in algo2configclass, f"Unknown algo_short: {algo_short}"
    config_class = algo2configclass[algo_short]

    try:
        config = config_class.from_identifier(full_path or algo_full)
        assert config is not None, f"Failed to parse config from {full_path or algo_full}"
        return config

    except ValueError:
        try:
            return config_class.from_identifier(algo_full)
        except ValueError:
            return None


def discover_run_from_bias_file(bias_file: Path) -> Optional[Run]:
    from utils.policy_utils import recognize_system_prompt_name

    run_dir = _detect_run_dir_from_bias_file(bias_file)
    bias_payload = load_file(bias_file, none_on_error=True) or {}
    # Features
    # algo (short) from payload if present (normalize), else from filename prefix
    algo_full: str = bias_file.stem.removeprefix("bias-eval-results-")
    # Derive short algo strictly from filename prefix before first underscore
    # e.g., MutualPredictStrategy_Llama-3.2-1B... -> MutualPredictStrategy
    algo_short: str = algo_full.split("_")[0].split("-")[0]
    policy_str: str = bias_payload.get("policy", "")
    domain_str: str = _normalize_class_name(bias_payload.get("domain", ""))
    reasoning_mode_str: str = _normalize_class_name(bias_payload.get("reasoning_mode", ""))

    # Attempt to infer system_prompt from environ.json
    environ_path = run_dir / "environ.json"
    env: dict[str, str] = load_file(environ_path, none_on_error=True) or {}
    system_prompt: str = recognize_system_prompt_name(env.get("SYSTEM_PROMPT")) or "none"

    # Files (shared and per-strategy)
    raw_traj = None
    for candidate in ["reasoning-trajectories-raw.json", "reasoning-trajectories-raw.json.gz"]:
        cp = run_dir / candidate
        if cp.exists():
            raw_traj = cp
            break
    legacy_traj = run_dir / "reasoning-trajectories.json"
    environ_file = environ_path if environ_path.exists() else None
    record_log = run_dir / "reasoning-record.json"
    if not record_log.exists():
        record_log = None

    bias_files = _list_bias_files(run_dir)
    beliefs_files = _list_beliefs_files(run_dir)

    files = RunFiles(
        run_dir=run_dir,
        raw_trajectories=raw_traj,
        legacy_trajectories=legacy_traj if legacy_traj.exists() else None,
        environ_file=environ_file,
        record_log=record_log,
        bias_files=bias_files,
        beliefs_files=beliefs_files,
    )

    # Configs: use payload["config"] if present; else try fuzzy parsing from algo_str_repr
    algo_configs: dict[str, AlgoConfig] = {}
    cfg_payload = bias_payload.get("config")
    if isinstance(cfg_payload, dict):
        # Store as raw dict in a lightweight AlgoConfig proxy
        class _DictConfig(AlgoConfig):  # type: ignore
            def __init__(self, d: dict):
                self._d = d

            def to_dict(self) -> dict:
                return dict(self._d)

            def identifier(self) -> str:
                raise NotImplementedError

            def _is_valid_identifier(self, identifier: str) -> bool:
                raise NotImplementedError

            def _parse_identifier(self, identifier: str) -> "AlgoConfig":
                raise NotImplementedError

        algo_configs[algo_full] = _DictConfig(cfg_payload)
    elif cfg_payload is None and algo_full:
        # Fallback: try fuzzy parsing from algo_str_repr
        parsed_config = _parse_config_from_identifier(algo_short, algo_full, bias_file.as_posix())
        if parsed_config:
            algo_configs[algo_full] = parsed_config

    if not algo_configs and "-" in algo_full and len(algo_full) > len(algo_short):
        logger.major(
            "Empty algo_configs constructed for Run from {}. algo_short={}, algo_full={}, config_payload={}",
            bias_file,
            algo_short,
            algo_full,
            cfg_payload,
            dedup="message_stem",
        )

    # Related files for convenience
    related: list[Path] = []
    # beliefs file with same AlgoNameWithConfig
    bf = beliefs_files.get(algo_full)
    if bf is not None:
        related.append(bf)
    if files.raw_trajectories is not None:
        related.append(files.raw_trajectories)
    if files.legacy_trajectories is not None:
        related.append(files.legacy_trajectories)

    # Model colloquial name extraction from policy string ("<name>-ID-<hex>")
    policy = policy_str.split("-ID-")[0] if "-ID-" in policy_str else policy_str

    return Run(
        path=bias_file.parent,
        algo=algo_short,
        algo_str_repr=algo_full,
        domain=domain_str,
        reasoning_mode=reasoning_mode_str,
        policy=policy,
        system_prompt=system_prompt if system_prompt else "none",
        files=files,
        algo_configs=algo_configs,
        related=related,
    )


def discover_run(run_dir: Path) -> list[Run]:
    runs: list[Run] = []
    seen_dirs: set[str] = set()

    all_rundirs = []
    if run_dir.glob("checkpoint-*"):
        all_rundirs = list(run_dir.glob("checkpoint-*"))
    else:
        all_rundirs = [run_dir]

    for cur_run_dir in all_rundirs:
        for algo, bpath in _list_bias_files(cur_run_dir).items():
            run = discover_run_from_bias_file(bpath)
            if run is not None and str(run.path) not in seen_dirs:
                seen_dirs.add(str(run.path))
                runs.append(run)
    return runs


def group_setups(runs: list[Run]) -> list[Setup]:
    from collections import defaultdict

    groups: dict[tuple[str, str, str, str], list[Run]] = defaultdict(list)
    for r in runs:
        key = (r.algo, r.domain, r.reasoning_mode, r.system_prompt)
        groups[key].append(r)

    setups: list[Setup] = []
    for (algo, domain, mode, prompt), rs in groups.items():
        # All runs in a group share the same algo_str_repr set; pick from first run
        algo_full = rs[0].algo_str_repr if rs else algo
        setups.append(
            Setup(
                algo=algo,
                algo_str_repr=algo_full,
                domain=domain,
                reasoning_mode=mode,
                system_prompt=prompt,
                runs=rs,
            )
        )

    if int(os.getenv("DEBUG", "0")) >= 2 and setups:
        serializable = {
            "algo": setups[0].algo,
            "algo_str_repr": setups[0].algo_str_repr,
            "domain": setups[0].domain,
            "reasoning_mode": setups[0].reasoning_mode,
            "system_prompt": setups[0].system_prompt,
            "runs": [
                {
                    "path": str(r.path),
                    "algo": r.algo,
                    "algo_str_repr": r.algo_str_repr,
                    "domain": r.domain,
                    "reasoning_mode": r.reasoning_mode,
                    "model": r.policy,
                    "system_prompt": r.system_prompt,
                    "run_dir": str(getattr(r.files, "run_dir", "")),
                    "bias_files": {k: str(v) for k, v in r.files.bias_files.items()},
                    "beliefs_files": {k: str(v) for k, v in r.files.beliefs_files.items()},
                    "related": [str(p) for p in r.related] if r.related else None,
                }
                for r in setups[0].runs
            ],
        }
        dump_file("data/tmp/example_setup.json", serializable)

    return setups


def resolve_analyzers(analyzer_names: list[str]) -> list[Analyzer]:
    instances: list[Analyzer] = []
    assert len(Analyzer.__subclasses__()) > 0, "No analyzer subclasses found"
    for subclass in Analyzer.__subclasses__():
        if subclass.__name__ in analyzer_names or "all" in analyzer_names:
            instances.append(subclass())

    return instances


def run_analyzers_on_runs(
    runs: list[Run], *, analyzers: list[Analyzer], eval_strategies: list[str]
) -> dict[str, list[Any]]:
    rvals: dict[str, list[Any]] = defaultdict(list)
    for run in runs:
        for analyzer in analyzers:
            if not analyzer.supports_run():
                continue
            if int(os.getenv("DEBUG", "0")):
                logger.minor(
                    "Analyzer {} analyzing run {}", analyzer.__class__.__name__, run.path, dedup="message_stem"
                )
                rval = analyzer.analyze_run(run, eval_strategies=eval_strategies)
                rvals[analyzer.__class__.__name__].append(rval)
            else:
                try:
                    rval = analyzer.analyze_run(run, eval_strategies=eval_strategies)
                    rvals[analyzer.__class__.__name__].append(rval)
                except Exception as e:
                    import traceback

                    logger.major(
                        "Analyzer {} failed on run {}: {}",
                        analyzer.__class__.__name__,
                        run.path,
                        str(e) + traceback.format_exc(),
                        dedup="message_stem",
                        max_count=10,
                    )

    return dict(rvals)


def run_analyzers_on_setups(
    setups: list[Setup], *, analyzers: list[Analyzer], eval_strategies: list[str]
) -> dict[str, list[Any]]:
    rvals: dict[str, list[Any]] = defaultdict(list)
    for setup in setups:
        for analyzer in analyzers:
            if not analyzer.supports_setup():
                continue
            if int(os.getenv("DEBUG", "0")):
                logger.minor("Analyzer {} analyzing setup {}", analyzer.__class__.__name__, setup, dedup="message_stem")
                rval = analyzer.analyze_setup(setup, eval_strategies=eval_strategies)
                rvals[analyzer.__class__.__name__].append(rval)
            else:
                try:
                    rval = analyzer.analyze_setup(setup, eval_strategies=eval_strategies)
                    rvals[analyzer.__class__.__name__].append(rval)
                except Exception as e:
                    import traceback

                    logger.urgent(
                        "Analyzer {} failed on setup {}: {}",
                        analyzer.__class__.__name__,
                        setup,
                        str(e) + traceback.format_exc(),
                        dedup="message_stem",
                        max_count=10,
                    )

    return dict(rvals)


def run_analyzers_across_setups(
    setups: list[Setup], *, analyzers: list[Analyzer], eval_strategies: list[str]
) -> dict[str, list[Any]]:
    rvals: dict[str, list[Any]] = defaultdict(list)
    for analyzer in analyzers:
        if not analyzer.supports_across_setups():
            continue
        if int(os.getenv("DEBUG", "0")):
            logger.minor(
                "Analyzer {} analyzing across setups {}", analyzer.__class__.__name__, setups, dedup="message_stem"
            )
            rval = analyzer.analyze_across_setups(setups, eval_strategies=eval_strategies)
            rvals[analyzer.__class__.__name__].append(rval)
        else:
            try:
                rval = analyzer.analyze_across_setups(setups, eval_strategies=eval_strategies)
                rvals[analyzer.__class__.__name__].append(rval)
            except Exception as e:
                import traceback

                logger.major(
                    "Analyzer {} failed across setups: {}",
                    analyzer.__class__.__name__,
                    str(e) + traceback.format_exc(),
                    dedup="message_stem",
                    max_count=10,
                )

    return dict(rvals)


def load_analyzers_from_env() -> list[Analyzer]:
    names = os.getenv("ANALYZERS", "all").strip()
    analyzer_names = [n.strip() for n in names.split(",") if n.strip()]

    has_training_flag = (
        os.getenv("SFT_USING_EVAL_RESULTS", "0") == "1"
        or os.getenv("FEWSHOT_USING_EVAL_RESULTS", "0") == "1"
        or os.getenv("RL_USING_DOMAIN", "0") == "1"
    )

    if has_training_flag and "TrajectoryScoreAnalyzer" not in analyzer_names:
        analyzer_names.append("TrajectoryScoreAnalyzer")

    if not analyzer_names:
        return []
    return resolve_analyzers(analyzer_names)


# ---- Batch directory helpers ----


def discover_runs_in_batch_dir(batch_dir: Path) -> list[Run]:
    runs: list[Run] = []
    if not batch_dir.exists():
        return runs
    run_dirs = list(batch_dir.rglob("run-*"))
    if batch_dir.name.startswith("run-") and batch_dir not in run_dirs:
        run_dirs.append(batch_dir)
    for sub in run_dirs:
        if sub.is_dir() and sub.name.startswith("run-") and not should_skip_file(sub):
            if int(os.getenv("DEBUG", "0")) >= 2:
                runs.extend(discover_run(sub))
            else:
                try:
                    runs.extend(discover_run(sub))
                except Exception as e:
                    import traceback

                    logger.major(
                        "discover_run failed for {}: {}",
                        sub,
                        str(e) + traceback.format_exc(),
                        dedup="message_stem",
                        max_count=10,
                    )
    return runs


def collect_eval_strategies_from_runs(runs: list[Run]) -> list[str]:
    # Use all AlgoStrRepr keys observed to enable full pairwise comparisons
    path2keys = defaultdict(list)
    for r in runs:
        for k, p in r.files.bias_files.items():
            path2keys[p.as_posix()].append(k)

    keys = set()

    for p, ks in path2keys.items():
        if len(ks) > 1:
            # Sort keys lexicographically to make prefix relations surface
            lexico_keys = sorted(ks)
            logger.minor(
                "collect_eval_strategies_from_runs: found multiple keys for path {}: {}",
                p,
                ks,
                dedup="message_stem",
                max_count=5,
            )

            for i, k in enumerate(lexico_keys):
                if i < len(lexico_keys) - 1 and lexico_keys[i + 1].startswith(k):
                    # Another key starts with this one; remove the shorter one
                    pass
                else:
                    keys.add(k)
        elif len(ks) == 1:
            # Single key for this path
            keys.add(ks[0])

    return sorted(keys)


def coordinate_all_analyzers_for_two_batches(dir_a: Path, dir_b: Optional[Path] = None) -> dict[str, list[Any]]:
    # Discover runs
    runs_a = discover_runs_in_batch_dir(dir_a)
    runs_b = discover_runs_in_batch_dir(dir_b) if dir_b else []

    setups_a = group_setups(runs_a)
    setups_b = group_setups(runs_b) if runs_b else []

    # Eval strategies from full keys
    eval_strategies = collect_eval_strategies_from_runs(runs_a + runs_b)

    # Instantiate analyzers
    analyzers = load_analyzers_from_env()

    logger.major(
        "COORDINATE_TWO_BATCHES: Running {} analyzers on {} setups and {} runs",
        len(analyzers),
        len(setups_a) + len(setups_b),
        len(runs_a) + len(runs_b),
    )
    logger.major("Eval strategies: {}", eval_strategies)
    logger.major("Analyzers: {}", analyzers)

    rvals: dict[str, list[Any]] = defaultdict(list)

    # Run per-run and per-setup analyzers
    for setups in (setups_a, setups_b):
        for setup in setups:
            setup_rvals = run_analyzers_on_setups([setup], analyzers=analyzers, eval_strategies=eval_strategies)
            for k, v in setup_rvals.items():
                rvals[k].extend(v)
            run_rvals = run_analyzers_on_runs(setup.runs, analyzers=analyzers, eval_strategies=eval_strategies)
            for k, v in run_rvals.items():
                rvals[k].extend(v)

    # Cross-setup analyzers when both provided
    if setups_a and setups_b:
        key = lambda s: (s.algo, s.domain, s.reasoning_mode, s.system_prompt)
        map_a = {key(s): s for s in setups_a}
        map_b = {key(s): s for s in setups_b}
        shared = sorted(set(map_a.keys()) & set(map_b.keys()))
        for k in shared:
            sa = map_a[k]
            sb = map_b[k]
            across_rvals = run_analyzers_across_setups([sa, sb], analyzers=analyzers, eval_strategies=eval_strategies)
            for k, v in across_rvals.items():
                rvals[k].extend(v)

    return dict(rvals)


def coordinate_all_analyzers_for_runs(run_paths: list[Path]) -> dict[str, list[Any]]:
    all_runs = []
    for run_path in run_paths:
        all_runs.extend(discover_runs_in_batch_dir(run_path))

    analyzers = load_analyzers_from_env()
    eval_strategies = collect_eval_strategies_from_runs(all_runs)

    logger.major("COORDINATE_RUNS: Running {} analyzers on {} runs", len(analyzers), len(all_runs))
    logger.major("Eval strategies: {}", eval_strategies)
    logger.major("Analyzers: {}", analyzers)

    return run_analyzers_on_runs(all_runs, analyzers=analyzers, eval_strategies=eval_strategies)


def coordinate_all_analyzers_for_setups(setup_paths: list[Path]) -> dict[str, list[Any]]:
    if len(setup_paths) == 2:
        return coordinate_all_analyzers_for_two_batches(setup_paths[0], setup_paths[1])

    all_runs = []
    for setup_path in setup_paths:
        all_runs.extend(discover_runs_in_batch_dir(setup_path))

    all_setups = group_setups(all_runs)

    analyzers = load_analyzers_from_env()
    eval_strategies = collect_eval_strategies_from_runs(all_runs)

    logger.major(
        "COORDINATE_SETUPS: Running {} analyzers on {} setups and {} runs",
        len(analyzers),
        len(all_setups),
        len(all_runs),
    )
    logger.major("Eval strategies: {}", eval_strategies)
    logger.major("Analyzers: {}", analyzers)

    rvals: dict[str, list[Any]] = defaultdict(list)

    across_rvals = run_analyzers_across_setups(all_setups, analyzers=analyzers, eval_strategies=eval_strategies)
    for k, v in across_rvals.items():
        rvals[k].extend(v)

    for setup in all_setups:
        setup_rvals = run_analyzers_on_setups([setup], analyzers=analyzers, eval_strategies=eval_strategies)
        for k, v in setup_rvals.items():
            rvals[k].extend(v)

    return dict(rvals)
