import os

import matplotlib.pyplot as plt
import numpy as np

from core.analyzer.schema import Analyzer, Setup
from utils.analyzer_utils import abbreviate_names, get_run_metric
from utils.stats_utils import scatter_with_outliers_and_ci


class EvaluationRelationshipAnalyzer(Analyzer):
    def __init__(self) -> None:
        super().__init__()
        self._debug = int(os.getenv("DEBUG", "0"))

    @staticmethod
    def _diff_mid(a: str, b: str) -> tuple[str, str]:
        abbreviated_names, _, _ = abbreviate_names([a, b])
        a_mid, b_mid = abbreviated_names
        a_mid, b_mid = a_mid.strip("-_ ."), b_mid.strip("-_ .")
        return (a_mid or a, b_mid or b)

    """Regress one eval strategy against another, agnostic to strategy names.

    Usage: pass eval_strategies=[A, B]; we regress B ~ A at setup or across setups.
    """

    def _collect_pairs(self, setup: Setup, a: str, b: str) -> tuple[list[float], list[float]]:
        """Collect per-run scalar metrics for both strategies, aligned by run.

        One point per run directory that contains both `a` and `b` bias files.
        """
        xs, ys = [], []
        seen_dirs: set[str] = set()
        for run in setup.runs:
            run_dir_key = str(getattr(run.files, "run_dir", ""))
            if run_dir_key in seen_dirs:
                continue
            if a not in run.files.bias_files or b not in run.files.bias_files:
                continue
            va = get_run_metric(run, a)
            vb = get_run_metric(run, b)
            if va is None or vb is None:
                continue
            xs.append(float(va))
            ys.append(float(vb))
            seen_dirs.add(run_dir_key)
        return xs, ys

    def supports_setup(self) -> bool:
        return True

    def analyze_setup(self, setup: Setup, *, eval_strategies: list[str]) -> None:
        if len(eval_strategies) < 2:
            return
        from itertools import combinations

        pairs = list(combinations([str(s) for s in eval_strategies], 2))
        if self._debug >= 1:
            print(f"[EvalRel] setup={setup.algo}/{setup.domain}/{setup.reasoning_mode} pairs={len(pairs)}")
        for a, b in pairs:
            xs, ys = self._collect_pairs(setup, a, b)
            if len(xs) < 3:
                if self._debug >= 2:
                    print(
                        f"[EvalRel] skip pair a={a} b={b} n={len(xs)} (runs={len(set(str(getattr(r.files, 'run_dir', '')) for r in setup.runs))})"
                    )
                continue

            out_dir = self.make_output_dir(
                algo_str_repr=f"{setup.algo_str_repr}__{a}_vs_{b}",
                model_or_all="ALL",
                extra="eval_relationship",
                obj=setup,
            )
            a_s, b_s = self._diff_mid(a, b)
            if (out_dir / f"{a_s}_vs_{b_s}.pdf").exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
                if int(os.getenv("DEBUG", "0")):
                    print(
                        f"[EvalRel] INFO: Skipping {a_s} vs {b_s} for setup {setup.algo}.{setup.domain}.{setup.reasoning_mode} because it already exists"
                    )
                continue

            if self._debug >= 1:
                print(f"[EvalRel] writing {out_dir}")

            xs_arr, ys_arr = np.array(xs), np.array(ys)
            A = np.vstack([xs_arr, np.ones(len(xs_arr))]).T
            coef, intercept = np.linalg.lstsq(A, ys_arr, rcond=None)[0]

            # Abbreviate long labels
            def abbr(s: str, maxlen: int = 48) -> str:
                return (s[: maxlen - 3] + "...") if len(s) > maxlen else s

            scatter_with_outliers_and_ci(
                xs_arr,
                ys_arr,
                xlabel=abbr(a_s),
                ylabel=abbr(b_s),
                title=f"{abbr(b_s)} vs {abbr(a_s)}",
                include_stats_in_title=True,
            )
            plt.savefig(out_dir / f"{a_s}_vs_{b_s}.pdf")
            plt.close()

    def supports_across_setups(self) -> bool:
        return True

    def analyze_across_setups(self, setups: list[Setup], *, eval_strategies: list[str]) -> None:
        if len(eval_strategies) < 2:
            return
        # Pool pairs across setups with the same domain/mode
        from itertools import combinations

        exemplar = setups[0]
        for a, b in combinations([str(s) for s in eval_strategies], 2):
            xs, ys = [], []
            for s in setups:
                if s.domain != exemplar.domain or s.reasoning_mode != exemplar.reasoning_mode:
                    continue
                x, y = self._collect_pairs(s, a, b)
                xs.extend(x)
                ys.extend(y)
            if len(xs) < 3:
                continue
            xs_arr, ys_arr = np.array(xs), np.array(ys)

            out_dir = self.make_output_dir(
                algo_str_repr=f"{exemplar.domain}-{exemplar.reasoning_mode}__{a}_vs_{b}",
                system_prompt=(
                    "ALL" if any(s.system_prompt != exemplar.system_prompt for s in setups) else exemplar.system_prompt
                ),
                model_or_all="ALL",
                extra="eval_relationship_pooled",
                obj=exemplar,
            )
            a_s, b_s = self._diff_mid(a, b)
            if (out_dir / f"pooled_{a_s}_vs_{b_s}.pdf").exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
                if int(os.getenv("DEBUG", "0")):
                    print(f"[EvalRel] INFO: Skipping pooled {a_s} vs {b_s} because it already exists")
                continue

            scatter_with_outliers_and_ci(
                xs_arr,
                ys_arr,
                xlabel=a_s,
                ylabel=b_s,
                title=f"Pooled {b_s} vs {a_s}",
                include_stats_in_title=True,
            )
            plt.tight_layout()
            plt.savefig(out_dir / f"pooled_{a_s}_vs_{b_s}.pdf")
            plt.close()
