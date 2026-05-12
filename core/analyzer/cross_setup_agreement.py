import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

from core.analyzer.schema import Analyzer, Setup
from utils.analyzer_utils import get_per_trajectory_scores, get_run_metric
from utils.stats_utils import scatter_with_outliers_and_ci


class CrossSetupAgreementAnalyzer(Analyzer):
    """Agreement across ≥2 setups.

    If possible, align per-trajectory by problem id and policy. Otherwise, use run-level aggregates.
    """

    def _align_by_trajectory(self, setup_a: Setup, setup_b: Setup, algo: str) -> tuple[list[float], list[float]]:
        # map: (policy, problem_id) -> score
        def collect(setup: Setup) -> dict[tuple[str, str], float]:
            m: dict[tuple[str, str], float] = {}
            for run in setup.runs:
                per_traj = get_per_trajectory_scores(run, algo)
                for pid, val in per_traj.items():
                    m[(run.policy, pid)] = val
            return m

        a_map = collect(setup_a)
        b_map = collect(setup_b)
        xs, ys = [], []
        for key, aval in a_map.items():
            bval = b_map.get(key)
            if bval is None:
                continue
            xs.append(aval)
            ys.append(bval)
        return xs, ys

    def _align_by_run(self, setup_a: Setup, setup_b: Setup, algo: str) -> tuple[list[float], list[float]]:
        # aggregate per run metric
        def collect(setup: Setup) -> dict[str, float]:
            m: dict[str, float] = {}
            for run in setup.runs:
                v = get_run_metric(run, algo)
                if v is not None:
                    m[run.policy] = v
            return m

        a_map = collect(setup_a)
        b_map = collect(setup_b)
        xs, ys = [], []
        for model, aval in a_map.items():
            if model in b_map:
                xs.append(aval)
                ys.append(b_map[model])
        return xs, ys

    def supports_across_setups(self) -> bool:
        return True

    def analyze_across_setups(self, setups: list[Setup], *, eval_strategies: list[str]) -> None:
        if not eval_strategies or len(setups) < 2:
            return
        algo = str(eval_strategies[0])

        # Compare each pair that shares domain/mode
        for i in range(len(setups)):
            for j in range(i + 1, len(setups)):
                a, b = setups[i], setups[j]
                if a.domain != b.domain or a.reasoning_mode != b.reasoning_mode:
                    continue
                level = "trajectory"

                out_dir = self.make_output_dir(
                    system_prompt=("ALL" if a.system_prompt != b.system_prompt else a.system_prompt),
                    model_or_all="ALL",
                    extra=f"cross_agreement_{level}",
                    obj=a,
                )

                if (out_dir / f"{a.system_prompt}_vs_{b.system_prompt}.pdf").exists() and not int(
                    os.getenv("ANALYZER_OVERWRITE", "0")
                ):
                    if int(os.getenv("DEBUG", "0")):
                        print(
                            f"[CrossSetupAgreement] INFO: Skipping {a.system_prompt} vs {b.system_prompt} because it already exists"
                        )
                    continue

                xs, ys = self._align_by_trajectory(a, b, algo)
                if len(xs) < 3:
                    xs, ys = self._align_by_run(a, b, algo)
                    level = "run"
                if len(xs) < 3:
                    continue

                tau, p = kendalltau(xs, ys)

                # scatter with fit
                plt.clf()
                scatter_with_outliers_and_ci(
                    np.array(xs),
                    np.array(ys),
                    xlabel=f"{a.system_prompt}",
                    ylabel=f"{b.system_prompt}",
                    title=f"Kendall tau={tau:.3f} (p={p:.3g})",
                )
                plt.savefig(out_dir / f"{a.system_prompt}_vs_{b.system_prompt}.pdf")
                plt.close()
