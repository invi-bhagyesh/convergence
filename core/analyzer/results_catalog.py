import os

from core.analyzer.schema import Analyzer, Run, Setup


class ResultsCatalogAnalyzer(Analyzer):
    """Build or incrementally update the results catalog's `runs` array.

    Writes to data/scratchpad/results_catalog_seed.json for convenience.
    """

    def supports_run(self) -> bool:
        return True

    def analyze_run(self, run: Run, *, eval_strategies: list[str]) -> None:
        if int(os.getenv("DEBUG", "0")) >= 2:
            print(f"[ResCat] 🔄 Analyzing run: {run.path}")

        # Get list of all analyzer classes
        analyzer_names = [cls.__name__ for cls in self.__class__.__bases__[0].__subclasses__()]

        entry = run.to_catalog_entry(analyzers=analyzer_names)
        for target in self._catalog_targets():
            cat = self._load_catalog(target)
            self._upsert_entry(cat, entry, field="runs")
            self._save_catalog(cat, target)

    def supports_setup(self) -> bool:
        return True

    def analyze_setup(self, setup: Setup, *, eval_strategies: list[str]) -> None:
        if int(os.getenv("DEBUG", "0")) >= 1:
            print(
                f"[ResCat] 🔄 Analyzing setup: {setup.algo}-{setup.domain}-{setup.reasoning_mode}-{setup.system_prompt}"
            )
        for run in setup.runs:
            self.analyze_run(run, eval_strategies=eval_strategies)

    def supports_across_setups(self) -> bool:
        return True

    def analyze_across_setups(self, setups: list[Setup], *, eval_strategies: list[str]) -> None:
        if int(os.getenv("DEBUG", "0")) >= 1:
            print(f"[ResCat] 🔄 Analyzing across setups: {len(setups)} setups")
        for setup in setups:
            self.analyze_setup(setup, eval_strategies=eval_strategies)
