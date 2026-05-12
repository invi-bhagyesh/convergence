"""Run the three OLS specifications and add heteroskedasticity diagnostics.

Loads the cached per-(model, question) correctness summary that
scripts/misc/verify_hmath_correctness.py writes, then for each of the
pooled, 1FE, and 2FE specifications produces:

  * The canonical statsmodels OLS summary (verbatim).
  * The Breusch-Pagan test for homoskedasticity (against the regressors and
    fixed-effect dummies).
  * The White test for homoskedasticity (against squared and cross terms of
    the regressors only, since adding fixed-effect cross terms blows up the
    matrix and is not the intended use).
  * Heteroskedasticity-consistent standard errors (HC3) and the corresponding
    coefficient table.

Output goes to data/scratchpad/convergence_locality_analysis/
hmath_regression_with_hetero_diagnostics.txt.
"""

import sys
from pathlib import Path

import utils.path_utils  # noqa: F401
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.diagnostic as smd
from utils.io_utils import logger

OUTPUT_DIR = Path("data/scratchpad/convergence_locality_analysis")
SUMMARY_PATH = OUTPUT_DIR / "hmath_correctness_summary.json"


def main() -> None:
    df = pd.read_json(SUMMARY_PATH)
    df_valid = df.dropna(subset=["correct_rate"]).copy()
    n = len(df_valid)
    logger.major(f"Loaded {n} valid (model, question) observations from {SUMMARY_PATH}")

    out_lines: list[str] = []

    def section(title: str) -> None:
        out_lines.append("")
        out_lines.append("=" * 80)
        out_lines.append(title)
        out_lines.append("=" * 80)

    def subsection(title: str) -> None:
        out_lines.append("")
        out_lines.append("-" * 80)
        out_lines.append(title)
        out_lines.append("-" * 80)

    specs = {
        "Pooled": "correct_rate ~ convergence_log_linear + locality_log_linear",
        "1FE (model)":
            "correct_rate ~ convergence_log_linear + locality_log_linear "
            "+ C(model)",
        "2FE (model + question)":
            "correct_rate ~ convergence_log_linear + locality_log_linear "
            "+ C(model) + C(q_idx)",
    }

    for name, formula in specs.items():
        section(f"Specification: {name}")
        out_lines.append(f"Formula: {formula}")

        model = smf.ols(formula, data=df_valid).fit()

        subsection("Canonical OLS summary (default standard errors)")
        out_lines.append(str(model.summary()))

        # Breusch-Pagan test against the regressors and fixed-effect dummies.
        subsection(
            "Breusch-Pagan test for homoskedasticity\n"
            "  H0: residual variance is independent of the regressors.\n"
            "  Implementation: statsmodels.stats.diagnostic.het_breuschpagan."
        )
        bp_lm, bp_lm_p, bp_f, bp_f_p = smd.het_breuschpagan(
            model.resid, model.model.exog
        )
        out_lines.append(f"  LM statistic         = {bp_lm:.4f}")
        out_lines.append(f"  LM p-value           = {bp_lm_p:.4g}")
        out_lines.append(f"  F statistic          = {bp_f:.4f}")
        out_lines.append(f"  F p-value            = {bp_f_p:.4g}")
        bp_reject = bp_lm_p < 0.05
        out_lines.append(
            f"  Verdict at alpha=0.05: "
            f"{'reject H0 (heteroskedastic)' if bp_reject else 'cannot reject H0'}"
        )

        # White test for homoskedasticity. Only meaningful when the design
        # matrix has bounded squared cross terms; for the 2FE spec the test
        # would otherwise have more regressors than observations, so we
        # restrict the auxiliary regression to the structural variables
        # convergence and locality.
        subsection(
            "White test for homoskedasticity (structural variables only)\n"
            "  H0: residual variance is independent of the regressors and\n"
            "  their squared and cross terms.\n"
            "  Implementation: statsmodels.stats.diagnostic.het_white\n"
            "  on the residuals against [conv, loc, conv^2, loc^2, conv*loc]."
        )
        # Build the auxiliary design matrix manually so the test scales to 2FE.
        import numpy as np
        conv = df_valid["convergence_log_linear"].to_numpy()
        loc = df_valid["locality_log_linear"].to_numpy()
        const = np.ones_like(conv)
        aux_exog = np.column_stack([const, conv, loc])
        try:
            w_lm, w_lm_p, w_f, w_f_p = smd.het_white(model.resid, aux_exog)
            out_lines.append(f"  LM statistic         = {w_lm:.4f}")
            out_lines.append(f"  LM p-value           = {w_lm_p:.4g}")
            out_lines.append(f"  F statistic          = {w_f:.4f}")
            out_lines.append(f"  F p-value            = {w_f_p:.4g}")
            w_reject = w_lm_p < 0.05
            out_lines.append(
                f"  Verdict at alpha=0.05: "
                f"{'reject H0 (heteroskedastic)' if w_reject else 'cannot reject H0'}"
            )
        except Exception as e:
            out_lines.append(f"  White test failed: {e}")
            w_reject = False

        # If either test rejects, also compute HC3 robust SEs and report
        # the structural coefficients with the corrected p-values.
        if bp_reject or w_reject:
            subsection(
                "Heteroskedasticity-consistent standard errors (HC3)\n"
                "  Refits the same OLS estimates with HC3 robust covariance."
            )
            model_hc3 = smf.ols(formula, data=df_valid).fit(cov_type="HC3")
            out_lines.append(str(model_hc3.summary()))
        else:
            subsection("HC3 robust standard errors not reported "
                       "(no evidence of heteroskedasticity).")

    out_path = OUTPUT_DIR / "hmath_regression_with_hetero_diagnostics.txt"
    out_path.write_text("\n".join(out_lines))
    logger.major(f"Wrote {out_path}")


if __name__ == "__main__":
    sys.exit(main() or 0)
