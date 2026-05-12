import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant
from statsmodels.stats.outliers_influence import OLSInfluence

from core.analyzer.schema import Analyzer, Setup
from utils.analyzer_utils import get_run_metric
from utils.io_utils import dump_file


def _one_hot(series: list[str], name: str) -> pd.DataFrame:
    # Prefix levels with column name for informative terms, e.g., model=..., system_prompt=...
    return pd.get_dummies(pd.Series(series), drop_first=True, prefix=name, prefix_sep="=")


@dataclass
class RegressionResult:
    coef: np.ndarray
    pvalues: np.ndarray
    cooks_threshold: float
    outlier_idx: list[int]


class CausalAttributionAnalyzer(Analyzer):
    """Regress outcome metric on setup/config features (eval-agnostic).

    Uses conservative Cook's distance threshold to identify outliers and reports stability.
    """

    def _build_dataframe(self, setup: Setup, algo: str) -> pd.DataFrame:
        rows = []
        seen_dirs: set[str] = set()
        for run in setup.runs:
            run_dir_key = str(getattr(run.files, "run_dir", ""))
            if run_dir_key in seen_dirs:
                continue
            y = get_run_metric(run, algo)
            if y is None:
                continue
            row = {
                "y": y,
                "model": run.policy,
                "system_prompt": run.system_prompt or "none",
            }
            # include known algo config keys if present
            cfg = run.algo_configs.get(algo)
            if cfg is not None and hasattr(cfg, "to_dict"):
                for k, v in cfg.to_dict().items():
                    # keep only simple scalars or short strings
                    if isinstance(v, (int, float, str)):
                        row[f"cfg_{k}"] = v
            rows.append(row)
            seen_dirs.add(run_dir_key)
        df = pd.DataFrame(rows)
        return df

    def _fit_with_outliers(self, df: pd.DataFrame) -> tuple[RegressionResult, RegressionResult]:
        # X: one-hot for categorical features; numeric passthrough for cfg_*
        cat_cols = [c for c in ["model", "system_prompt"] if c in df.columns]
        X_cat = pd.concat([_one_hot(df[c], c) for c in cat_cols], axis=1) if cat_cols else pd.DataFrame()
        # coerce cfg_* to numeric
        cfg_cols = [c for c in df.columns if c.startswith("cfg_")]
        X_num = df[cfg_cols].apply(pd.to_numeric, errors="coerce") if cfg_cols else pd.DataFrame()
        X = pd.concat([X_cat, X_num], axis=1)
        if X.empty:
            X = pd.DataFrame({"const": [1.0] * len(df)})
        else:
            X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
            X = add_constant(X, has_constant="add")
        # ensure numpy float arrays
        X_arr = X.values.astype(float)
        y = pd.to_numeric(df["y"], errors="coerce").fillna(0.0).values.astype(float)

        # If model is saturated or nearly saturated (df_resid <= 0), reduce features automatically
        n, k = len(y), X_arr.shape[1]
        if n - k <= 2 and k > 1:
            # Rank feature columns by absolute correlation with y (ignore constant column index 0)
            corrs = []
            for j in range(1, k):
                xj = X_arr[:, j]
                if np.allclose(xj.std(), 0):
                    corr = 0.0
                else:
                    corr = float(np.corrcoef(xj, y)[0, 1])
                    if np.isnan(corr):
                        corr = 0.0
                corrs.append((j, abs(corr)))
            corrs.sort(key=lambda t: t[1], reverse=True)
            # ensure df_resid >= 2 => total columns kept (including const) <= n - 2
            keep_m = max(1, n - 3)
            keep_idx = [0] + [j for j, _ in corrs[:keep_m]]
            X_arr = X_arr[:, keep_idx]

        # Fit using pandas DataFrame with column names preserved when possible
        X_named = X.copy()
        if X_named.shape[1] != X_arr.shape[1]:
            # If reduced, rebuild a DataFrame with matching columns
            cols = (
                [X.columns[0]] + [X.columns[j] for j in range(1, X.shape[1]) if j in keep_idx]
                if "keep_idx" in locals()
                else list(X.columns)
            )
            X_named = pd.DataFrame(X_arr, columns=cols)
        # Ensure numeric dtype for statsmodels
        X_named = X_named.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
        model = OLS(y, X_named).fit()
        infl = OLSInfluence(model)
        cooks = infl.cooks_distance[0]
        n = len(y)
        cooks_thr = 4 / n if n > 0 else float("inf")
        outliers = np.where(cooks > cooks_thr)[0].tolist()

        res_all = RegressionResult(
            coef=np.asarray(model.params),
            pvalues=np.asarray(model.pvalues),
            cooks_threshold=cooks_thr,
            outlier_idx=outliers,
        )

        # Refit without outliers (conservative)
        if outliers:
            mask = np.ones(n, dtype=bool)
            mask[outliers] = False
            # If masking makes df_resid too small, reduce features again on masked data
            X_mask = X_named.loc[mask]
            y_mask = y[mask]
            n2, k2 = X_mask.shape[0], X_mask.shape[1]
            if n2 - k2 <= 2 and k2 > 1:
                corrs = []
                # columns: first is const
                for name in X_mask.columns[1:]:
                    xj = X_mask[name].values
                    if np.allclose(xj.std(), 0):
                        corr = 0.0
                    else:
                        c = float(np.corrcoef(xj, y_mask)[0, 1])
                        corr = 0.0 if np.isnan(c) else abs(c)
                    corrs.append((name, corr))
                corrs.sort(key=lambda t: t[1], reverse=True)
                keep_names = [X_mask.columns[0]] + [name for name, _ in corrs[: max(1, n2 - 3)]]
                X_mask = X_mask[keep_names]
            model2 = OLS(y_mask.astype(float), X_mask).fit()
            res_clean = RegressionResult(
                coef=np.asarray(model2.params),
                pvalues=np.asarray(model2.pvalues),
                cooks_threshold=cooks_thr,
                outlier_idx=[],
            )
        else:
            res_clean = res_all

        return res_all, res_clean

    @staticmethod
    def _reduce_features_dataframe(X_df: pd.DataFrame, y: np.ndarray, min_df_resid: int = 2) -> pd.DataFrame:
        """Reduce columns to avoid saturated models while preserving column names.

        Keeps the first column assumed to be the constant; ranks remaining by |corr| with y.
        Ensures residual degrees of freedom >= min_df_resid.
        """
        n, k = X_df.shape
        if k == 0:
            return X_df
        if n - k > min_df_resid:
            return X_df
        const_col = X_df.columns[0]
        candidates = [c for c in X_df.columns if c != const_col]
        scores: list[tuple[str, float]] = []
        for name in candidates:
            arr = X_df[name].values
            if np.allclose(arr.std(), 0):
                score = 0.0
            else:
                c = float(np.corrcoef(arr, y)[0, 1])
                score = 0.0 if np.isnan(c) else abs(c)
            scores.append((name, score))
        scores.sort(key=lambda t: t[1], reverse=True)
        max_keep = max(1, n - (min_df_resid + 1))  # excluding const
        keep_cols = [const_col] + [name for name, _ in scores[:max_keep]]
        return X_df[keep_cols]

    def supports_setup(self) -> bool:
        return True

    def analyze_setup(self, setup: Setup, *, eval_strategies: list[str]) -> None:
        if not eval_strategies:
            return
        # Run attribution for each requested eval strategy key
        for algo in [str(a) for a in eval_strategies]:
            df = self._build_dataframe(setup, algo)
            if len(df) < 4:
                continue

            # Save summary csv under the specific algo_str_repr
            out_dir = self.make_output_dir(
                algo_str_repr=algo,
                model_or_all="ALL",
                obj=setup,
            )
            if (out_dir / "causal_attribution" / "figs" / "fitted_vs_observed_all.pdf").exists() and not int(
                os.getenv("ANALYZER_OVERWRITE", "0")
            ):
                if int(os.getenv("DEBUG", "0")):
                    print(
                        f"[CausalAttr] INFO: Skipping {algo} for setup {setup.algo}.{setup.domain}.{setup.reasoning_mode} because it already exists"
                    )
                continue

            (out_dir / "causal_attribution").mkdir(parents=True, exist_ok=True)

            res_all, res_clean = self._fit_with_outliers(df)
            dm_path = out_dir / "causal_attribution" / "design_matrix.csv"
            df.to_csv(dm_path, index=False)

            # Coeff and p-values table
            # Refit models to access labels and standard errors / conf-int using named design matrices
            # Rebuild X with names and apply the same feature-reduction logic
            cat_cols = [c for c in ["model", "system_prompt"] if c in df.columns]
            X_cat = pd.concat([_one_hot(df[c], c) for c in cat_cols], axis=1) if cat_cols else pd.DataFrame()
            cfg_cols = [c for c in df.columns if c.startswith("cfg_")]
            X_num = df[cfg_cols].apply(pd.to_numeric, errors="coerce") if cfg_cols else pd.DataFrame()
            X = pd.concat([X_cat, X_num], axis=1)
            if X.empty:
                X = pd.DataFrame({"const": [1.0] * len(df)})
            else:
                X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
                X = add_constant(X, has_constant="add")
            y = pd.to_numeric(df["y"], errors="coerce").fillna(0.0).values.astype(float)
            X_all = self._reduce_features_dataframe(X, y, min_df_resid=2)
            X_all = X_all.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
            m_all = OLS(y, X_all).fit()
            mask = np.ones(len(y), dtype=bool)
            if len(res_all.outlier_idx) > 0:
                mask[res_all.outlier_idx] = False
            X_clean = self._reduce_features_dataframe(X.loc[mask], y[mask], min_df_resid=2)
            X_clean = X_clean.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
            m_clean = OLS(y[mask], X_clean).fit()

            def summary_df(m):
                se = m.bse
                tvals = m.tvalues
                pvals = m.pvalues
                ci = m.conf_int(alpha=0.05)
                terms = list(m.params.index) if hasattr(m.params, "index") else [f"x{i}" for i in range(len(m.params))]
                # De-uglify terms: const->intercept; keep informative one-hot names like "model=Qwen3..."
                clean_terms = []
                for t in terms:
                    if str(t).lower() in ("const", "intercept"):
                        clean_terms.append("intercept")
                    else:
                        clean_terms.append(str(t))
                return pd.DataFrame(
                    {
                        "term": clean_terms,
                        "coef": np.asarray(m.params),
                        "se": np.asarray(se),
                        "t": np.asarray(tvals),
                        "p": np.asarray(pvals),
                        "ci_low": np.asarray(ci[0] if isinstance(ci, pd.DataFrame) else ci[:, 0]),
                        "ci_high": np.asarray(ci[1] if isinstance(ci, pd.DataFrame) else ci[:, 1]),
                    }
                )

            df_all = summary_df(m_all)
            df_clean = summary_df(m_clean)
            coef_table = df_all.merge(df_clean, on="term", how="outer", suffixes=("_all", "_clean"))
            coef_table.to_csv(out_dir / "causal_attribution" / "coefficients.csv", index=False)

            # Outlier indices
            dump_file(
                out_dir / "causal_attribution" / "outliers.txt",
                f"Cook's threshold: {res_all.cooks_threshold}\nIndices: "
                + (",".join(map(str, res_all.outlier_idx)) if res_all.outlier_idx else "[]"),
            )

            # Save raw statsmodels summaries
            dump_file(out_dir / "causal_attribution" / "summary_all.txt", m_all.summary().as_text())
            dump_file(out_dir / "causal_attribution" / "summary_clean.txt", m_clean.summary().as_text())

            # Basic visualizations: fitted vs observed and residual histogram
            (out_dir / "causal_attribution" / "figs").mkdir(parents=True, exist_ok=True)
            plt.clf()
            plt.figure(figsize=(5, 4))
            plt.scatter(m_all.fittedvalues, y, s=12)
            plt.xlabel("Fitted (all)")
            plt.ylabel("Observed y")
            plt.tight_layout()
            plt.savefig(out_dir / "causal_attribution" / "figs" / "fitted_vs_observed_all.pdf")
            plt.close()

            plt.clf()
            plt.figure(figsize=(5, 4))
            plt.hist(m_all.resid, bins=30)
            plt.xlabel("Residuals (all)")
            plt.tight_layout()
            plt.savefig(out_dir / "causal_attribution" / "figs" / "residuals_hist_all.pdf")
            plt.close()
