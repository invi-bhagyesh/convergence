"""
Auxiliary analyses for the paper draft.

(1) ci_width_table.csv: per-model median/IQR of 90% CI widths for the four metrics,
    computed across all reasoning-only HARDMath2 runs.
(2) hmath_regression_by_difficulty.txt: re-run the 2FE regression on the "hard"
    subset (per-question mean correct_rate < 0.25) and on the "easy" subset
    (mean > 0.75). Also a combined sweep over a grid of difficulty cutoffs.
(3) figure1_main_results_combined.pdf: stitches the existing per-model
    bootstrap-density panels (log-log) above the all-models overlay (log-linear).
(4) pipeline_schematic.pdf: a plain matplotlib boxes diagram of the pipeline.

Run:
    python -m scripts.misc.paper_aux_analyses
"""

import json
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import utils.path_utils  # noqa: F401
from utils.io_utils import logger

RUNS_DIR = Path("data/runs")
ANALYSIS_DIR = Path("data/scratchpad/convergence_locality_analysis")
PAPER_DIR = Path("data/scratchpad/convergence_locality_paper")
FIG_DIR = PAPER_DIR / "figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

REASONING_HMATH_GLOB = "single-question-*-reasoning-only-hmath-Q*-*"
METRICS = [
    "convergence_log_linear",
    "locality_log_linear",
    "convergence_log_log",
    "locality_log_log",
]

MODEL_DISPLAY = {
    "deepseek-r1": "DeepSeek R1",
    "glm-5": "GLM-5",
    "kimi-k2-thinking": "Kimi K2",
    "minimax-m2": "MiniMax M2",
    "nemotron-3-nano": "Nemotron 3 Nano",
    "qwen-3-235b-a22b-thinking": "Qwen 3 235B",
    "qwen3-30b-a3b-thinking": "Qwen 3 30B",
    "step-3.5-flash": "Step 3.5 Flash",
}


def extract_model_from_dir(dir_name: str) -> str | None:
    import re

    m = re.match(r"single-question-(.+)-reasoning-only-hmath-Q\d+-\d+", dir_name)
    return m.group(1) if m else None


def analysis_1_ci_widths():
    rows = []
    for run_path in sorted(glob(str(RUNS_DIR / REASONING_HMATH_GLOB))):
        run_dir = Path(run_path)
        model = extract_model_from_dir(run_dir.name)
        if model is None or model not in MODEL_DISPLAY:
            continue
        ci_file = run_dir / "bootstrap_ci_results.json"
        if not ci_file.exists():
            continue
        with ci_file.open() as f:
            ci = json.load(f)
        cis = ci.get("confidence_intervals", {})
        row = {"model": model, "run_dir": run_dir.name}
        for metric in METRICS:
            if metric in cis:
                row[f"{metric}_lower"] = cis[metric]["lower"]
                row[f"{metric}_upper"] = cis[metric]["upper"]
                row[f"{metric}_width"] = cis[metric]["upper"] - cis[metric]["lower"]
                row[f"{metric}_point"] = cis[metric].get("point_estimate")
                row[f"{metric}_std"] = cis[metric].get("std")
        rows.append(row)
    df = pd.DataFrame(rows)
    n_runs = len(df)
    logger.major(f"Analysis 1: collected CI summaries from {n_runs} runs")

    summary_rows = []
    for model, group in df.groupby("model"):
        rec = {"model": model, "display": MODEL_DISPLAY[model], "n_runs": len(group)}
        for metric in METRICS:
            w = group[f"{metric}_width"].dropna()
            s = group[f"{metric}_std"].dropna() if f"{metric}_std" in group else pd.Series(dtype=float)
            rec[f"{metric}_width_median"] = w.median() if len(w) else float("nan")
            rec[f"{metric}_width_q25"] = w.quantile(0.25) if len(w) else float("nan")
            rec[f"{metric}_width_q75"] = w.quantile(0.75) if len(w) else float("nan")
            rec[f"{metric}_std_median"] = s.median() if len(s) else float("nan")
        summary_rows.append(rec)
    summary = pd.DataFrame(summary_rows).sort_values("display").reset_index(drop=True)
    out_csv = PAPER_DIR / "ci_width_table.csv"
    summary.to_csv(out_csv, index=False, float_format="%.6f")
    logger.major(f"Analysis 1: wrote {out_csv}")
    print("\n--- ci_width_table.csv (median width per metric, by model) ---")
    show = summary[["display", "n_runs"] + [f"{m}_width_median" for m in METRICS]]
    show.columns = ["model", "n_runs"] + [f"med({m.split('_')[0][:4]}.{m.split('_')[-2][:3]}.{m.split('_')[-1][:3]})" for m in METRICS]
    print(show.to_string(index=False))
    return df, summary


def analysis_2_regression_by_difficulty():
    summary_path = ANALYSIS_DIR / "hmath_correctness_summary.json"
    df = pd.read_json(summary_path, orient="records")
    df = df.dropna(subset=["correct_rate"]).copy()

    # Per-question mean correctness across models => question difficulty proxy
    q_diff = df.groupby("q_idx")["correct_rate"].mean().rename("q_mean_correct")
    df = df.join(q_diff, on="q_idx")

    out_lines = []
    out_lines.append("=" * 80)
    out_lines.append("DIFFICULTY-STRATIFIED REGRESSION (paper aux analysis 2)")
    out_lines.append("=" * 80)
    out_lines.append(
        f"\nBase pool: {len(df)} (model, question) observations across "
        f"{df['model'].nunique()} models and {df['q_idx'].nunique()} questions."
    )
    out_lines.append(
        f"Question difficulty proxy = per-question mean correct_rate across models. "
        f"Range: [{q_diff.min():.3f}, {q_diff.max():.3f}], median {q_diff.median():.3f}."
    )

    def run_2fe(subdf: pd.DataFrame, label: str) -> str:
        if len(subdf) < 25 or subdf["model"].nunique() < 2 or subdf["q_idx"].nunique() < 2:
            return f"\n[{label}] insufficient data (n={len(subdf)}, models={subdf['model'].nunique()}, questions={subdf['q_idx'].nunique()})\n"
        try:
            m = smf.ols(
                "correct_rate ~ convergence_log_linear + locality_log_linear + C(model) + C(q_idx)",
                data=subdf,
            ).fit()
        except Exception as e:
            return f"\n[{label}] regression failed: {e}\n"
        b = m.params
        se = m.bse
        t = m.tvalues
        p = m.pvalues
        lines = [
            f"\n--- [{label}] n={len(subdf)}, models={subdf['model'].nunique()}, questions={subdf['q_idx'].nunique()} ---",
            f"R^2 = {m.rsquared:.4f}, Adj R^2 = {m.rsquared_adj:.4f}, F = {m.fvalue:.3f}, F p = {m.f_pvalue:.3e}",
            f"convergence_log_linear: coef={b['convergence_log_linear']:+.4f}, se={se['convergence_log_linear']:.4f}, "
            f"t={t['convergence_log_linear']:+.3f}, p={p['convergence_log_linear']:.4f}",
            f"locality_log_linear:    coef={b['locality_log_linear']:+.4f}, se={se['locality_log_linear']:.4f}, "
            f"t={t['locality_log_linear']:+.3f}, p={p['locality_log_linear']:.4f}",
        ]
        return "\n".join(lines) + "\n"

    out_lines.append("\nDifficulty regimes:")
    hard = df[df["q_mean_correct"] < 0.25]
    easy = df[df["q_mean_correct"] > 0.75]
    mid = df[(df["q_mean_correct"] >= 0.25) & (df["q_mean_correct"] <= 0.75)]
    out_lines.append(f"  hard:   q_mean_correct < 0.25 -> {hard['q_idx'].nunique()} questions, {len(hard)} observations")
    out_lines.append(f"  middle: 0.25 <= q_mean_correct <= 0.75 -> {mid['q_idx'].nunique()} questions, {len(mid)} observations")
    out_lines.append(f"  easy:   q_mean_correct > 0.75 -> {easy['q_idx'].nunique()} questions, {len(easy)} observations")

    out_lines.append(run_2fe(hard, "hard subset"))
    out_lines.append(run_2fe(mid, "middle subset"))
    out_lines.append(run_2fe(easy, "easy subset"))
    out_lines.append(run_2fe(df, "full pool (recap)"))

    # Cutoff sweep
    out_lines.append("\nCutoff sweep on q_mean_correct (one-sided thresholds):")
    out_lines.append(f"{'cutoff':>8} {'side':>6} {'n':>5} {'qs':>3} {'conv coef':>10} {'p_conv':>8} {'loc coef':>10} {'p_loc':>8} {'R^2':>6}")
    for cut in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for side in ["lower", "upper"]:
            sub = df[df["q_mean_correct"] < cut] if side == "lower" else df[df["q_mean_correct"] >= cut]
            if len(sub) < 25 or sub["model"].nunique() < 2 or sub["q_idx"].nunique() < 2:
                continue
            try:
                m = smf.ols(
                    "correct_rate ~ convergence_log_linear + locality_log_linear + C(model) + C(q_idx)",
                    data=sub,
                ).fit()
                out_lines.append(
                    f"{cut:>8.2f} {side:>6} {len(sub):>5d} {sub['q_idx'].nunique():>3d} "
                    f"{m.params['convergence_log_linear']:>+10.4f} {m.pvalues['convergence_log_linear']:>8.4f} "
                    f"{m.params['locality_log_linear']:>+10.4f} {m.pvalues['locality_log_linear']:>8.4f} "
                    f"{m.rsquared:>6.3f}"
                )
            except Exception:
                continue

    out = "\n".join(out_lines)
    print(out)
    out_path = ANALYSIS_DIR / "hmath_regression_by_difficulty.txt"
    out_path.write_text(out)
    logger.major(f"Analysis 2: wrote {out_path}")


def analysis_3_figure1_combined():
    """Stitch the existing main bootstrap-density and overlaid figures into a single Figure 1."""
    import matplotlib.image as mpimg

    top = ANALYSIS_DIR / "plot2_per_model_bootstrap_scatter_density.png"
    bot = ANALYSIS_DIR / "plot3_with_references_log_linear.png"
    if not top.exists() or not bot.exists():
        logger.major(f"Analysis 3: missing inputs ({top.exists()=}, {bot.exists()=}); skipping.")
        return
    img_top = mpimg.imread(top)
    img_bot = mpimg.imread(bot)

    fig = plt.figure(figsize=(12, 14))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.06)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_top.imshow(img_top)
    ax_top.set_title("(a) Per-model bootstrap density, log-log scale", fontsize=11, loc="left")
    ax_top.axis("off")
    ax_bot = fig.add_subplot(gs[1, 0])
    ax_bot.imshow(img_bot)
    ax_bot.set_title("(b) All-model overlay with marginals, log-linear scale", fontsize=11, loc="left")
    ax_bot.axis("off")

    out_pdf = FIG_DIR / "figure1_main_results_combined.pdf"
    out_png = FIG_DIR / "figure1_main_results_combined.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.major(f"Analysis 3: wrote {out_pdf} and {out_png}")


def analysis_4_pipeline_schematic():
    """Two-row S-shaped pipeline schematic.

    Top row (left -> right): Question -> 256 trajectories -> segmentation +
    embedding -> EVoC clustering -> empirical transition matrix.
    A single vertical elbow on the right descends to the bottom row.
    Bottom row (right -> left): Resolvent W -> motif counts -> metrics ->
    bootstrap CIs. Adjacent-box arrows only; no diagonal or crossing arrows.
    """
    fig, ax = plt.subplots(figsize=(12.5, 6.0))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    BOX_W, BOX_H = 2.10, 1.55
    GAP_X = 0.30
    ROW1_Y = 3.55
    ROW2_Y = 0.85
    EDGE_TOP = "#3b5e7a"
    EDGE_BOT = "#7a3b3b"
    BG_TOP = ["#e6efff", "#cfe0f5", "#b6d0e8", "#9bbfdc", "#80aece"]
    BG_BOT = ["#f3c8c8", "#e9aaaa", "#dc9090", "#cc7777"]

    top_labels = [
        "Question $Q$\n(HARDMath2)",
        "256 reasoning\ntrajectories\n(OpenRouter, 8 models)",
        "Line segmentation\n$+$\nQwen3-Embedding-4B",
        "EVoC clustering\n(auto cluster count $n$)",
        "Empirical transition $P$\n$+$ visit counts",
    ]
    bot_labels_right_to_left = [
        "Resolvent $W$\n$W_{t+1}{=}(I{+}U_t)W_t$\n($\\gamma{=}0.985$)",
        "Motif counts\n$\\diamond$, V, $\\Lambda$",
        "Convergence and\nlocality metrics\n(log-linear, log-log)",
        "Bootstrap walk\nresampling\n$\\Rightarrow$ 90% CIs",
    ]

    LEFT_X = 0.2
    n_top = len(top_labels)

    # Top row
    top_x = [LEFT_X + i * (BOX_W + GAP_X) for i in range(n_top)]
    for i, label in enumerate(top_labels):
        ax.add_patch(plt.Rectangle((top_x[i], ROW1_Y), BOX_W, BOX_H,
                                   edgecolor=EDGE_TOP, facecolor=BG_TOP[i],
                                   linewidth=1.3, zorder=2))
        ax.text(top_x[i] + BOX_W / 2, ROW1_Y + BOX_H / 2, label,
                ha="center", va="center", fontsize=9.0, zorder=3)

    # Top horizontal arrows (only between adjacent boxes)
    ay = ROW1_Y + BOX_H / 2
    for i in range(n_top - 1):
        ax.annotate("", xy=(top_x[i + 1], ay), xytext=(top_x[i] + BOX_W, ay),
                    arrowprops=dict(arrowstyle="->", color=EDGE_TOP, lw=1.4),
                    zorder=1)

    # Bottom row, placed right -> left starting from the same x as top-right box
    n_bot = len(bot_labels_right_to_left)
    bot_x = [LEFT_X + (n_top - 1 - i) * (BOX_W + GAP_X) for i in range(n_bot)]
    for i, label in enumerate(bot_labels_right_to_left):
        ax.add_patch(plt.Rectangle((bot_x[i], ROW2_Y), BOX_W, BOX_H,
                                   edgecolor=EDGE_BOT, facecolor=BG_BOT[i],
                                   linewidth=1.3, zorder=2))
        ax.text(bot_x[i] + BOX_W / 2, ROW2_Y + BOX_H / 2, label,
                ha="center", va="center", fontsize=9.0, zorder=3)

    # Bottom horizontal arrows (right -> left)
    by = ROW2_Y + BOX_H / 2
    for i in range(n_bot - 1):
        ax.annotate("", xy=(bot_x[i + 1] + BOX_W, by), xytext=(bot_x[i], by),
                    arrowprops=dict(arrowstyle="->", color=EDGE_BOT, lw=1.4),
                    zorder=1)

    # Right-side vertical elbow joining top-right to bottom-right
    elbow_x = top_x[-1] + BOX_W / 2
    ax.annotate("", xy=(elbow_x, ROW2_Y + BOX_H), xytext=(elbow_x, ROW1_Y),
                arrowprops=dict(arrowstyle="->", color=EDGE_BOT, lw=1.4),
                zorder=1)

    # Title
    ax.text(LEFT_X + (n_top * (BOX_W + GAP_X) - GAP_X) / 2, 5.55,
            "Convergence and locality pipeline",
            ha="center", va="center", fontsize=12.5, fontweight="bold")

    out_pdf = FIG_DIR / "pipeline_schematic.pdf"
    out_png = FIG_DIR / "pipeline_schematic.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.major(f"Analysis 4: wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    analysis_1_ci_widths()
    print()
    analysis_2_regression_by_difficulty()
    print()
    analysis_3_figure1_combined()
    print()
    analysis_4_pipeline_schematic()
