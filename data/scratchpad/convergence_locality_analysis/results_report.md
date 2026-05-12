# Convergence-Locality Analysis: Results Report

**Date:** March 25, 2026

**Dataset:** HARDMath2 (63 questions), 256 reasoning trajectories per (model, question)

**Pipeline:** Trajectory generation (OpenRouter API) &rarr; Qwen3-Embedding-4B embeddings &rarr; EVoC clustering &rarr; Probability-weighted graph &rarr; Resolvent matrix W &rarr; Motif counts &rarr; Convergence/Locality metrics &rarr; Bootstrap CI

---

## 1. Models

Eight reasoning-only models were evaluated. Each model generated 256 independent reasoning trajectories for each of the 63 HARDMath2 questions.

| Model | Provider | Architecture | Questions |
|:------|:---------|:-------------|----------:|
| DeepSeek R1 | DeepSeek (China) | MoE | 63 |
| GLM-5 | Z.ai (China) | Dense | 63 |
| Kimi K2 | Moonshot AI (China) | MoE | 63 |
| MiniMax M2 | MiniMax (China) | 230B/10B MoE | 60 |
| Nemotron 3 Nano | NVIDIA (USA) | Dense | 61 |
| Qwen 3 235B | Alibaba (China) | 235B/22B MoE | 63 |
| Qwen 3 30B | Alibaba (China) | 30B/3B MoE | 56 |
| Step 3.5 Flash | StepFun (China) | 196B/11B MoE | 62 |

---

## 2. Per-Model Scatter and Density (Question-Level)

Each point represents one question (63 per model). Axes show log-log convergence (x) and log-log locality (y). Contours show kernel density estimates.

![Per-model scatter + density](plot1_per_model_question_scatter_density.png)

---

## 3. Per-Model Bootstrap Scatter and Density

Same layout, but with 100 bootstrap samples per question overlaid as translucent dots. Contours are drawn over the bootstrap cloud.

![Per-model bootstrap scatter + density](plot2_per_model_bootstrap_scatter_density.png)

---

## 4. Overlaid Model Comparison (Log-Log)

All eight models overlaid on a single convergence vs. locality plane (log-log scale). Marginal density plots on top and right axes. Dashed vertical/horizontal lines mark each model's median.

![Overlaid density contours (log-log)](plot3_with_references_log_log.png)

---

## 5. Overlaid Model Comparison (Log-Linear)

Same comparison in log-linear metric space.

![Overlaid density contours (log-linear)](plot3_with_references_log_linear.png)

---

## 6. Summary Statistics

Per-model means and standard deviations for convergence (log-linear), locality (log-linear), and GPT-5.2-judged correctness rate.

| Model | N | Convergence | Locality | Correct Rate |
|:------|--:|:-----------:|:--------:|:------------:|
| DeepSeek R1 | 63 | 0.555 (0.331) | 0.220 (0.127) | 41.6% (39.6%) |
| GLM-5 | 63 | 0.506 (0.331) | 0.229 (0.123) | 47.1% (42.2%) |
| Kimi K2 | 63 | 0.628 (0.380) | 0.239 (0.167) | 41.1% (43.3%) |
| MiniMax M2 | 60 | 0.658 (0.340) | 0.225 (0.127) | 42.1% (38.6%) |
| Nemotron 3 Nano | 61 | 0.817 (0.536) | 0.304 (0.258) | 37.7% (38.8%) |
| Qwen 3 235B | 63 | 0.566 (0.368) | 0.212 (0.129) | 45.4% (42.3%) |
| Qwen 3 30B | 56 | 0.500 (0.320) | 0.209 (0.111) | 44.5% (40.3%) |
| Step 3.5 Flash | 62 | 0.583 (0.376) | 0.245 (0.138) | 44.3% (42.2%) |

**Overall:** 491 observations, 43.0% mean correctness rate.

Values in parentheses are standard deviations across questions.

---

## 7. Regression Analysis

Three OLS specifications regressing correctness rate on convergence and locality.

### 7.1 Pooled OLS

*correct_rate ~ convergence + locality*

| | Coef | Std Err | t | p |
|:--|-----:|--------:|--:|--:|
| Intercept | 0.501 | 0.044 | 11.28 | <0.001 |
| Convergence | -0.057 | 0.047 | -1.20 | 0.231 |
| Locality | -0.156 | 0.118 | -1.32 | 0.189 |

**R-squared: 0.006.** Neither regressor is significant at the 5% level.

### 7.2 One-Way Fixed Effects (Model FE)

*correct_rate ~ convergence + locality + C(model)*

| | Coef | Std Err | t | p |
|:--|-----:|--------:|--:|--:|
| Convergence | -0.047 | 0.049 | -0.95 | 0.343 |
| Locality | -0.142 | 0.121 | -1.17 | 0.243 |

**R-squared: 0.009.** Model fixed effects absorb negligible variance; no model dummy is individually significant. Convergence and locality remain insignificant.

### 7.3 Two-Way Fixed Effects (Model + Question FE)

*correct_rate ~ convergence + locality + C(model) + C(question)*

| | Coef | Std Err | t | p |
|:--|-----:|--------:|--:|--:|
| Convergence | **-0.045** | 0.020 | -2.24 | **0.026** |
| Locality | 0.028 | 0.050 | 0.56 | 0.578 |

**R-squared: 0.883.** After absorbing question difficulty (which accounts for the vast majority of variance), convergence becomes statistically significant at the 5% level: a one-unit increase in log-linear convergence is associated with a 4.5 percentage-point decrease in correctness rate. Locality is not significant.

---

## 8. Interpretation

1. **Question difficulty dominates.** The jump from R-squared = 0.006 (pooled) to R-squared = 0.883 (two-way FE) confirms that nearly all variance in correctness comes from question-level difficulty, not model-level differences.

2. **Convergence has a small, significant negative association with correctness** (2FE: coef = -0.045, p = 0.026). Higher convergence in the reasoning graph is associated with slightly lower correctness, conditional on question difficulty. One interpretation is that greater convergence in reasoning traces reflects premature narrowing of the search space.

3. **Locality is not predictive of correctness** in any specification.

4. **Model fixed effects are small.** No individual model dummy is significant in either the 1FE or 2FE specifications, suggesting that the eight models achieve similar correctness rates after controlling for question difficulty.

5. **Models cluster tightly in the convergence-locality plane** (log-log), with Nemotron 3 Nano as the clear outlier (higher convergence, more dispersed locality). The remaining seven models occupy a compact region with overlapping density contours.

---

## 9. Validation: Discrete Random Walk Simulation

To confirm that the log-linear convergence and locality metrics behave as intended, we construct a discrete random walk on the integers with two independent parameters:

- **d** (drift probability, 0.5–0.9): controls how strongly the walk is attracted back to the origin. Higher d should increase convergence.
- **L** (mean step size, 1–16): controls the geometric step-size distribution. Larger L means longer jumps and lower locality.

We simulate 51,200 walks of 2,048 steps each for every point on a 5x5 grid of (d, L) values. Each walk is converted into a transition graph and processed through the same resolvent-based pipeline used for reasoning trajectories.

![Discrete walk: log-linear convergence and locality](discrete_walk_two_panel_loglinear.png)

The d = 0.5 (unbiased) case is omitted: with no restoring force the walk is non-stationary, producing erratic metric estimates that obscure the clean parametric trends visible at d >= 0.6.

**Left panel (Convergence):** Convergence is approximately flat across L values but increases with d, confirming that drift controls convergence independently of step size.

**Right panel (Locality):** Locality decreases monotonically with L for all d values, confirming that step size controls locality. At small L (nearest-neighbor walks), locality is high; at large L (long jumps), locality approaches zero. The ordering by d is secondary, confirming approximate independence of the two parameters.
