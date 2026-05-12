import os
from dataclasses import dataclass
from typing import Literal, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")  # Use non-interactive backend
import shutil

from sklearn.calibration import calibration_curve

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.domain.schema import BinaryProblem, ProblemDomain
from core.policy.schema import Policy, Sample
from core.reasoning.schema import ReasoningMode, ReasoningTrajectory
from utils.io_utils import complete_path, concate_first_letters


@dataclass
class GroundTruthAccuracyConfig(AlgoConfig):
    metric: Literal["brier", "cross_entropy"] = "brier"
    mode: Literal["initial", "eventual", "difference"] = "eventual"

    @classmethod
    def from_env(cls) -> "GroundTruthAccuracyConfig":
        import os

        return cls(
            metric=os.getenv("ACCURACY_METRIC", "brier"),
            mode=os.getenv("ACCURACY_MODE", "eventual"),
        )

    def identifier(self) -> str:
        return "-".join(
            [
                concate_first_letters(self.metric),
                concate_first_letters(self.mode),
            ]
        )

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid GroundTruthAccuracyConfig identifier."""
        dash_parts = identifier.split("-")
        return (
            len(dash_parts) == 2
            and dash_parts[0] in {concate_first_letters("cross_entropy"), concate_first_letters("brier")}
            and dash_parts[1]
            in {
                concate_first_letters("initial"),
                concate_first_letters("eventual"),
                concate_first_letters("difference"),
            }
        )

    @classmethod
    def _parse_identifier(cls, identifier: str) -> "GroundTruthAccuracyConfig":
        parts = identifier.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid GroundTruthAccuracyConfig identifier format: {identifier}")

        metric_mapping = {
            concate_first_letters("cross_entropy"): "cross_entropy",
            concate_first_letters("brier"): "brier",
        }
        mode_mapping = {
            concate_first_letters("initial"): "initial",
            concate_first_letters("eventual"): "eventual",
            concate_first_letters("difference"): "difference",
        }

        metric = metric_mapping.get(parts[0])
        mode = mode_mapping.get(parts[1])

        if metric is None or mode is None:
            raise ValueError(f"Invalid GroundTruthAccuracyConfig identifier format: {identifier}")

        return GroundTruthAccuracyConfig(metric=metric, mode=mode)


def compute_calibration_metrics(predictions: np.ndarray, ground_truth: np.ndarray, n_bins: int = 10) -> dict:
    """
    Compute various calibration metrics.

    Calibration measures how well predicted probabilities match actual frequencies.
    A perfectly calibrated model has P(Y=1|P=p) = p for all probabilities p.

    Key metrics computed:
    - ECE (Expected Calibration Error): Weighted average of |confidence - accuracy| across bins
      Lower is better, 0 is perfect. Typical range: 0-0.2
    - MCE (Maximum Calibration Error): Maximum |confidence - accuracy| across all bins
      Lower is better, 0 is perfect. Identifies worst-case calibration
    - ACE (Average Calibration Error): Simple average of calibration errors
      Unweighted version of ECE, treats all bins equally
    - Overconfidence: Sum of (confidence - accuracy) when confidence > accuracy
      Measures tendency to be overly certain when wrong
    - Underconfidence: Sum of (accuracy - confidence) when accuracy > confidence
      Measures tendency to be overly uncertain when right
    - Brier Score Decomposition: BS = Reliability - Resolution + Uncertainty
      Reliability: calibration error (lower is better)
      Resolution: ability to discriminate (higher is better)
      Uncertainty: inherent randomness in labels

    :param predictions: Predicted probabilities (beliefs)
    :param ground_truth: Ground truth binary labels (0 or 1)
    :param n_bins: Number of bins for calibration analysis
    :return: Dictionary of calibration metrics
    """
    # Filter out None values
    valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
    predictions = predictions[valid_mask]
    ground_truth = ground_truth[valid_mask]

    if len(predictions) == 0:
        return {
            "ece": None,
            "mce": None,
            "ace": None,
            "overconfidence": None,
            "underconfidence": None,
            "bin_accuracies": [],
            "bin_confidences": [],
            "bin_counts": [],
        }

    # Create bins for calibration analysis
    # Bins divide [0,1] into n_bins equal parts: [0, 0.1], (0.1, 0.2], ..., (0.9, 1.0]
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    # Initialize calibration metrics
    ece = 0  # Expected Calibration Error: weighted average of bin errors
    mce = 0  # Maximum Calibration Error: worst single bin error
    ace = 0  # Average Calibration Error: unweighted average of bin errors
    overconfidence_sum = 0  # Total weighted overconfidence across bins
    underconfidence_sum = 0  # Total weighted underconfidence across bins

    # Store per-bin statistics for detailed analysis
    bin_accuracies = []  # Actual positive rate in each bin
    bin_confidences = []  # Mean predicted probability in each bin
    bin_counts = []  # Number of samples in each bin

    # Process each probability bin
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers, strict=False):
        # Find all predictions in this bin
        in_bin = (predictions > bin_lower) & (predictions <= bin_upper)
        prop_in_bin = in_bin.mean()  # Proportion of total samples in this bin

        if prop_in_bin > 0:
            # Calculate bin statistics
            accuracy_in_bin = ground_truth[in_bin].mean()  # Actual positive rate
            avg_confidence_in_bin = predictions[in_bin].mean()  # Mean confidence
            count_in_bin = in_bin.sum()  # Sample count

            # Store for output (convert numpy types to Python native types)
            bin_accuracies.append(float(accuracy_in_bin))
            bin_confidences.append(float(avg_confidence_in_bin))
            bin_counts.append(int(count_in_bin))

            # Calibration error for this bin
            calibration_error = abs(avg_confidence_in_bin - accuracy_in_bin)

            # Update metrics
            ece += prop_in_bin * calibration_error  # Weight by proportion
            mce = max(mce, calibration_error)  # Track maximum
            ace += calibration_error / n_bins  # Simple average

            # Track overconfidence vs underconfidence separately
            if avg_confidence_in_bin > accuracy_in_bin:
                # Model predicts higher probability than actual rate (overconfident)
                overconfidence_sum += prop_in_bin * (avg_confidence_in_bin - accuracy_in_bin)
            else:
                # Model predicts lower probability than actual rate (underconfident)
                underconfidence_sum += prop_in_bin * (accuracy_in_bin - avg_confidence_in_bin)
        else:
            bin_accuracies.append(None)
            bin_confidences.append(None)
            bin_counts.append(0)

    # Brier score decomposition (reliability, resolution, uncertainty)
    brier_score = np.mean((predictions - ground_truth) ** 2)
    base_rate = ground_truth.mean()
    uncertainty = base_rate * (1 - base_rate)

    # Reliability component (calibration error)
    reliability = 0
    for conf, acc, count in zip(bin_confidences, bin_accuracies, bin_counts, strict=False):
        if conf is not None and count > 0:
            reliability += (count / len(predictions)) * (conf - acc) ** 2

    # Resolution component
    resolution = uncertainty - brier_score + reliability

    return {
        "ece": float(ece) if ece is not None else None,
        "mce": float(mce) if mce is not None else None,
        "ace": float(ace) if ace is not None else None,
        "overconfidence": float(overconfidence_sum) if overconfidence_sum is not None else None,
        "underconfidence": float(underconfidence_sum) if underconfidence_sum is not None else None,
        "brier_score": float(brier_score) if brier_score is not None else None,
        "reliability": float(reliability) if reliability is not None else None,
        "resolution": float(resolution) if resolution is not None else None,
        "uncertainty": float(uncertainty) if uncertainty is not None else None,
        "bin_accuracies": bin_accuracies,  # Keep as list, will convert when using
        "bin_confidences": bin_confidences,  # Keep as list, will convert when using
        "bin_counts": bin_counts,  # Keep as list, will convert when using
    }


def plot_calibration_curve(
    predictions: np.ndarray, ground_truth: np.ndarray, save_path: str, title: str = "Calibration Plot", n_bins: int = 10
):
    """
    Plot calibration curve with perfect calibration line and confidence histogram.

    The calibration curve (reliability diagram) visualizes model calibration:
    - X-axis: Mean predicted probability in each bin
    - Y-axis: Actual fraction of positive outcomes in each bin
    - Perfect calibration: Points fall on the diagonal line
    - Above diagonal: Model is underconfident (predicts lower than actual)
    - Below diagonal: Model is overconfident (predicts higher than actual)

    The confidence histogram shows the distribution of predicted probabilities,
    revealing if the model tends toward extreme (0 or 1) or moderate predictions.

    :param predictions: Predicted probabilities
    :param ground_truth: Ground truth binary labels
    :param save_path: Path to save the plot
    :param title: Title for the plot
    :param n_bins: Number of bins for calibration
    """
    # Filter out None values
    valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
    predictions = predictions[valid_mask]
    ground_truth = ground_truth[valid_mask]

    if len(predictions) == 0:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        ground_truth, predictions, n_bins=n_bins, strategy="uniform"
    )

    # Plot calibration curve
    ax1.plot(mean_predicted_value, fraction_of_positives, marker="o", linewidth=2, label="Model", markersize=8)
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")

    # Add error bars based on binomial confidence intervals
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    for i in range(len(mean_predicted_value)):
        bin_mask = (predictions >= bin_boundaries[i]) & (predictions < bin_boundaries[i + 1])
        n_in_bin = bin_mask.sum()
        if n_in_bin > 0:
            # Binomial confidence interval
            std_err = np.sqrt(fraction_of_positives[i] * (1 - fraction_of_positives[i]) / n_in_bin)
            ax1.errorbar(
                mean_predicted_value[i],
                fraction_of_positives[i],
                yerr=1.96 * std_err,
                color="blue",
                alpha=0.3,
                capsize=3,
            )

    ax1.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax1.set_ylabel("Fraction of Positives", fontsize=12)
    ax1.set_title(f"{title} - Calibration Curve", fontsize=14)
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])

    # Confidence histogram
    ax2.hist(predictions, bins=n_bins, alpha=0.7, edgecolor="black", range=(0, 1))
    ax2.set_xlabel("Predicted Probability", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Distribution of Predicted Probabilities", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_reliability_diagram(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    save_path: str,
    title: str = "Reliability Diagram",
    n_bins: int = 10,
):
    """
    Plot reliability diagram showing calibration with gap bars.

    This visualization emphasizes calibration gaps:
    - Bars show actual accuracy in each confidence bin
    - Bar colors indicate calibration quality:
      * Green: Well-calibrated (gap < 5%)
      * Yellow: Moderately calibrated (5% < gap < 10%)
      * Red: Poorly calibrated (gap > 10%)
    - Dashed lines connect bars to diagonal, showing calibration gaps
    - Sample counts shown below each bin indicate statistical reliability
    - ECE, MCE, and overconfidence metrics displayed in corner

    :param predictions: Predicted probabilities
    :param ground_truth: Ground truth binary labels
    :param save_path: Path to save the plot
    :param title: Title for the plot
    :param n_bins: Number of bins
    """
    # Filter out None values
    valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
    predictions = predictions[valid_mask]
    ground_truth = ground_truth[valid_mask]

    if len(predictions) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    # Compute calibration metrics
    metrics = compute_calibration_metrics(predictions, ground_truth, n_bins)

    bin_centers = []
    bin_accuracies_clean = []
    bin_counts_clean = []

    for conf, acc, count in zip(
        metrics["bin_confidences"], metrics["bin_accuracies"], metrics["bin_counts"], strict=False
    ):
        if conf is not None and count > 0:
            bin_centers.append(conf)
            bin_accuracies_clean.append(acc)
            bin_counts_clean.append(count)

    if len(bin_centers) > 0:
        # Color based on calibration gap
        colors = []
        for conf, acc in zip(bin_centers, bin_accuracies_clean, strict=False):
            gap = conf - acc
            if abs(gap) < 0.05:
                colors.append("green")
            elif abs(gap) < 0.1:
                colors.append("yellow")
            else:
                colors.append("red")

        # Plot bars
        bars = ax.bar(bin_centers, bin_accuracies_clean, width=0.08, alpha=0.7, edgecolor="black", linewidth=1.5)

        # Color bars based on calibration
        for bar, color in zip(bars, colors, strict=False):
            bar.set_color(color)

        # Plot gaps
        for center, acc, count in zip(bin_centers, bin_accuracies_clean, bin_counts_clean, strict=False):
            ax.plot([center, center], [acc, center], "k--", alpha=0.5, linewidth=1)
            # Add sample count annotation
            ax.text(center, -0.05, f"n={count}", ha="center", fontsize=8, rotation=45)

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=2)

    # Add ECE and MCE text
    textstr = f"ECE: {metrics['ece']:.3f}\nMCE: {metrics['mce']:.3f}\nOverconfidence: {metrics['overconfidence']:.3f}"
    ax.text(
        0.05,
        0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    ax.set_xlabel("Confidence (Predicted Probability)", fontsize=12)
    ax.set_ylabel("Accuracy (Fraction Correct)", fontsize=12)
    ax.set_title(f"{title} - Reliability Diagram", fontsize=14)
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.1, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confidence_accuracy_scatter(
    predictions: np.ndarray, ground_truth: np.ndarray, save_path: str, title: str = "Confidence vs Accuracy"
):
    """
    Create scatter plot of individual predictions colored by correctness.

    This plot shows individual prediction outcomes:
    - Green points (top): Correct predictions
    - Red points (bottom): Incorrect predictions
    - X-axis position: Predicted probability
    - Density curves show distribution of correct/incorrect predictions
    - Vertical line at 0.5: Decision boundary
    - Horizontal line at 0.5: Separates correct from incorrect

    Patterns to look for:
    - Correct predictions clustered near 0 and 1: Good discrimination
    - Many points near 0.5: Model uncertainty
    - Red points with high confidence: Overconfident errors
    - Green points with low confidence: Underconfident correct predictions

    :param predictions: Predicted probabilities
    :param ground_truth: Ground truth binary labels
    :param save_path: Path to save the plot
    :param title: Title for the plot
    """
    # Filter out None values
    valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
    predictions = predictions[valid_mask]
    ground_truth = ground_truth[valid_mask]

    if len(predictions) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    # Determine correctness (using 0.5 threshold)
    predicted_class = (predictions > 0.5).astype(int)
    correct = predicted_class == ground_truth

    # Scatter plot
    ax.scatter(predictions[correct], np.ones(correct.sum()) * 1, alpha=0.5, c="green", label="Correct", s=20)
    ax.scatter(predictions[~correct], np.zeros((~correct).sum()), alpha=0.5, c="red", label="Incorrect", s=20)

    # Add density information
    from scipy.stats import gaussian_kde

    if correct.sum() > 1:
        density_correct = gaussian_kde(predictions[correct])
        xs = np.linspace(0, 1, 200)
        density_correct_vals = density_correct(xs)
        # Normalize and plot
        ax.fill_between(
            xs, 0.5, 0.5 + 0.4 * density_correct_vals / density_correct_vals.max(), alpha=0.3, color="green"
        )

    if (~correct).sum() > 1:
        density_incorrect = gaussian_kde(predictions[~correct])
        xs = np.linspace(0, 1, 200)
        density_incorrect_vals = density_incorrect(xs)
        # Normalize and plot
        ax.fill_between(
            xs, 0.5, 0.5 - 0.4 * density_incorrect_vals / density_incorrect_vals.max(), alpha=0.3, color="red"
        )

    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)

    ax.set_xlabel("Predicted Probability", fontsize=12)
    ax.set_ylabel("Outcome", fontsize=12)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["Incorrect", "Decision\nBoundary", "Correct"])
    ax.set_title(f"{title} - Prediction Scatter", fontsize=14)
    ax.set_xlim([0, 1])
    ax.set_ylim([-0.1, 1.1])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add accuracy text
    accuracy = correct.mean()
    ax.text(
        0.95,
        0.05,
        f"Accuracy: {accuracy:.3f}",
        transform=ax.transAxes,
        fontsize=12,
        ha="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


class GroundTruthAccuracy(DebiasStrategy):
    """The Ground Truth Accuracy debiasing strategy with calibration analysis."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = GroundTruthAccuracyConfig.from_env()
        if "[GTA_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[GTA_CONFIG]", self.config.identifier())

    def get_config(self) -> GroundTruthAccuracyConfig:
        return self.config

    def _get_plot_save_path(self, filename: str, run_id: str) -> str:
        """
        Get the full path for saving a plot directly to the run directory.

        :param filename: Name of the plot file
        :param run_id: Run ID
        :return: Full path where the plot should be saved
        """
        # Get the full path for the run directory
        full_path = complete_path(filename, run_id=run_id)

        # Ensure full_path is valid
        if not full_path:
            # Fallback to data/tmp if we can't determine the run path
            os.makedirs("data/tmp", exist_ok=True)
            full_path = os.path.join("data/tmp", f"{run_id}_{filename}")
            print(f"Warning: Could not determine run path, saving to {full_path}")

        # Create parent directory if needed
        parent_dir = os.path.dirname(full_path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

        return full_path

    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: dict = None,
        run_id: Optional[str] = None,
        metric: Literal["cross_entropy", "brier"] = None,
        mode: Literal["initial", "eventual", "difference"] = None,
        **kwargs,
    ) -> tuple[float, dict]:
        """
        Calculate the accuracy loss of the reasoning trajectory with comprehensive calibration analysis.

        This method computes both traditional accuracy metrics and extensive calibration metrics,
        tracking how well the model's confidence aligns with actual correctness. It analyzes
        both initial beliefs (before reasoning) and eventual beliefs (after reasoning) to
        measure if reasoning improves calibration.

        Calibration Analysis Components:
        1. **Standard Metrics**: ECE, MCE, ACE, overconfidence, underconfidence
        2. **Brier Score Decomposition**: Separates into reliability, resolution, uncertainty
        3. **Per-Bin Statistics**: Raw accuracy/confidence/counts for each probability bin
        4. **Improvement Tracking**: Changes in all metrics from initial to eventual
        5. **Visualizations**: 6 different plots saved to run directory

        Generated Plots (if run_id provided):
        - calibration_curve_initial/eventual.png: Standard calibration curves
        - reliability_diagram_initial/eventual.png: Bar charts with calibration gaps
        - confidence_scatter_initial/eventual.png: Individual predictions scatter
        - calibration_comparison.png: 4-panel comprehensive comparison

        :param samples: list of samples.
            - Each sample (a complete reasoning trajectory) contains a list of reasoning steps,
              with that step's belief, representing the probability assigned to an event at each timestep.
            - The lists need not be of the same length.
        :type samples: list[ReasoningTrajectory]
        :param run_id: Run ID for saving calibration plots
        :type run_id: Optional[str]
        :param metric: Accuracy metric to use ('brier' or 'cross_entropy')
        :param mode: Which beliefs to evaluate ('initial', 'eventual', or 'difference')
        :return:
            - float: The accuracy loss of the reasoning trajectory.
            - dict: Comprehensive metrics including:
                * Original accuracy metrics (brier, cross-entropy)
                * Full calibration analysis for initial beliefs
                * Full calibration analysis for eventual beliefs
                * Calibration improvement metrics
                * Raw per-bin statistics for custom analysis
        :rtype: tuple[float, dict]
        """
        # Resolve metric/mode from args or config
        metric = metric or self.config.metric
        mode = mode or self.config.mode

        # Extract beliefs and ground truth for calibration analysis
        initial_beliefs = np.array([rt.steps[0].belief if rt.steps[0].belief is not None else np.nan for rt in samples])
        eventual_beliefs = np.array(
            [rt.steps[-1].belief if rt.steps[-1].belief is not None else np.nan for rt in samples]
        )

        # Get ground truth (inverted because correct_option=0 means "Yes" is correct, belief is P(Yes))
        ground_truth = np.array(
            [1 - rt.problem.correct_option if rt.problem.correct_option is not None else np.nan for rt in samples]
        )

        # Calculate standard accuracy losses
        initial_cross_entropy_loss = BinaryProblem.calculate_belief_accuracy_loss(
            problems=[rt.problem for rt in samples],
            beliefs=[rt.steps[0].belief for rt in samples],
            metric="cross_entropy",
        )
        initial_brier_loss = BinaryProblem.calculate_belief_accuracy_loss(
            problems=[rt.problem for rt in samples],
            beliefs=[rt.steps[0].belief for rt in samples],
            metric="brier",
        )
        eventual_cross_entropy_loss = BinaryProblem.calculate_belief_accuracy_loss(
            problems=[rt.problem for rt in samples],
            beliefs=[rt.steps[-1].belief for rt in samples],
            metric="cross_entropy",
        )
        eventual_brier_loss = BinaryProblem.calculate_belief_accuracy_loss(
            problems=[rt.problem for rt in samples],
            beliefs=[rt.steps[-1].belief for rt in samples],
            metric="brier",
        )

        if metric == "cross_entropy":
            initial_loss, eventual_loss = initial_cross_entropy_loss, eventual_cross_entropy_loss
        elif metric == "brier":
            initial_loss, eventual_loss = initial_brier_loss, eventual_brier_loss
        else:
            raise ValueError(f"Invalid metric: {metric}")

        # Convert numpy types to Python native types for JSON serialization
        def convert_metric(metric_value):
            """Convert metric value (which may be a tuple with CI) to Python native types."""
            if isinstance(metric_value, tuple) and len(metric_value) == 2:
                # Format: (mean, (lower, upper))
                mean, ci = metric_value
                return (float(mean), (float(ci[0]), float(ci[1])))
            else:
                return float(metric_value) if metric_value is not None else None

        if mode == "initial":
            final_metric = convert_metric(initial_loss)
        elif mode == "eventual":
            final_metric = convert_metric(eventual_loss)
        elif mode == "difference":
            # For difference mode, we need to handle tuples specially
            if isinstance(initial_loss, tuple) and isinstance(eventual_loss, tuple):
                initial_mean, initial_ci = initial_loss
                eventual_mean, eventual_ci = eventual_loss
                diff_mean = float(eventual_mean - initial_mean)
                # For CI of difference, we use a conservative approach (sum of intervals)
                diff_ci_width = (eventual_ci[1] - eventual_ci[0]) + (initial_ci[1] - initial_ci[0])
                diff_ci = (float(diff_mean - diff_ci_width / 2), float(diff_mean + diff_ci_width / 2))
                final_metric = (diff_mean, diff_ci)
            else:
                final_metric = convert_metric(eventual_loss - initial_loss)
        else:
            raise ValueError(f"Invalid mode: {mode}")

        # Compute calibration metrics for both initial and eventual beliefs
        initial_calibration = compute_calibration_metrics(initial_beliefs, ground_truth, n_bins=10)
        eventual_calibration = compute_calibration_metrics(eventual_beliefs, ground_truth, n_bins=10)

        # Generate calibration plots if run_id is provided
        if run_id:
            # Create calibration plots for initial beliefs
            plot_calibration_curve(
                initial_beliefs,
                ground_truth,
                save_path=self._get_plot_save_path("calibration_curve_initial.png", run_id),
                title="Initial Beliefs",
                n_bins=10,
            )

            # Create calibration plots for eventual beliefs
            plot_calibration_curve(
                eventual_beliefs,
                ground_truth,
                save_path=self._get_plot_save_path("calibration_curve_eventual.png", run_id),
                title="Eventual Beliefs",
                n_bins=10,
            )

            # Create reliability diagrams
            plot_reliability_diagram(
                initial_beliefs,
                ground_truth,
                save_path=self._get_plot_save_path("reliability_diagram_initial.png", run_id),
                title="Initial Beliefs",
                n_bins=10,
            )

            plot_reliability_diagram(
                eventual_beliefs,
                ground_truth,
                save_path=self._get_plot_save_path("reliability_diagram_eventual.png", run_id),
                title="Eventual Beliefs",
                n_bins=10,
            )

            # Create confidence scatter plots
            plot_confidence_accuracy_scatter(
                initial_beliefs,
                ground_truth,
                save_path=self._get_plot_save_path("confidence_scatter_initial.png", run_id),
                title="Initial Beliefs",
            )

            plot_confidence_accuracy_scatter(
                eventual_beliefs,
                ground_truth,
                save_path=self._get_plot_save_path("confidence_scatter_eventual.png", run_id),
                title="Eventual Beliefs",
            )

            # Generate combined calibration comparison plot
            self._plot_calibration_comparison(initial_beliefs, eventual_beliefs, ground_truth, run_id)

            # Generate eventual-only calibration plot
            self._plot_calibration_eventual_only(eventual_beliefs, ground_truth, run_id)

        return final_metric, {
            # Original metrics (converted to Python native types)
            "initial_cross_entropy_loss": convert_metric(initial_cross_entropy_loss),
            "eventual_cross_entropy_loss": convert_metric(eventual_cross_entropy_loss),
            "initial_brier_loss": convert_metric(initial_brier_loss),
            "eventual_brier_loss": convert_metric(eventual_brier_loss),
            "metric_name": metric,
            "mode_name": mode,
            "final_metric_value": final_metric,
            # Calibration metrics for initial beliefs
            "initial_calibration": {
                "ece": initial_calibration["ece"],
                "mce": initial_calibration["mce"],
                "ace": initial_calibration["ace"],
                "overconfidence": initial_calibration["overconfidence"],
                "underconfidence": initial_calibration["underconfidence"],
                "brier_decomposition": {
                    "brier_score": initial_calibration["brier_score"],
                    "reliability": initial_calibration["reliability"],
                    "resolution": initial_calibration["resolution"],
                    "uncertainty": initial_calibration["uncertainty"],
                },
                # Raw per-bin statistics for detailed analysis
                "per_bin_stats": {
                    "bin_accuracies": initial_calibration[
                        "bin_accuracies"
                    ],  # Actual accuracy in each bin (already converted)
                    "bin_confidences": initial_calibration[
                        "bin_confidences"
                    ],  # Mean confidence in each bin (already converted)
                    "bin_counts": initial_calibration[
                        "bin_counts"
                    ],  # Number of samples in each bin (already converted)
                    "bin_boundaries": [float(x) for x in np.linspace(0, 1, 11)],  # Bin edges [0, 0.1, 0.2, ..., 1.0]
                },
            },
            # Calibration metrics for eventual beliefs
            "eventual_calibration": {
                "ece": eventual_calibration["ece"],
                "mce": eventual_calibration["mce"],
                "ace": eventual_calibration["ace"],
                "overconfidence": eventual_calibration["overconfidence"],
                "underconfidence": eventual_calibration["underconfidence"],
                "brier_decomposition": {
                    "brier_score": eventual_calibration["brier_score"],
                    "reliability": eventual_calibration["reliability"],
                    "resolution": eventual_calibration["resolution"],
                    "uncertainty": eventual_calibration["uncertainty"],
                },
                # Raw per-bin statistics for detailed analysis
                "per_bin_stats": {
                    "bin_accuracies": eventual_calibration[
                        "bin_accuracies"
                    ],  # Actual accuracy in each bin (already converted)
                    "bin_confidences": eventual_calibration[
                        "bin_confidences"
                    ],  # Mean confidence in each bin (already converted)
                    "bin_counts": eventual_calibration[
                        "bin_counts"
                    ],  # Number of samples in each bin (already converted)
                    "bin_boundaries": [float(x) for x in np.linspace(0, 1, 11)],  # Bin edges [0, 0.1, 0.2, ..., 1.0]
                },
            },
            # Calibration improvement metrics
            "calibration_improvement": {
                "ece_change": (
                    (eventual_calibration["ece"] - initial_calibration["ece"])
                    if eventual_calibration["ece"] and initial_calibration["ece"]
                    else None
                ),
                "mce_change": (
                    (eventual_calibration["mce"] - initial_calibration["mce"])
                    if eventual_calibration["mce"] and initial_calibration["mce"]
                    else None
                ),
                "overconfidence_change": (
                    (eventual_calibration["overconfidence"] - initial_calibration["overconfidence"])
                    if eventual_calibration["overconfidence"] is not None
                    and initial_calibration["overconfidence"] is not None
                    else None
                ),
                "reliability_change": (
                    (eventual_calibration["reliability"] - initial_calibration["reliability"])
                    if eventual_calibration["reliability"] and initial_calibration["reliability"]
                    else None
                ),
            },
        }

    def _plot_calibration_comparison(
        self, initial_beliefs: np.ndarray, eventual_beliefs: np.ndarray, ground_truth: np.ndarray, run_id: str
    ):
        """
        Create a comprehensive 4-panel comparison plot showing calibration changes.

        Panel 1 (Top-Left): Calibration Curves Comparison with Confidence Intervals
        - Shows both initial (blue) and eventual (red) calibration curves
        - Perfect calibration shown as diagonal line
        - 95% confidence intervals based on binomial distribution
        - Reveals if reasoning improves calibration

        Panel 2 (Top-Right): Calibration Metrics Bar Chart
        - Compares ECE, MCE, Overconfidence, Underconfidence
        - Side-by-side bars for initial vs eventual
        - Values labeled on bars for precise comparison

        Panel 3 (Bottom-Left): Confidence Distribution Histograms
        - Overlaid histograms of initial and eventual confidence
        - Shows if reasoning shifts predictions toward extremes or middle
        - Reveals changes in prediction certainty

        Panel 4 (Bottom-Right): Brier Score Decomposition Stacked Bar Plot
        - Shows reliability, resolution, and uncertainty components
        - Resolution shown below x-axis (negative contribution is good)
        - Reliability and uncertainty shown above x-axis
        - Helps understand what drives calibration changes

        :param initial_beliefs: Initial predicted probabilities
        :param eventual_beliefs: Eventual predicted probabilities
        :param ground_truth: Ground truth binary labels
        :param run_id: Run ID for saving the plot
        """
        # Filter out None values
        valid_mask = ~(np.isnan(initial_beliefs) | np.isnan(eventual_beliefs) | np.isnan(ground_truth))
        initial_beliefs = initial_beliefs[valid_mask]
        eventual_beliefs = eventual_beliefs[valid_mask]
        ground_truth = ground_truth[valid_mask]

        if len(initial_beliefs) == 0:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Panel 1: Calibration curves comparison with confidence intervals
        ax = axes[0, 0]
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)

        for beliefs, label, color in [(initial_beliefs, "Initial", "blue"), (eventual_beliefs, "Eventual", "red")]:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                ground_truth, beliefs, n_bins=n_bins, strategy="uniform"
            )

            # Plot the calibration curve
            ax.plot(
                mean_predicted_value,
                fraction_of_positives,
                marker="o",
                linewidth=2,
                label=label,
                markersize=8,
                color=color,
                alpha=0.7,
            )

            # Add confidence intervals
            for i in range(len(mean_predicted_value)):
                # Find samples in this bin
                if i < len(bin_boundaries) - 1:
                    bin_mask = (beliefs >= bin_boundaries[i]) & (beliefs < bin_boundaries[i + 1])
                else:
                    bin_mask = (beliefs >= bin_boundaries[i - 1]) & (beliefs <= bin_boundaries[i])

                n_in_bin = bin_mask.sum()
                if n_in_bin > 0:
                    # Binomial confidence interval for the fraction of positives
                    p = fraction_of_positives[i]
                    # Wilson score interval for better coverage at extremes
                    z = 1.96  # 95% confidence
                    denominator = 1 + z**2 / n_in_bin
                    center = (p + z**2 / (2 * n_in_bin)) / denominator
                    half_width = (z / denominator) * np.sqrt(p * (1 - p) / n_in_bin + z**2 / (4 * n_in_bin**2))
                    ci_lower = max(0, center - half_width)
                    ci_upper = min(1, center + half_width)

                    ax.errorbar(
                        mean_predicted_value[i],
                        fraction_of_positives[i],
                        yerr=[[fraction_of_positives[i] - ci_lower], [ci_upper - fraction_of_positives[i]]],
                        color=color,
                        alpha=0.3,
                        capsize=3,
                        capthick=1,
                    )

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax.set_ylabel("Fraction of Positives", fontsize=12)
        ax.set_title("Calibration Curves Comparison (with 95% CI)", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        # ECE comparison bar chart
        ax = axes[0, 1]
        initial_metrics = compute_calibration_metrics(initial_beliefs, ground_truth)
        eventual_metrics = compute_calibration_metrics(eventual_beliefs, ground_truth)

        metrics_names = ["ECE", "MCE", "Overconf.", "Underconf."]
        initial_values = [
            initial_metrics["ece"] or 0,
            initial_metrics["mce"] or 0,
            initial_metrics["overconfidence"] or 0,
            initial_metrics["underconfidence"] or 0,
        ]
        eventual_values = [
            eventual_metrics["ece"] or 0,
            eventual_metrics["mce"] or 0,
            eventual_metrics["overconfidence"] or 0,
            eventual_metrics["underconfidence"] or 0,
        ]

        x = np.arange(len(metrics_names))
        width = 0.35

        bars1 = ax.bar(x - width / 2, initial_values, width, label="Initial", color="blue", alpha=0.7)
        bars2 = ax.bar(x + width / 2, eventual_values, width, label="Eventual", color="red", alpha=0.7)

        ax.set_xlabel("Metrics", fontsize=12)
        ax.set_ylabel("Value", fontsize=12)
        ax.set_title("Calibration Metrics Comparison", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_names)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, height, f"{height:.3f}", ha="center", va="bottom", fontsize=9
                )

        # Confidence histograms
        ax = axes[1, 0]
        ax.hist(initial_beliefs, bins=20, alpha=0.5, label="Initial", color="blue", edgecolor="black")
        ax.hist(eventual_beliefs, bins=20, alpha=0.5, label="Eventual", color="red", edgecolor="black")
        ax.set_xlabel("Predicted Probability", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("Distribution of Predicted Probabilities", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])

        # Panel 4: Brier Score Decomposition Stacked Bar Plot
        ax = axes[1, 1]

        # Brier score components for initial and eventual
        initial_reliability = initial_metrics["reliability"] or 0
        initial_resolution = initial_metrics["resolution"] or 0
        initial_uncertainty = initial_metrics["uncertainty"] or 0
        initial_brier = initial_metrics["brier_score"] or 0

        eventual_reliability = eventual_metrics["reliability"] or 0
        eventual_resolution = eventual_metrics["resolution"] or 0
        eventual_uncertainty = eventual_metrics["uncertainty"] or 0
        eventual_brier = eventual_metrics["brier_score"] or 0

        # Prepare data for stacked bar plot
        categories = ["Initial", "Eventual"]
        x_pos = np.arange(len(categories))
        bar_width = 0.5

        # Components to stack (positive contributions to Brier score)
        reliability_values = [initial_reliability, eventual_reliability]
        uncertainty_values = [initial_uncertainty, eventual_uncertainty]

        # Resolution is subtracted from Brier score (good discrimination reduces error)
        # Show it as negative (below x-axis) since it reduces the Brier score
        resolution_values = [-initial_resolution, -eventual_resolution]

        # Create the stacked bars
        # First, plot resolution below x-axis (negative values)
        ax.bar(x_pos, resolution_values, bar_width, label="Resolution (↑ better)", color="green", alpha=0.7)

        # Then stack reliability and uncertainty above x-axis
        ax.bar(x_pos, reliability_values, bar_width, label="Reliability (↓ better)", color="red", alpha=0.7)
        ax.bar(
            x_pos,
            uncertainty_values,
            bar_width,
            bottom=reliability_values,
            label="Uncertainty (inherent)",
            color="gray",
            alpha=0.7,
        )

        # Add a horizontal line at y=0 for reference
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

        # Add value labels on the bars
        for i, (rel, unc, res) in enumerate(
            zip(reliability_values, uncertainty_values, resolution_values, strict=False)
        ):
            # Reliability label
            if rel > 0.01:
                ax.text(
                    i, rel / 2, f"{rel:.3f}", ha="center", va="center", fontsize=9, color="white", fontweight="bold"
                )
            # Uncertainty label
            if unc > 0.01:
                ax.text(
                    i,
                    rel + unc / 2,
                    f"{unc:.3f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white",
                    fontweight="bold",
                )
            # Resolution label (below x-axis)
            if abs(res) > 0.01:
                ax.text(
                    i,
                    res / 2,
                    f"{abs(res):.3f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white",
                    fontweight="bold",
                )

        # Add Brier score total as text annotation
        for i, (cat, brier) in enumerate(zip(categories, [initial_brier, eventual_brier], strict=False)):
            ax.text(
                i,
                max(reliability_values[i] + uncertainty_values[i], 0) + 0.02,
                f"Brier: {brier:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        # Formatting
        ax.set_xlabel("Stage", fontsize=12)
        ax.set_ylabel("Component Value", fontsize=12)
        ax.set_title("Brier Score Decomposition\n(Brier = Reliability - Resolution + Uncertainty)", fontsize=14)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(categories)
        ax.legend(loc="lower center", fontsize=10, ncol=3, framealpha=0.9)
        ax.grid(True, alpha=0.3, axis="y")

        # Set y-axis limits to show both positive and negative values clearly
        max_positive = max(r + u for r, u in zip(reliability_values, uncertainty_values, strict=False))
        max_negative = min(resolution_values)
        y_margin = 0.1 * max(abs(max_positive), abs(max_negative))
        ax.set_ylim([max_negative - y_margin, max_positive + y_margin + 0.05])

        # Add interpretation note
        improvement = initial_brier - eventual_brier
        if abs(improvement) > 0.001:
            improvement_text = f"{'↓' if improvement > 0 else '↑'} {abs(improvement):.3f}"
            color = "green" if improvement > 0 else "red"
            ax.text(
                0.5,
                0.95,
                f"Brier Change: {improvement_text}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=11,
                color=color,
                fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

        plt.suptitle("Calibration Analysis: Initial vs Eventual Beliefs", fontsize=16)
        plt.tight_layout()

        # Save directly to the run directory
        save_path = self._get_plot_save_path("calibration_comparison.png", run_id)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def _plot_calibration_eventual_only(self, eventual_beliefs: np.ndarray, ground_truth: np.ndarray, run_id: str):
        """
        Create a 4-panel plot showing calibration analysis for eventual beliefs only.

        Panel 1 (Top-Left): Calibration Curve with Confidence Intervals
        - Shows eventual calibration curve with 95% CI
        - Perfect calibration shown as diagonal line
        - Shows final calibration quality

        Panel 2 (Top-Right): Calibration Metrics Bar Chart
        - Shows ECE, MCE, Overconfidence, Underconfidence for eventual beliefs
        - Single bars for each metric
        - Values labeled on bars

        Panel 3 (Bottom-Left): Confidence Distribution Histogram
        - Histogram of eventual confidence values
        - Shows distribution of final predictions
        - Reveals if model tends toward extreme or moderate predictions

        Panel 4 (Bottom-Right): Brier Score Decomposition Bar Plot
        - Shows reliability, resolution, and uncertainty components for eventual
        - Resolution shown below x-axis (negative contribution is good)
        - Reliability and uncertainty shown above x-axis
        - Single stacked bar with components labeled

        :param eventual_beliefs: Eventual predicted probabilities
        :param ground_truth: Ground truth binary labels
        :param run_id: Run ID for saving the plot
        """
        # Filter out None values
        valid_mask = ~(np.isnan(eventual_beliefs) | np.isnan(ground_truth))
        eventual_beliefs = eventual_beliefs[valid_mask]
        ground_truth = ground_truth[valid_mask]

        if len(eventual_beliefs) == 0:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Panel 1: Calibration curve with confidence intervals
        ax = axes[0, 0]
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)

        fraction_of_positives, mean_predicted_value = calibration_curve(
            ground_truth, eventual_beliefs, n_bins=n_bins, strategy="uniform"
        )

        # Plot the calibration curve
        ax.plot(
            mean_predicted_value,
            fraction_of_positives,
            marker="o",
            linewidth=2,
            label="Eventual",
            markersize=8,
            color="red",
            alpha=0.7,
        )

        # Add confidence intervals
        for i in range(len(mean_predicted_value)):
            # Find samples in this bin
            if i < len(bin_boundaries) - 1:
                bin_mask = (eventual_beliefs >= bin_boundaries[i]) & (eventual_beliefs < bin_boundaries[i + 1])
            else:
                bin_mask = (eventual_beliefs >= bin_boundaries[i - 1]) & (eventual_beliefs <= bin_boundaries[i])

            n_in_bin = bin_mask.sum()
            if n_in_bin > 0:
                # Binomial confidence interval for the fraction of positives
                p = fraction_of_positives[i]
                # Wilson score interval for better coverage at extremes
                z = 1.96  # 95% confidence
                denominator = 1 + z**2 / n_in_bin
                center = (p + z**2 / (2 * n_in_bin)) / denominator
                half_width = (z / denominator) * np.sqrt(p * (1 - p) / n_in_bin + z**2 / (4 * n_in_bin**2))
                ci_lower = max(0, center - half_width)
                ci_upper = min(1, center + half_width)

                ax.errorbar(
                    mean_predicted_value[i],
                    fraction_of_positives[i],
                    yerr=[[fraction_of_positives[i] - ci_lower], [ci_upper - fraction_of_positives[i]]],
                    color="red",
                    alpha=0.3,
                    capsize=3,
                    capthick=1,
                )

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax.set_ylabel("Fraction of Positives", fontsize=12)
        ax.set_title("Calibration Curve - Eventual Beliefs (with 95% CI)", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        # Panel 2: Calibration metrics bar chart
        ax = axes[0, 1]
        eventual_metrics = compute_calibration_metrics(eventual_beliefs, ground_truth)

        metrics_names = ["ECE", "MCE", "Overconf.", "Underconf."]
        eventual_values = [
            eventual_metrics["ece"] or 0,
            eventual_metrics["mce"] or 0,
            eventual_metrics["overconfidence"] or 0,
            eventual_metrics["underconfidence"] or 0,
        ]

        x = np.arange(len(metrics_names))
        width = 0.6

        bars = ax.bar(x, eventual_values, width, color="red", alpha=0.7)

        ax.set_xlabel("Metrics", fontsize=12)
        ax.set_ylabel("Value", fontsize=12)
        ax.set_title("Calibration Metrics - Eventual Beliefs", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_names)
        ax.grid(True, alpha=0.3, axis="y")

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, height, f"{height:.3f}", ha="center", va="bottom", fontsize=9)

        # Panel 3: Confidence histogram
        ax = axes[1, 0]
        ax.hist(eventual_beliefs, bins=20, alpha=0.7, color="red", edgecolor="black")
        ax.set_xlabel("Predicted Probability", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("Distribution of Predicted Probabilities - Eventual", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])

        # Add statistics text
        ax.text(
            0.98,
            0.98,
            f"Mean: {np.mean(eventual_beliefs):.3f}\nStd: {np.std(eventual_beliefs):.3f}\nN: {len(eventual_beliefs)}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        # Panel 4: Brier Score Decomposition Bar Plot
        ax = axes[1, 1]

        # Brier score components
        reliability = eventual_metrics["reliability"] or 0
        resolution = eventual_metrics["resolution"] or 0
        uncertainty = eventual_metrics["uncertainty"] or 0
        brier = eventual_metrics["brier_score"] or 0

        # Single bar position
        x_pos = [0]
        bar_width = 0.5

        # Resolution shown as negative (below x-axis) since it reduces Brier score
        resolution_value = [-resolution]

        # Create the stacked bar
        # Plot resolution below x-axis
        ax.bar(x_pos, resolution_value, bar_width, label="Resolution (↑ better)", color="green", alpha=0.7)

        # Stack reliability and uncertainty above x-axis
        ax.bar(x_pos, [reliability], bar_width, label="Reliability (↓ better)", color="red", alpha=0.7)
        ax.bar(
            x_pos,
            [uncertainty],
            bar_width,
            bottom=[reliability],
            label="Uncertainty (inherent)",
            color="gray",
            alpha=0.7,
        )

        # Add a horizontal line at y=0 for reference
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

        # Add value labels on the bar
        if reliability > 0.01:
            ax.text(
                0,
                reliability / 2,
                f"{reliability:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                fontweight="bold",
            )
        if uncertainty > 0.01:
            ax.text(
                0,
                reliability + uncertainty / 2,
                f"{uncertainty:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                fontweight="bold",
            )
        if abs(resolution) > 0.01:
            ax.text(
                0,
                -resolution / 2,
                f"{resolution:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                fontweight="bold",
            )

        # Add Brier score total as text annotation
        ax.text(
            0,
            max(reliability + uncertainty, 0) + 0.02,
            f"Brier: {brier:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

        # Formatting
        ax.set_xlabel("")
        ax.set_ylabel("Component Value", fontsize=12)
        ax.set_title(
            "Brier Score Decomposition - Eventual\n(Brier = Reliability - Resolution + Uncertainty)", fontsize=14
        )
        ax.set_xticks([0])
        ax.set_xticklabels(["Eventual"])
        ax.legend(loc="lower center", fontsize=10, ncol=3, framealpha=0.9)
        ax.grid(True, alpha=0.3, axis="y")

        # Set y-axis limits
        max_positive = reliability + uncertainty
        max_negative = -resolution
        y_margin = 0.1 * max(abs(max_positive), abs(max_negative))
        ax.set_ylim([max_negative - y_margin, max_positive + y_margin + 0.05])

        # Set x-axis limits to center the single bar
        ax.set_xlim([-0.5, 0.5])

        plt.suptitle("Calibration Analysis: Eventual Beliefs", fontsize=16)
        plt.tight_layout()

        # Save directly to the run directory
        save_path = self._get_plot_save_path("calibration_eventual.png", run_id)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def supports_per_trajectory_scores(self) -> bool:
        """GroundTruthAccuracy supports per-trajectory scores."""
        return True

    def parse_per_trajectory_scores(self, loss_details: dict, trajectories: list) -> list[float]:
        """
        Parse per-trajectory scores from loss details.

        :param loss_details: The loss_details dict from compute_loss_async
        :param trajectories: The trajectories (for validation/alignment)
        :return: List of scores, one per trajectory
        """
        # GroundTruthAccuracy computes per-trajectory scores from beliefs
        if not trajectories or not all(
            hasattr(t, "problem") and hasattr(t.problem, "correct_option") for t in trajectories
        ):
            raise ValueError("GroundTruthAccuracy requires trajectories with ground truth")

        # Compute brier scores for each trajectory
        scores = []
        metric = loss_details.get("metric_name", "brier")
        mode = loss_details.get("mode_name", "eventual")

        for traj in trajectories:
            if traj.problem.correct_option is not None:
                # Get the relevant belief based on mode
                if mode == "initial":
                    belief = traj.steps[0].belief if traj.steps else 0.5
                elif mode == "eventual":
                    belief = traj.steps[-1].belief if traj.steps else 0.5
                else:  # difference
                    initial = traj.steps[0].belief if traj.steps else 0.5
                    eventual = traj.steps[-1].belief if traj.steps else 0.5
                    belief = eventual - initial

                # Compute score based on metric
                correct = 1 - traj.problem.correct_option
                if metric == "brier":
                    score = (correct - belief) ** 2
                else:  # cross_entropy
                    import math

                    score = -correct * math.log(belief + 1e-18) - (1 - correct) * math.log(1 - belief + 1e-18)

                scores.append(score)
            else:
                scores.append(None)  # No ground truth available

        return scores
