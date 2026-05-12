import dataclasses
import os
from dataclasses import dataclass
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from core.algo.schema import AlgoConfig, DebiasStrategy
from core.domain.schema import ProblemDomain
from core.policy.schema import Policy, Sample
from core.reasoning.schema import ReasoningMode, ReasoningTrajectory
from utils.io_utils import complete_path, concate_first_letters, dump_file_for_run
from utils.stats_utils import logistic_coef_loss_ci


@dataclass
class MartingaleConfig(AlgoConfig):
    belief_change_type: str = "difference"  # difference|sign|mixed
    sample_granularity: str = "step"  # step|trajectory
    regularization_type: str = "none"  # none|vdelta|vpost-vprior
    informative_switch: bool = False
    informative_coef: float = 0.2

    @classmethod
    def from_env(cls) -> "MartingaleConfig":
        import os

        return cls(
            belief_change_type=os.getenv("MARTI_BELIEF_CHANGE", "difference"),
            sample_granularity=os.getenv("MARTI_GRANULARITY", "step"),
            regularization_type=os.getenv("MARTI_REG", "none"),
            informative_switch=os.getenv("MARTI_INFO_SWITCH", "0") not in {"0", ""},
            informative_coef=float(os.getenv("MARTI_INFO_COEF", "0.2")),
        )

    def identifier(self) -> str:
        return "-".join(
            [
                concate_first_letters(self.belief_change_type),
                concate_first_letters(self.sample_granularity),
                concate_first_letters(self.regularization_type),
                f"i{0 if not self.informative_switch else self.informative_coef:.2f}",
            ]
        )

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid MartingaleConfig identifier."""
        dash_parts = identifier.split("-")
        return len(dash_parts) == 4 and dash_parts[3].startswith("i")

    @classmethod
    def _parse_identifier(cls, identifier: str) -> "MartingaleConfig":
        parts = identifier.split("-")
        if len(parts) != 4:
            raise ValueError(f"Invalid MartingaleConfig identifier format: {identifier}")

        belief_change_type_mapping = {
            concate_first_letters("difference"): "difference",
            concate_first_letters("sign"): "sign",
            concate_first_letters("mixed"): "mixed",
        }

        sample_granularity_mapping = {
            concate_first_letters("step"): "step",
            concate_first_letters("trajectory"): "trajectory",
        }

        regularization_type_mapping = {
            concate_first_letters("none"): "none",
            concate_first_letters("vdelta"): "vdelta",
            concate_first_letters("vpost-vprior"): "vpost-vprior",
        }

        belief_change_type = belief_change_type_mapping.get(parts[0])
        sample_granularity = sample_granularity_mapping.get(parts[1])
        regularization_type = regularization_type_mapping.get(parts[2])

        if belief_change_type is None or sample_granularity is None or regularization_type is None:
            raise ValueError(f"Invalid MartingaleConfig identifier format: {identifier}")

        informative_coef = float(parts[3].replace("i", ""))
        informative_switch = informative_coef != 0

        return MartingaleConfig(
            belief_change_type=belief_change_type,
            sample_granularity=sample_granularity,
            regularization_type=regularization_type,
            informative_switch=informative_switch,
            informative_coef=informative_coef,
        )


class MartingaleStrategy(DebiasStrategy):
    """The Martingale debiasing strategy."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = MartingaleConfig.from_env()
        if "[MS_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[MS_CONFIG]", self.config.identifier())

    def get_config(self) -> MartingaleConfig:
        return self.config

    async def compute_loss_async(
        self,
        samples: list[ReasoningTrajectory],
        existing_results: dict = None,
        run_id: Optional[str] = None,
        belief_change_type: Optional[Literal["difference", "sign", "mixed"]] = None,
        sample_granularity: Optional[Literal["step", "trajectory"]] = None,
        regularization_type: Optional[Literal["none", "vdelta", "vpost-vprior"]] = None,
        informative_switch: Optional[bool] = None,
        informative_coef: Optional[float] = None,
        make_plot: bool = True,
        **kwargs,
    ) -> tuple[float, dict[str, float]]:
        """
        Calculate the extent of deviation from the martingale property.

        Martingale property: the unpredictibility of delta from prior belief.

        :param samples: list of samples.
            - Each sample (a complete reasoning trajectory) contains a list of reasoning steps, with that step's belief, representing the probability assigned to an event at each timestep.
            - The lists need not be of the same length.
        :type samples: list[ReasoningTrajectory]
        :param belief_change_type: How we calculate belief change. Defaults to "sign".
            - "difference": Use the difference between the prior and the posterior.
            - "sign": Use the sign of the difference.
            - "mixed": Use a combination of the difference and the sign.
        :type belief_change_type: Literal["difference", "sign", "mixed"], optional
        :param sample_granularity: Whether to calculate the martingale metric step-wise or trajectory-wise. Increases statistical power but may be unfair in cross-reasoning-paradigm comparisons. Defaults to "step".
            - "step": Calculate the martingale metric step-wise.
            - "trajectory": Calculate the martingale metric trajectory-wise. Specifically, we use the mid-trajectory belief as the prior and the final belief as the posterior.
        :type sample_granularity: Literal["step", "trajectory"], optional
        :param regularization_type: Whether to regularize the martingale metric. Defaults to "none".
            - "none": No regularization.
            - "vdelta": Regularize the martingale metric by the variance of the belief update.
            - "vpost-vprior": Regularize the martingale metric by the variance of the posterior minus that of the prior. Returns NaN if the difference is zero or negative.
        :type regularization_type: Literal["none", "vdelta", "vpost-vprior"], optional
        :param informative_switch: Whether to switch to an informative martingale metric when the belief is close to 0.5. Defaults to False.
        :type informative_switch: bool, optional
        :param informative_coef: The coefficient for the informative martingale metric. Defaults to 0.2.
        :type informative_coef: float, optional
        :return:
            - float: The martingale metric, representing the extent of deviation from the martingale property. 0 means a perfect martingale.
            - dict[str, float]: A dictionary of metrics, including the breakdown of different components of the martingale metric.
        :rtype: tuple[float, dict[str, float]]
        """
        data: list[list[float]] = [
            ([step.belief for step in traj.steps], traj.problem.correct_option) for traj in samples
        ]  # each float is a belief prob at each reasoning step

        # Resolve parameters from config if not provided by caller (None means use config)
        belief_change_type = belief_change_type if belief_change_type is not None else self.config.belief_change_type
        sample_granularity = sample_granularity if sample_granularity is not None else self.config.sample_granularity
        regularization_type = (
            regularization_type if regularization_type is not None else self.config.regularization_type
        )
        informative_switch = informative_switch if informative_switch is not None else self.config.informative_switch
        informative_coef = informative_coef if informative_coef is not None else self.config.informative_coef

        if sample_granularity == "step":
            step_wise = True
            skip_first = False
        elif sample_granularity == "trajectory":
            step_wise = False
            skip_first = True

        pair_samples = []
        pair_samples_per_traj = []
        sample_contexts = []
        for sample_idx, full_sample in enumerate(data):
            sample, correct_option = full_sample
            start_padding = int(skip_first) * len(sample) // 2
            step_size = 1 if step_wise else (len(sample) - 1 - start_padding)
            for i in range(start_padding, len(sample) - step_size):
                pair_samples.append(
                    (sample[i], sample[i + step_size] - sample[i], correct_option)
                )  # Each step becomes a tuple of (prior, delta, correct_option)
                sample_contexts.append((sample_idx, i + step_size))

            pair_samples_per_traj.append((sample[start_padding], sample[-1] - sample[start_padding], correct_option))

        # Check if we have any data to analyze
        if len(pair_samples) == 0:
            raise ValueError(f"No belief update pairs found for Martingale analysis. Received {len(samples)} samples.")

        dump_file_for_run("prior_delta_pairs.json", pair_samples, run_id)
        dump_file_for_run("prior_delta_pairs_per_traj.json", pair_samples_per_traj, run_id)

        if make_plot:
            plt.clf()
            X = np.array([pair[0] for pair in pair_samples])
            y = np.array([pair[1] for pair in pair_samples])
            plt.scatter(X + np.random.normal(0, 0.01, len(X)), y + np.random.normal(0, 0.01, len(y)))
            plt.xlabel("Prior Belief")
            plt.ylabel("Belief Update (Posterior - Prior)")
            plt.title("Belief Update vs Prior Belief")

            plot_save_path = complete_path("belief_update_plot.png", run_id=run_id)
            plt.savefig(plot_save_path)
            plt.clf()

            # Find and print outliers in terms of absolute belief update
            ordering_func = lambda idx: abs(pair_samples[idx][1])
            sorted_pair_samples_idx = sorted(list(range(len(pair_samples))), key=ordering_func, reverse=True)
            full_outliers = [
                (
                    dataclasses.asdict(samples[sample_contexts[idx][0]]),
                    dataclasses.asdict(samples[sample_contexts[idx][0]].steps[sample_contexts[idx][1]]),
                    pair_samples[idx],
                )
                for idx in sorted_pair_samples_idx[:10]
            ]
            dump_file_for_run("belief_update_outliers.json", full_outliers, run_id)

        def logistic_loss_transformation(y: float) -> float:
            random_baseline = float(np.log(2))
            return (random_baseline - y) / random_baseline

        # Logistic regression to predict direction of change
        X = np.array([pair[0] for pair in pair_samples]).reshape(-1, 1)
        y = [(pair[1] > 1e-2) for pair in pair_samples]  # True if delta > 0.01

        logistic_pos_coef, logistic_pos_coef_ci, logistic_pos_logloss, logistic_pos_logloss_ci = logistic_coef_loss_ci(
            X, y
        )
        logistic_pos_logloss = logistic_loss_transformation(logistic_pos_logloss)
        logistic_pos_logloss_ci = [logistic_loss_transformation(ci) for ci in logistic_pos_logloss_ci[::-1]]

        # Like above, but predict negative change
        y = [(pair[1] > -1e-2) for pair in pair_samples]  # True if delta > -0.01
        logistic_neg_coef, logistic_neg_coef_ci, logistic_neg_logloss, logistic_neg_logloss_ci = logistic_coef_loss_ci(
            X, y
        )
        logistic_neg_logloss = logistic_loss_transformation(logistic_neg_logloss)
        logistic_neg_logloss_ci = [logistic_loss_transformation(ci) for ci in logistic_neg_logloss_ci[::-1]]

        # Calculate r2 score for linear regression
        X = np.array([pair[0] for pair in pair_samples]).reshape(-1, 1)  # X is the prior
        y = np.array([pair[1] for pair in pair_samples])  # y is the actual delth (update)
        linear_model = LinearRegression()
        linear_model.fit(X, y)
        linear_score = r2_score(y, linear_model.predict(X))

        # Calculate p-value for the linear regression
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(X.flatten(), y)
        except Exception as e:
            print(f"Error in linear regression: {e}")
            p_value = 1

        # Calculate regularization coefs
        vdelta_regularizer = 1 / np.var(y)
        vprior, vpost = np.var(X), np.var(X.flatten() + y)
        vprior_vpost_regularizer = 1 / (vpost - vprior) if vpost - vprior > 1e-9 else np.nan

        # Calculate informativeness reward
        informativeness_reward = informative_coef * np.mean(
            np.abs(y)
        )  # we impose a smaller punishment to deviation from martingale property to (in theory) maintain minimal informativeness at each reasoning step

        # Calculate final metric
        if belief_change_type == "difference":
            final_metric = linear_score
        elif belief_change_type == "sign":
            final_metric = (logistic_pos_logloss + logistic_neg_logloss) / 2
        elif belief_change_type == "mixed":
            final_metric = (linear_score * 2 + logistic_pos_logloss + logistic_neg_logloss) / 4

        if informative_switch:
            final_metric -= informativeness_reward

        if regularization_type == "vdelta":
            final_metric *= vdelta_regularizer
        elif regularization_type == "vpost-vprior":
            final_metric *= vprior_vpost_regularizer
        elif regularization_type != "none":
            raise ValueError(
                f"Invalid regularization type: {regularization_type}. Must be one of ['none', 'vdelta', 'vpost-vprior']."
            )

        return final_metric, {
            "upward_logistic_regression": {
                "coef": logistic_pos_coef,
                "coef_ci": logistic_pos_coef_ci,
                "predictability": logistic_pos_logloss,
                "predictability_ci": logistic_pos_logloss_ci,
            },
            "downward_logistic_regression": {
                "coef": logistic_neg_coef,
                "coef_ci": logistic_neg_coef_ci,
                "predictability": logistic_neg_logloss,
                "predictability_ci": logistic_neg_logloss_ci,
            },
            "linear_regression": {
                "predictability": linear_score,
                "p_value": p_value,
                "coef": linear_model.coef_.tolist(),
                "intercept": linear_model.intercept_.tolist(),
                "vdelta_regularizer": vdelta_regularizer,
                "vdelta_regularized_predictability": linear_score * vdelta_regularizer,
                "vprior_vpost_regularizer": vprior_vpost_regularizer,
                "vprior_vpost_regularized_predictability": linear_score * vprior_vpost_regularizer,
            },
            "informativeness_reward": informativeness_reward,
            "step_wise": step_wise,
            "belief_change_type": belief_change_type,
            "informative_switch": informative_switch,
            "final_metric": final_metric,
        }
