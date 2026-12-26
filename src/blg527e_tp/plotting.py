"""Figures. Nothing here runs an experiment."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes


def plot_metric(ax: Axes, results_dir: Path, metric: str, against: str, average: str) -> None:
    """Draw one of the paper's four figures from the CSV files of a sweep: log-log, one line per method.

    metric is "distance" (Figures 1 and 3) or "mse" (Figures 2 and 4). against is "snr", which is
    0.5 / sigma^2, or "n". average is "mean", as in the paper, or "median": a few bad fits can set the
    mean at high SNR. Show the standard error with the mean.

    The paper's own values are in evidence/prior_bounds/figure_values.csv.

    Paper: Figures 1 to 4. Book: eq. 3.64, p. 90 (SNR); standard error, p. 126.
    """
    raise NotImplementedError


def plot_log_posterior(
    ax: Axes, lambdas: np.ndarray, sigmas: np.ndarray, values: np.ndarray, path: np.ndarray | None
) -> None:
    """Contours of the values from grid_posterior, with an annealing path or a chain on top if given.

    Book: Figure 17.9(a), p. 580. Notebook: gpr_demo_marglik.
    """
    raise NotImplementedError


def plot_gp_fit(
    ax: Axes,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_new: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    f_true: np.ndarray,
) -> None:
    """Training points, posterior mean with a band of two standard deviations, and the true function.

    Book: Figure 17.8, p. 578. Notebook: gpr_demo_change_hparams.
    """
    raise NotImplementedError
