"""Figures. Nothing here runs an experiment."""

import csv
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
    if metric not in ("distance", "mse"):
        raise ValueError(f"unknown metric: {metric}")
    if against not in ("snr", "n"):
        raise ValueError(f"unknown x-axis: {against}")
    if average not in ("mean", "median"):
        raise ValueError(f"unknown average: {average}")

    csv_files = sorted(Path(results_dir).glob("*.csv"))
    if not csv_files:
        raise ValueError(f"no CSV files found in {results_dir}")

    groups = {}
    for csv_file in csv_files:
        with csv_file.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                method = row["objective"] + "-" + row["estimator"]
                if against == "snr":
                    x_val = 0.5 / float(row["sigma"]) ** 2
                else:
                    x_val = float(row["n"])

                if method not in groups:
                    groups[method] = {}
                if x_val not in groups[method]:
                    groups[method][x_val] = []
                groups[method][x_val].append(float(row[metric]))

    for method in ("ML-MAP", "ML-MMSE", "PCV-MAP", "PCV-MMSE"):
        if method not in groups:
            continue
        xs = sorted(groups[method])
        ys = []
        ses = []
        for x_val in xs:
            vals = np.array(groups[method][x_val], dtype=float)
            if average == "mean":
                ys.append(np.mean(vals))
                if len(vals) > 1:
                    ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                else:
                    ses.append(0.0)
            else:
                ys.append(np.median(vals))

        if average == "mean":
            ax.errorbar(xs, ys, yerr=ses, label=method)
        else:
            ax.plot(xs, ys, label=method)

    ax.set_xscale("log")
    ax.set_yscale("log")
    if against == "snr":
        ax.set_xlabel("SNR")
    else:
        ax.set_xlabel("N")
    if metric == "distance":
        ax.set_ylabel("Distance")
    else:
        ax.set_ylabel("MSE")
    ax.legend()


def plot_log_posterior(
    ax: Axes, lambdas: np.ndarray, sigmas: np.ndarray, values: np.ndarray, path: np.ndarray | None
) -> None:
    """Contours of the values from grid_posterior, with an annealing path or a chain on top if given.

    Book: Figure 17.9(a), p. 580. Notebook: gpr_demo_marglik.
    """
    # values has shape (len(lambdas), len(sigmas)); contour expects (len(sigmas), len(lambdas))
    z = np.array(values, dtype=float).T
    z[~np.isfinite(z)] = np.nan

    vmax = np.nanmax(z)
    vmin = max(np.nanmin(z), vmax - 50.0)
    if vmin < vmax:
        levels = np.linspace(vmin, vmax, 20)
        ax.contourf(lambdas, sigmas, z, levels=levels, extend="min")
    else:
        ax.contourf(lambdas, sigmas, z)

    if path is not None:
        ax.plot(path[:, 0], path[:, 1], label="path")
        ax.scatter(path[0, 0], path[0, 1], label="start")
        ax.scatter(path[-1, 0], path[-1, 1], label="end")
        ax.legend()

    ax.set_xlabel("lambda")
    ax.set_ylabel("sigma")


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
    std = np.sqrt(np.maximum(variance, 0.0))
    ax.fill_between(x_new, mean - 2 * std, mean + 2 * std, alpha=0.25, label="mean +/- 2 std")
    ax.plot(x_new, f_true, label="true function")
    ax.plot(x_new, mean, label="posterior mean")
    ax.scatter(x_train, y_train, label="training data")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
