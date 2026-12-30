"""Figures. Nothing here runs an experiment."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes


def plot_metric(ax: Axes, results_dir: Path, metric: str, against: str, average: str) -> None:
    """Plot log-log error curves from sweep CSV files in results_dir onto ax, one line per method.

    metric is "distance" or "mse"; against is "snr" or "n"; average is "mean" (with standard error
    bars) or "median". Raises ValueError on invalid names or when no CSV files are found.

    See docs/algorithms.md#trial-protocol-and-evaluation-metrics.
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
    """Plot filled contours of values (len(lambdas), len(sigmas)) from grid_posterior onto ax.

    Overlays path (k, 2) with start and end markers when path is not None.

    See docs/algorithms.md#marginal-likelihood-posterior and
    docs/algorithms.md#trial-protocol-and-evaluation-metrics.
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
        # alpha keeps overlapping steps from hiding the peak; zorder puts markers above the path
        ax.plot(path[:, 0], path[:, 1], alpha=0.5, label="path")
        ax.scatter(path[0, 0], path[0, 1], zorder=3, label="start")
        ax.scatter(path[-1, 0], path[-1, 1], zorder=3, label="end")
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
    """Plot training points, true function, posterior mean, and +/- 2 std band onto ax.

    (x_train, y_train) have shape (n,); x_new, mean, variance, and f_true have shape (m,).

    See docs/algorithms.md#gaussian-process-regression and
    docs/algorithms.md#trial-protocol-and-evaluation-metrics.
    """
    std = np.sqrt(np.maximum(variance, 0.0))
    # alpha keeps the band from hiding the curves; zorder puts training points above the lines
    ax.fill_between(x_new, mean - 2 * std, mean + 2 * std, alpha=0.25, label="mean +/- 2 std")
    ax.plot(x_new, f_true, label="true function")
    ax.plot(x_new, mean, label="posterior mean")
    ax.scatter(x_train, y_train, zorder=3, label="training data")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
