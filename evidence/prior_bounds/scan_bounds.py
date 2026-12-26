"""Score candidate prior boxes for (lambda, sigma) against the paper's plotted distances.

Each posterior is evaluated on a fixed grid, so no annealing or sampling error enters.
For every candidate box the MMSE estimate is the posterior mean restricted to the box, and
its distance to the true function is compared with the value plotted in Figure 1.

Usage: scan_bounds.py FIGURE_VALUES.csv OUTPUT.csv RUNS WORKERS
"""

import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

N = 50
SCAN_SIGMAS = (2.0, 1.0, 0.8, 0.7, 0.5, 0.3, 0.2)
LAMBDA_LOWS = (0.02, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
LAMBDA_HIGHS = (5.0, 7.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 20.0, 30.0)
SIGMA_LOWS = (0.002,)
SIGMA_HIGHS = (1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 20.0)
ML_VARIANTS = {"half": 0.5, "printed": 1.0}
PCV_VARIANTS = ("correct", "eq8", "kfold")
LOWEST_SIGMA = 0.5  # noise levels used to rank the boxes, as in summarize_scan.py
RESAMPLES = 1000
RESAMPLED_PAIR = ("ML-MMSE half", "PCV-MMSE correct")
MIN_MASS = 1e-9  # below this share of the grid's mass a box is summed directly


@dataclass(frozen=True)
class Grid:
    lam: np.ndarray
    sig: np.ndarray
    weight: np.ndarray
    boxes: np.ndarray  # index ranges: lambda start, stop, sigma start, stop


def make_grid() -> Grid:
    lam = np.unique(np.concatenate([np.geomspace(0.02, 30, 80), LAMBDA_LOWS, LAMBDA_HIGHS]))
    sig = np.unique(np.concatenate([np.geomspace(0.002, 20, 100), SIGMA_LOWS, SIGMA_HIGHS]))
    boxes = [
        (np.searchsorted(lam, a), np.searchsorted(lam, b, side="right"),
         np.searchsorted(sig, c), np.searchsorted(sig, d, side="right"))
        for a, b, c, d in itertools.product(LAMBDA_LOWS, LAMBDA_HIGHS, SIGMA_LOWS, SIGMA_HIGHS)
    ]
    return Grid(lam, sig, np.outer(np.gradient(lam), np.gradient(sig)), np.array(boxes))


def surfaces(x, y, x_new, grid):
    """Quadratic term and log determinant of ML, and predictions at x_new, over the grid."""
    quad = np.empty((len(grid.lam), len(grid.sig)))
    logdet = np.empty_like(quad)
    predictions = np.empty((len(grid.lam), len(grid.sig), len(x_new)))
    within = (x[:, None] - x[None, :]) ** 2
    across = (x_new[:, None] - x[None, :]) ** 2
    for i, lam in enumerate(grid.lam):
        values, vectors = np.linalg.eigh(np.exp(-within / (2 * lam**2)))
        spectrum = np.maximum(values, 0)[:, None] + grid.sig**2
        rotated = vectors.T @ y
        quad[i] = (rotated[:, None] ** 2 / spectrum).sum(0)
        logdet[i] = np.log(spectrum).sum(0)
        predictions[i] = ((np.exp(-across / (2 * lam**2)) @ vectors) @ (rotated[:, None] / spectrum)).T
    return quad, logdet, predictions


def box_means(log_post, grid):
    """Posterior mean of (lambda, sigma) restricted to every box."""
    p = np.exp(log_post - log_post.max()) * grid.weight
    p /= p.sum()
    stack = np.stack([p, p * grid.lam[:, None], p * grid.sig])
    total = np.zeros((3, p.shape[0] + 1, p.shape[1] + 1))
    total[:, 1:, 1:] = stack.cumsum(1).cumsum(2)
    a, b, c, d = grid.boxes.T
    mass, lam, sig = total[:, b, d] - total[:, a, d] - total[:, b, c] + total[:, a, c]
    small = mass < MIN_MASS
    out = np.stack([lam, sig], 1) / np.where(small, 1, mass)[:, None]
    for k in np.flatnonzero(small):
        i, j, m, n = grid.boxes[k]
        local = log_post[i:j, m:n]
        q = np.exp(local - local.max()) * grid.weight[i:j, m:n]
        q /= q.sum()
        out[k] = (q.sum(1) @ grid.lam[i:j], q.sum(0) @ grid.sig[m:n])
    return out


def interpolate(surface, theta, grid):
    """Bilinear interpolation of log(surface) in log(lambda), log(sigma)."""
    u = np.interp(np.log(theta[:, 0]), np.log(grid.lam), np.arange(len(grid.lam)))
    v = np.interp(np.log(theta[:, 1]), np.log(grid.sig), np.arange(len(grid.sig)))
    i = np.minimum(u.astype(int), len(grid.lam) - 2)
    j = np.minimum(v.astype(int), len(grid.sig) - 2)
    s, t, z = u - i, v - j, np.log(surface)
    return np.exp((1 - s) * (1 - t) * z[i, j] + s * (1 - t) * z[i + 1, j]
                  + (1 - s) * t * z[i, j + 1] + s * t * z[i + 1, j + 1])


def one_run(task):
    """Distance of each MMSE variant for every box, on one simulated dataset."""
    sigma, seed = task
    grid = make_grid()
    rng = np.random.default_rng([seed, int(round(1000 * sigma))])
    x = rng.uniform(0, 20, N)
    y = np.sin(0.2 * np.pi * x) + sigma * rng.normal(size=N)
    x_new = np.linspace(0, 20, 201)
    truth = np.sin(0.2 * np.pi * x_new)
    quad, logdet, predictions = surfaces(x, y, x_new, grid)
    distance = np.trapezoid((predictions - truth) ** 2, x_new, axis=2) / 20
    out = {}
    for name, factor in ML_VARIANTS.items():
        out[f"ML-MMSE {name}"] = interpolate(distance, box_means(-factor * (quad + logdet), grid), grid)
    half = N // 2
    squared_errors = []
    for fit, held in ((slice(0, half), slice(half, N)), (slice(half, N), slice(0, half))):
        predicted = surfaces(x[fit], y[fit], x[held], grid)[2]
        squared_errors.append(((predicted - y[held]) ** 2).sum(2))
    for name in PCV_VARIANTS:
        coefficient = {"correct": half / 2, "eq8": 0.5, "kfold": 1.0}[name]
        means = [box_means(-s / (2 * grid.sig**2) - coefficient * np.log(grid.sig**2), grid) for s in squared_errors]
        out[f"PCV-MMSE {name}"] = interpolate(distance, sum(means) / 2, grid)
    return sigma, out


def resampled_best(collected, paper, labels):
    """How often each box fits best when the simulated datasets are drawn again with replacement."""
    rng = np.random.default_rng(0)
    counts: dict[tuple[float, ...], int] = {}
    keys = [key for key in collected if key[0] in RESAMPLED_PAIR]
    arrays = {key: np.array(collected[key]) for key in keys}
    for _ in range(RESAMPLES):
        total = np.zeros(len(labels))
        for sigma in (s for s in SCAN_SIGMAS if s >= LOWEST_SIGMA):
            for name in RESAMPLED_PAIR:
                a = arrays[name, sigma]
                pick = rng.integers(len(a), size=len(a))
                weights = np.bincount(pick, minlength=len(a)) / len(a)
                total += np.log(weights @ a / paper[name.split()[0], sigma]) ** 2
        best = labels[int(np.argmin(total))]
        counts[best] = counts.get(best, 0) + 1
    for index, field in enumerate(("lambda_low", "lambda_high", "sigma_low", "sigma_high")):
        share: dict[float, float] = {}
        for box, count in counts.items():
            share[box[index]] = share.get(box[index], 0) + count / RESAMPLES
        print(f"resampled best {field}: " + ", ".join(f"{v:g}: {s:.3f}" for v, s in sorted(share.items())))


def main(values_path: str, output_path: str, runs: str, workers: str) -> None:
    with open(values_path, encoding="ascii") as handle:
        paper = {(r["method"], float(r["sigma"])): float(r["value"])
                 for r in csv.DictReader(handle) if r["figure"] == "figure_1_distance"}
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # inherited by the workers
    tasks = [(sigma, seed) for seed in range(int(runs)) for sigma in SCAN_SIGMAS]
    collected: dict[tuple[str, float], list[np.ndarray]] = {}
    with ProcessPoolExecutor(int(workers)) as pool:
        for sigma, out in pool.map(one_run, tasks, chunksize=5):
            for name, values in out.items():
                collected.setdefault((name, sigma), []).append(values)
    labels = list(itertools.product(LAMBDA_LOWS, LAMBDA_HIGHS, SIGMA_LOWS, SIGMA_HIGHS))
    with open(output_path, "w", newline="\n", encoding="ascii") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["variant", "sigma", "lambda_low", "lambda_high", "sigma_low", "sigma_high",
                         "mean_distance", "standard_error", "paper"])
        for (name, sigma), values in sorted(collected.items()):
            array = np.array(values)
            mean, error = array.mean(0), array.std(0, ddof=1) / np.sqrt(len(array))
            for label, m, e in zip(labels, mean, error):
                writer.writerow([name, sigma, *label, f"{m:.5g}", f"{e:.3g}", paper[(name.split()[0], sigma)]])
    resampled_best(collected, paper, labels)
    print(f"{len(tasks)} runs, {len(labels)} boxes, written to {output_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
