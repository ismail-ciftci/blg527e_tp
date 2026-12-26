"""Compare a chosen prior box with every distance curve of the paper, on fresh datasets.

Only the MMSE curves of Figure 1 at sigma of 0.5 and above were used to choose the box, so the
MAP curves, the higher SNR values and Figure 3 are independent checks.

Usage: check_box.py FIGURE_VALUES.csv LAMBDA_LOW LAMBDA_HIGH SIGMA_LOW SIGMA_HIGH RUNS WORKERS
"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scan_bounds import surfaces

SEED_OFFSET = 1_000_000  # keeps these datasets apart from those of the scan
SETTINGS = [(50, s) for s in (2.0, 1.0, 0.8, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02)] + [
    (n, 0.05) for n in (25, 30, 40, 75, 100)]


class BoxGrid:
    def __init__(self, bounds):
        self.lam = np.geomspace(bounds[0], bounds[1], 90)
        self.sig = np.geomspace(bounds[2], bounds[3], 120)
        self.weight = np.outer(np.gradient(self.lam), np.gradient(self.sig))


def estimates(log_post, grid):
    i, j = np.unravel_index(np.argmax(log_post), log_post.shape)
    p = np.exp(log_post - log_post.max()) * grid.weight
    p /= p.sum()
    return {"MAP": np.array([grid.lam[i], grid.sig[j]]),
            "MMSE": np.array([p.sum(1) @ grid.lam, p.sum(0) @ grid.sig])}


def distance(x, y, theta):
    x_new = np.linspace(0, 20, 401)
    cov = np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * theta[0] ** 2)) + theta[1] ** 2 * np.eye(len(x))
    fit = np.exp(-((x_new[:, None] - x[None, :]) ** 2) / (2 * theta[0] ** 2)) @ np.linalg.solve(cov, y)
    return np.trapezoid((fit - np.sin(0.2 * np.pi * x_new)) ** 2, x_new) / 20


def one_run(task):
    n, sigma, seed, bounds = task
    grid = BoxGrid(bounds)
    rng = np.random.default_rng([SEED_OFFSET + seed, n, int(round(1000 * sigma))])
    x = rng.uniform(0, 20, n)
    y = np.sin(0.2 * np.pi * x) + sigma * rng.normal(size=n)
    quad, logdet, _ = surfaces(x, y, x[:1], grid)
    thetas = {f"ML-{k}": v for k, v in estimates(-0.5 * (quad + logdet), grid).items()}
    half = n // 2
    folds = []
    for fit, held in ((slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))):
        errors = ((surfaces(x[fit], y[fit], x[held], grid)[2] - y[held]) ** 2).sum(2)
        count = len(x[held])
        folds.append(estimates(-errors / (2 * grid.sig**2) - count / 2 * np.log(grid.sig**2), grid))
    thetas.update({f"PCV-{k}": (folds[0][k] + folds[1][k]) / 2 for k in ("MAP", "MMSE")})
    return (n, sigma), {method: distance(x, y, theta) for method, theta in thetas.items()}


def main(values_path: str, *numbers: str) -> None:
    bounds = tuple(float(v) for v in numbers[:4])
    runs, workers = int(numbers[4]), int(numbers[5])
    with open(values_path, encoding="ascii") as handle:
        paper = {(int(float(r["n"])), float(r["sigma"]), r["method"]): float(r["value"])
                 for r in csv.DictReader(handle) if r["figure"].endswith("distance")}
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    tasks = [(n, s, seed, bounds) for seed in range(runs) for n, s in SETTINGS]
    collected: dict[tuple[int, float], list[dict[str, float]]] = {}
    with ProcessPoolExecutor(workers) as pool:
        for setting, result in pool.map(one_run, tasks, chunksize=8):
            collected.setdefault(setting, []).append(result)
    methods = ("ML-MAP", "ML-MMSE", "PCV-MAP", "PCV-MMSE")
    print(f"bounds {bounds}, {runs} runs; each cell: simulated / paper (standard error of simulated)")
    print(f"{'N':>4} {'sigma':>6} " + " ".join(f"{m:^27}" for m in methods))
    for (n, sigma), results in collected.items():
        cells = []
        for m in methods:
            v = np.array([r[m] for r in results])
            cells.append(f"{v.mean():8.5f} /{paper[n, sigma, m]:8.5f} ({v.std(ddof=1) / len(v) ** 0.5:.5f})")
        print(f"{n:>4} {sigma:>6g} " + " ".join(cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
