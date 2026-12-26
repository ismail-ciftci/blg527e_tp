"""The paper's experiment: four estimates of theta per dataset, repeated over many datasets."""

from pathlib import Path

import numpy as np

from blg527e_tp.gp import fit_gp, predict_mean, predict_variance
from blg527e_tp.data import sine_function

# Stated in the paper, Section V.
N_FOLDS = 2
N_TRIALS = 500

# (N, sigma) settings of Figures 1 and 2, then of Figures 3 and 4; read from the figures.
SNR_CASES = [(50, s) for s in (2.0, 1.0, 0.8, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02)]
SIZE_CASES = [(n, 0.05) for n in (25, 30, 40, 50, 75, 100, 150, 250)]

# Prior box in the order (lambda, sigma); inferred in evidence/prior_bounds.
LOWER = np.array([2.0, 0.002])
UPPER = np.array([12.0, 5.0])

# The start, step widths, temperatures and burn-in are not in the paper. Add them here once the
# inference_checks notebook has settled them. ML and PCV use the same values.


def estimate_theta(
    x: np.ndarray,
    y: np.ndarray,
    objective: str,
    estimator: str,
    lower: np.ndarray,
    upper: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Estimate theta from the training data with one of the four methods; shape (2,).

    objective is "ML" or "PCV". estimator is "MAP" (simulated annealing) or "MMSE" (mean of the
    Metropolis-Hastings samples after burn-in). Raise ValueError for any other name.

    ML: one estimate from ml_log_posterior on all the data.
    PCV: split the points at random into N_FOLDS folds. For each fold, fit on it and score all the
    other points with pcv_log_posterior, and estimate theta. Return the average over the folds.

    Paper: Section III for ML; Section IV, steps 1 to 3 and eq. 10, for PCV.
    Book: eq. 4.106, p. 126, for contrast: standard cross-validation averages the errors, not theta.
    """
    raise NotImplementedError


def run_trial(n: int, sigma: float, seed: int, lower: np.ndarray, upper: np.ndarray, n_steps: int) -> list[dict]:
    """Apply the four methods to one dataset and return one row per method.

    1. Generate the dataset.
    2. Estimate theta with each method, from the training data only.
    3. Fit the GP on the whole training set with that theta.
    4. Compute the distance to the true function, and the mean squared error on the test outputs.

    Row: n, sigma, seed, objective, estimator, lambda_hat, sigma_hat, distance, mse.
    Give the dataset and each method its own generator (numpy.random.SeedSequence.spawn), so that a
    change in one method leaves the others alone.

    Paper: Section V. Book: eq. 4.105, p. 125 (refit on all the data); eq. 11.50, p. 381 (error).
    """
    rng_gen = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6))
    x = next(rng_gen).uniform(0, 20, (2*n,))
    y = sine_function(x) + next(rng_gen).normal(0, sigma, (2*n,))
    x_grid = np.linspace(0, 20, 1000)
    f_grid = sine_function(x_grid)

    x_train, x_test = x[:n], x[n:]
    y_train, y_test = y[:n], y[n:]

    results = []
    for objective in ("ML", "PCV"):
        for estimator in ("MAP", "MMSE"):
            theta = estimate_theta(x_train, y_train, objective, estimator, lower, upper, n_steps, next(rng_gen))
            L, alpha = fit_gp(x_train, y_train, theta)
            f_hat = predict_mean(x_train, alpha, x_grid, theta[0])
            distance = np.mean((f_hat - f_grid)**2)
            f_test = predict_mean(x_train, alpha, x_test, theta[0])
            mse = np.mean((f_test-y_test)**2)
            result = {
                "n": n,
                "sigma": sigma,
                "seed": seed,
                "objective": objective,
                "estimator": estimator,
                "lambda_hat": theta[0],
                "sigma_hat": theta[1],
                "distance": distance,
                "mse": mse
                }
            results.append(result)

    return results


def run_sweep(
    cases: list[tuple[int, float]],
    n_trials: int,
    lower: np.ndarray,
    upper: np.ndarray,
    n_steps: int,
    out_dir: Path,
    n_workers: int,
) -> None:
    """Run n_trials trials for each (n, sigma) case and write one CSV file per case.

    Write a file only when all its trials are done, and skip cases whose file exists, so that an
    interrupted sweep can be restarted. Add the bounds, n_steps and the git commit to every row. Use a
    new folder whenever a setting or the code changes. An error in a trial stops the sweep.

    Watch for: limit each worker to one linear algebra thread, or the workers compete.

    Paper: Section V, 500 runs per setting.
    """
    raise NotImplementedError
