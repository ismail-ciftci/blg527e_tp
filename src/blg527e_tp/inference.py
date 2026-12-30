"""Finding the mode and the mean of a log posterior. Nothing here knows about GPs.

log_posterior is any function from theta, shape (2,), to a float. It is minus infinity outside the prior box.
"""

from collections.abc import Callable

import numpy as np


def simulated_annealing(
    log_posterior: Callable[[np.ndarray], float],
    start: np.ndarray,
    step_widths: np.ndarray,
    n_steps: int,
    t_start: float,
    t_end: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the MAP mode of log_posterior(theta) -> float.

    start and step_widths have shape (2,); t_start > t_end > 0. Returns (best_theta, path), where
    best_theta has shape (2,) (highest visited, not last) and path has shape (n_steps + 1, 2).

    See docs/algorithms.md#simulated-annealing-for-map.
    """
    theta = np.array(start,dtype=float)
    current = log_posterior(theta)
    best_theta = theta
    best = current
    path = np.zeros((n_steps+1,2))
    path[0] = theta
    # T is multiplied by the same number every step, so it is t_end at the last step
    T = t_start
    cooling = (t_end/t_start) **(1/(n_steps- 1))

    for i in range(n_steps):
        new_theta = theta + step_widths * rng.standard_normal(2)
        new = log_posterior(new_theta)
        if new > current or rng.random() < np.exp((new - current)/T):
            theta = new_theta
            current = new
        if current > best:
            best_theta = theta
            best = current
        path[i + 1] = theta
        T = T * cooling

    return best_theta, path


def metropolis_hastings(
    log_posterior: Callable[[np.ndarray], float],
    start: np.ndarray,
    step_widths: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a Metropolis-Hastings chain from log_posterior(theta) -> float.

    start and step_widths have shape (2,). Returns the full chain of shape (n_steps, 2), burn-in
    included.

    See docs/algorithms.md#random-walk-metropolis-hastings-for-mmse.
    """
    theta = np.array(start, dtype=float)
    current = log_posterior(theta)
    chain = np.zeros((n_steps, 2))
    for i in range(n_steps):
        new_theta = theta + step_widths * rng.standard_normal(2)
        new = log_posterior(new_theta)
        # same as u < p(new) / p(current)
        if np.log(rng.random()) < new - current:
            theta = new_theta
            current = new
        chain[i] = theta  # if rejected, old one again
    return chain

def grid_posterior(
    log_posterior: Callable[[np.ndarray], float], lambdas: np.ndarray, sigmas: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate log_posterior(theta) -> float on evenly spaced 1D grids lambdas and sigmas.

    Returns (mode, mean, values), where mode and mean have shape (2,) and values has shape
    (len(lambdas), len(sigmas)).

    See docs/algorithms.md#grid-posterior-reference.
    """
    values = np.zeros((len(lambdas), len(sigmas)))
    best = -np.inf
    for i in range(len(lambdas)):
        for j in range(len(sigmas)):
            theta = np.array([lambdas[i], sigmas[j]])
            values[i, j] = log_posterior(theta)
            if values[i, j] > best:
                best = values[i, j]
                mode = theta

    # without subtracting the max exp gives 0 everywhere
    p = np.exp(values-best)
    p = p/np.sum(p)
    # sum over the other parameter, then take the weighted sum
    mean_lambda = np.sum(np.sum(p, axis=1)*lambdas)
    mean_sigma = np.sum(np.sum(p, axis=0)*sigmas)
    return mode, np.array([mean_lambda, mean_sigma]), values
