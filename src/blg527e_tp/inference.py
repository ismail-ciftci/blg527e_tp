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
    """Search for the maximum of log_posterior; this gives the MAP estimate.

    At each step, add Gaussian noise with standard deviations step_widths to theta. Accept the new
    point if it is higher, otherwise with probability exp(change / T). T falls geometrically from
    t_start to t_end.

    Returns the highest point visited (not the last one), and the path, shape (n_steps + 1, 2).

    Paper: Section V, for eq. 6 and 11. Book: no algorithm; eq. 2.95, p. 55, and Figure 2.12, p. 54,
    show how a falling temperature concentrates a distribution on its mode.
    Notebook: simulated_annealing_2d_demo, which minimizes the negative log and rounds to integers.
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
    """Draw samples from the posterior; their mean after burn-in is the MMSE estimate.

    At each step, add Gaussian noise with standard deviations step_widths to theta. Accept the new
    point with probability min(1, exp(new - current)), compared in logs because densities underflow.
    When a point is rejected, store the current one again.

    Returns the whole chain, burn-in included, shape (n_steps, 2).

    Paper: Section V, for eq. 7 and 12. Book: no algorithm; "MCMC approximation", p. 153 to 154, says
    why the normalizing constant is not needed.
    Notebook: mcmc_gmm_demo, for the effect of the step width.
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
    """Mode and mean by evaluating log_posterior on a grid: the reference for the two methods above.

    lambdas and sigmas are evenly spaced. The mode is the highest grid point. The mean weights each
    point by exp(value); subtract the largest value first, or the exponentials underflow.

    Returns the mode, the mean, and the values, shape (len(lambdas), len(sigmas)).

    Not in the paper. Book: "Grid approximation", p. 152; log-sum-exp trick, p. 56.
    Watch for: the posterior is narrow in sigma at high SNR, so sigmas needs fine steps there.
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
