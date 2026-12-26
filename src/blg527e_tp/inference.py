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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError
