"""The paper's synthetic data, and the distance between a fitted function and the true one."""

import numpy as np


def sine_function(x: np.ndarray) -> np.ndarray:
    """The true function sin(0.2 pi x), without noise.

    Paper: eq. 13.
    """
    return np.sin(0.2 * np.pi * x)


def generate_dataset(
    n: int, sigma: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return x_train, y_train, x_test, y_test, each of shape (n,).

    Draw 2n inputs uniformly on [0, 20], add Gaussian noise with standard deviation sigma to the sine,
    and use half for training and half for testing. The test outputs are noisy too.

    Paper: Section V, eq. 13. Book: eq. 2.120, p. 59.
    """
    x = rng.uniform(0, 20, 2 * n)
    noise = sigma * rng.standard_normal(2 * n)
    y = sine_function(x) + noise

    # mix the pairs like the paper does, first half is train and second half is test
    order = rng.permutation(2 * n)
    x = x[order]
    y = y[order]
    return x[:n], y[:n], x[n:], y[n:]


def function_distance(f_predicted: np.ndarray, f_true: np.ndarray) -> float:
    """Mean squared difference between two functions evaluated on the same evenly spaced inputs.

    f_true is the noise-free sine. The paper prints an integral over [0, 20], but the values it plots
    are the mean, which is the integral divided by 20. Integrate with the trapezoid rule.

    Paper: Section V, D(f-hat, f), plotted in Figures 1 and 3.
    """
    diff = (f_predicted - f_true) ** 2
    h = 20/(len(diff)-1)

    # area of one trapezoid = (left + right)/2*h
    integral = np.sum((diff[:-1]+diff[1:])/2*h)
    return integral/20
