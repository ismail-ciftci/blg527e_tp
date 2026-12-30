"""The paper's synthetic data, and the distance between a fitted function and the true one."""

import numpy as np


def sine_function(x: np.ndarray) -> np.ndarray:
    """Evaluate the noise-free target function at inputs x; returns shape matching x.

    See docs/algorithms.md#observation-model-and-synthetic-dataset.
    """
    return np.sin(0.2 * np.pi * x)


def generate_dataset(
    n: int, sigma: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate training and noisy test splits (x_train, y_train, x_test, y_test), each of shape (n,).

    sigma is the noise standard deviation.

    See docs/algorithms.md#observation-model-and-synthetic-dataset.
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
    """Mean squared difference between f_predicted and f_true on evenly spaced inputs over [0, 20].

    Both inputs are 1D arrays of equal length; returns a float.

    See docs/algorithms.md#trial-protocol-and-evaluation-metrics.
    """
    diff = (f_predicted - f_true) ** 2
    h = 20/(len(diff)-1)

    # area of one trapezoid = (left + right)/2*h
    integral = np.sum((diff[:-1]+diff[1:])/2*h)
    return integral/20
