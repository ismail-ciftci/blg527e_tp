"""GP regression with an RBF kernel, and the two log posteriors of theta that the paper compares.

theta = [lambda, sigma]: the kernel length scale and the noise standard deviation (not the variance).
See docs/algorithms.md for equations and source citations.
"""

import numpy as np


def rbf_kernel(x_a: np.ndarray, x_b: np.ndarray, length_scale: float) -> np.ndarray:
    """Pairwise RBF covariance matrix for 1D arrays x_a (n,) and x_b (m,); returns shape (n, m).

    Unit signal variance; observation noise is not included.

    See docs/algorithms.md#gaussian-process-regression.
    """
    return np.exp(-((x_a[:, np.newaxis] - x_b[np.newaxis, :])**2)/(2*length_scale**2))

def _forward_substitution(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = b.shape[0]
    x = np.zeros(b.shape)

    for i in range(0, n):
        x[i] = (b[i] - A[i, :i] @ x[:i]) / A[i, i]

    return x

def fit_gp(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a GP to 1D training arrays x and y (n,) at theta = [lambda, sigma] (2,).

    sigma is a standard deviation. Returns (L, alpha), where L has shape (n, n) and alpha has shape (n,).

    See docs/algorithms.md#gaussian-process-regression.
    """
    length_scale, sigma = theta.flatten().tolist()
    K = rbf_kernel(x, x, length_scale)
    L = np.linalg.cholesky(K + np.eye(y.size)*sigma**2)
    alpha = _forward_substitution(L.T[::-1, ::-1], _forward_substitution(L, y)[::-1])[::-1]

    return L, alpha


def predict_mean(x_train: np.ndarray, alpha: np.ndarray, x_new: np.ndarray, length_scale: float) -> np.ndarray:
    """GP posterior mean at 1D inputs x_new (m,) using training inputs x_train (n,) and alpha (n,).

    Returns shape (m,).

    See docs/algorithms.md#gaussian-process-regression.
    """
    return rbf_kernel(x_train, x_new, length_scale).T @ alpha



def predict_variance(x_train: np.ndarray, L: np.ndarray, x_new: np.ndarray, length_scale: float) -> np.ndarray:
    """Noise-free GP posterior variance at 1D inputs x_new (m,) using x_train (n,) and Cholesky L (n, n).

    Returns shape (m,).

    See docs/algorithms.md#gaussian-process-regression.
    """
    v = _forward_substitution(L, rbf_kernel(x_train, x_new, length_scale))
    return 1 - np.sum(v**2, axis=0)


def ml_log_posterior(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Log marginal likelihood posterior of theta = [lambda, sigma] on x, y (n,), up to a constant.

    theta, lower, and upper have shape (2,). Returns -inf outside [lower, upper] without fitting.

    See docs/algorithms.md#marginal-likelihood-posterior.
    """
    if np.any(theta < lower) or np.any(theta > upper):
        return - np.inf
    L, alpha = fit_gp(x, y, theta)
    return (-1/2) * y.T @ alpha - np.sum(np.log(np.diag(L))) - (y.size/2) * np.log(2*np.pi)


def pcv_log_posterior(
    theta: np.ndarray,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_held: np.ndarray,
    y_held: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Single-fold PCV log posterior of theta = [lambda, sigma], up to a constant.

    (x_fit, y_fit) and (x_held, y_held) are 1D arrays; theta, lower, and upper have shape (2,).
    Returns -inf outside [lower, upper] without fitting.

    See docs/algorithms.md#probabilistic-cross-validation-posterior.
    """
    if np.any(theta < lower) or np.any(theta > upper):
        return - np.inf
    L, alpha = fit_gp(x_fit, y_fit, theta)
    length_scale, sigma = theta.flatten().tolist()
    f_held = predict_mean(x_fit, alpha, x_held, length_scale)
    ssr = np.sum((f_held-y_held)**2)
    return (-ssr / (2 * sigma**2 )) - x_held.size * np.log(2 * np.pi * sigma**2) / 2
