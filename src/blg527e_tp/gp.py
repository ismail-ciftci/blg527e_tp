"""GP regression with an RBF kernel, and the two log posteriors of theta that the paper compares.

theta = [lambda, sigma]: the kernel length scale and the noise standard deviation (not the variance).
Book pages are the printed ones; the page in book1.pdf is 30 higher.
"""

import numpy as np


def rbf_kernel(x_a: np.ndarray, x_b: np.ndarray, length_scale: float) -> np.ndarray:
    """Covariance exp(-(a - b)^2 / (2 lambda^2)) for every pair of points; shape (n, m).

    x_a and x_b have shapes (n,) and (m,). The signal variance is 1, and the noise is not added here.

    Paper: eq. 2. Book: eq. 17.3, p. 568.
    """
    return np.exp(-((x_a[:, np.newaxis] - x_b[np.newaxis, :])**2)/(2*length_scale**2))

def _forward_substitution(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = b.shape[0]
    x = np.zeros(b.shape)

    for i in range(0, n):
        x[i] = (b[i] - A[i, :i] @ x[:i]) / A[i, i]

    return x

def fit_gp(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return L and alpha, where L L^T = K + sigma^2 I and alpha = (K + sigma^2 I)^-1 y.

    Get L from a Cholesky decomposition and alpha from two triangular solves; do not invert the matrix.
    sigma is a standard deviation, so square it.

    Paper: Section II. Book: "Numerical issues", p. 577 to 578; triangular solves, p. 267.
    """
    length_scale, sigma = theta.flatten().tolist()
    K = rbf_kernel(x, x, length_scale)
    L = np.linalg.cholesky(K + np.eye(y.size)*sigma**2)
    alpha = _forward_substitution(L.T[::-1, ::-1], _forward_substitution(L, y)[::-1])[::-1]

    return L, alpha


def predict_mean(x_train: np.ndarray, alpha: np.ndarray, x_new: np.ndarray, length_scale: float) -> np.ndarray:
    """Posterior mean k_*^T alpha at new inputs; shape (m,). The paper calls this f-hat.

    Paper: mu_GP in Section II. Book: eq. 17.38, p. 576; eq. 17.47, p. 578.
    """
    return rbf_kernel(x_train, x_new, length_scale).T @ alpha



def predict_variance(x_train: np.ndarray, L: np.ndarray, x_new: np.ndarray, length_scale: float) -> np.ndarray:
    """Posterior variance of the noise-free function, 1 - v^T v with v = L^-1 k_*; shape (m,).

    Used only for uncertainty bands in plots.

    Paper: sigma^2_GP in Section II. Book: eq. 17.37, p. 576; eq. 17.48, p. 578.
    """
    v = _forward_substitution(L, rbf_kernel(x_train, x_new, length_scale))
    return 1 - np.sum(v**2, axis=0)


def ml_log_posterior(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Log posterior of theta from the marginal likelihood, up to a constant.

    Return minus infinity if theta is outside the box [lower, upper], before fitting anything. Inside
    it the prior is flat, so the value is the log marginal likelihood:

        -1/2 y^T alpha - sum(log L_nn) - n/2 log(2 pi)

    The paper's eq. 3 lacks the factor one half; use the form above.

    Paper: eq. 3 to 5. Book: eq. 17.49, p. 578; eq. 17.52, p. 579.
    Check with: scipy.stats.multivariate_normal.logpdf, and the surface in gpr_demo_marglik.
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
    """Log posterior of theta from probabilistic cross-validation, for one fold, up to a constant.

    Return minus infinity if theta is outside the box [lower, upper], before fitting anything.
    Otherwise fit the GP on (x_fit, y_fit), predict the mean at the m points x_held, and with S the
    sum of squared residuals return

        -S / (2 sigma^2) - m/2 log(2 pi sigma^2)

    The paper's eq. 8 prints a wrong sigma term; use the form above. sigma acts twice, in the GP fit
    and in this formula. The GP predictive variance is not used.

    Paper: Section IV, eq. 8, 9 and 11. Book: eq. 11.5, p. 372 (the same Gaussian likelihood).
    Check with: the sum of scipy.stats.norm.logpdf over the held-out points.
    """
    if np.any(theta < lower) or np.any(theta > upper):
        return - np.inf
    L, alpha = fit_gp(x_fit, y_fit, theta)
    length_scale, sigma = theta.flatten().tolist()
    f_held = predict_mean(x_fit, alpha, x_held, length_scale)
    ssr = np.sum((f_held-y_held)**2)
    return (-ssr / (2 * sigma**2 )) - x_held.size * np.log(2 * np.pi * sigma**2) / 2
