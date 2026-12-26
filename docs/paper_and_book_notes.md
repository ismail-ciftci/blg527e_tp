# Probabilistic cross-validation: paper and book notes

Paper: Martino, Laparra, Camps-Valls, "Probabilistic Cross-Validation Estimators for Gaussian Process Regression" (`Martino17eusipcoPCV.pdf`).
Book: Murphy, "Probabilistic Machine Learning: An Introduction", online version of April 18, 2025 (`book1.pdf`). Pages are the printed ones; the PDF page is the printed page plus 30.

ML is the marginal likelihood and PCV is probabilistic cross-validation. MAP is the posterior mode and MMSE is the posterior mean. `lambda` is the kernel length scale, `sigma` is the noise standard deviation, and `theta = [lambda, sigma]`.

## Equations in the book

| Paper | Book | Printed page |
|---|---|---|
| Observation model, eq. 1 | Noisy observations, eq. 17.31 to 17.32 | 575 to 576 |
| Kernel, eq. 2 | Squared exponential kernel, eq. 17.3 (identical) | 568 |
| GP posterior mean and variance | eq. 17.37 to 17.38; from Gaussian conditioning, eq. 3.28 | 576; 84 |
| Stable computation of both | Numerical issues, eq. 17.47 to 17.49; Cholesky; triangular solves | 577 to 578; 266; 267 |
| Marginal likelihood, eq. 3 | Empirical Bayes, eq. 17.51 to 17.52; gradients, eq. 17.53 to 17.54 | 579 |
| Posterior with a flat prior, eq. 4 to 5 | Bayes rule, eq. 4.107; noninformative priors | 129; 144 to 145 |
| MAP, eq. 6 and 11 | eq. 4.92; for hyperparameters, the empirical priors table | 121; 145 |
| MMSE, eq. 7 and 12 | Posterior mean minimizes squared error, eq. 5.34 | 176 |
| Gaussian likelihood of residuals, eq. 8 | eq. 11.5, same form for linear regression | 372 |
| K-fold splitting | Cross-validation, eq. 4.106 | 125 to 126 |
| Link between cross-validation and ML | eq. 5.52 to 5.55 | 184 to 185 |
| Sampling hyperparameters | Bayesian inference for GP kernels; MCMC (overview only) | 580; 153 |
| Signal-to-noise ratio | eq. 3.64 | 90 |
| Median and robust estimators | L1 and Huber loss; robust linear regression | 176 to 177; 402 to 404 |

Figure 17.9 (p. 580) plots the marginal likelihood over length scale and noise with the signal level fixed at 1, which is the paper's parameterization. It shows two local optima.

The book does not cover PCV, and it does not give the Metropolis-Hastings or simulated annealing algorithms.

## Notebooks from the book's repository

The files are in `book_notebooks/`. Their code was read, not run.

| Notebook | Useful for checking |
|---|---|
| `gpr_demo_marglik` | The marginal likelihood surface over `lambda` and `sigma`, with its two optima (Figure 17.9) |
| `gpr_demo_noise_free` | GP posterior on sine data, noise-free and noisy |
| `gpr_demo_change_hparams` | How the fit changes with the hyperparameters |
| `cholesky_demo` | Sampling a multivariate Gaussian through Cholesky |
| `mcmc_gmm_demo` | Metropolis-Hastings written out, and the effect of proposal width |
| `simulated_annealing_2d_demo` | Annealing in two dimensions with geometric cooling |
| `krr_vs_gpr` | Cross-validation against marginal likelihood on a noisy sine, with a periodic kernel |
| `gp_kernel_opt` | Optimizing against sampling GP hyperparameters |

Traps when comparing with them:

- `gpr_demo_marglik` and `gp_kernel_opt` import `jax.config` in a way that recent JAX versions no longer support.
- The GP notebooks use `tinygp`, which hides the matrix algebra. Its `diag` argument is a variance, so it takes `sigma` squared.
- `gpr_demo_marglik` works with the logarithms of `lambda` and `sigma`. A flat prior on the logarithm is not flat on the parameter, so posterior means differ.
- `mcmc_gmm_demo` divides densities. With GP likelihoods this underflows, so the ratio has to be taken in logarithms.
- `simulated_annealing_2d_demo` rounds positions to integers and starts from an integer grid; `theta` is continuous.
- `gp_kernel_opt` averages predictions over samples. The paper averages the hyperparameters and predicts once.

## Problems in the paper's equations

### Marginal likelihood without the factor one half

Eq. 3 is twice the Gaussian log-likelihood of the book's eq. 17.52, up to a constant. The mode does not move. The posterior is squared, so its mean can.

### Normalizer of the PCV likelihood

For N2 independent residuals the term in `sigma` is `-(N2/2) log(sigma^2)`. Eq. 8 prints `-(1/2) log(sigma^2)`, and the K-fold version prints `-log(sigma^2)`. For fixed residuals, eq. 8 makes the estimated noise variance N2 times too large.

The effect is large. In the [accuracy check](#accuracy-check) at N = 50 and `sigma` = 0.05, the printed eq. 8 gave a mean `sigma` estimate of 0.34 for MAP and 1.07 for MMSE, against 0.058 and 0.063 with the correct normalizer. Its MMSE estimate is also set mostly by the upper prior bounds. The printed form gave errors far above the paper's plotted PCV results, and no tested [prior box](#prior-bounds) makes it match them, so the authors' code most likely used the correct one.

### Fold direction

The paper trains on one fold and predicts all the others. Standard K-fold, as in the book, trains on all the others and predicts one. With the paper's K = 2 the two are the same.

### PCV-MAP and standard cross-validation

The paper says that PCV-MAP with a flat prior is the standard cross-validation solution. That holds when `sigma` is fixed. Here `sigma` is estimated too, and it appears both in the fit and in the likelihood, so minimizing the squared error gives different hyperparameters. PCV also averages one estimate per fold, while standard cross-validation minimizes the error summed over folds.

## Settings recovered from the figures

These are readings of the plots, not statements in the paper. The figures are vector graphics, so the plotted values were read from the PDF's drawing commands; all 151 are in `evidence/prior_bounds/figure_values.csv`.

- **SNR:** `0.5 / sigma^2`, the mean power of the sine over the noise variance. It places every plotted point within 0.4 percent of a round noise level.
- **Noise levels, Figures 1 and 2:** 2, 1, 0.8, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02.
- **Sample sizes, Figures 3 and 4:** 25, 30, 40, 50, 75, 100, 150, 250.
- **Distance D:** the plotted values are the mean squared difference over [0, 20], that is the printed integral divided by 20. The plotted prediction MSE is close to the plotted D plus `sigma^2`, which holds only for the mean.

## Settings the paper does not give

- The prior bounds for `lambda` and `sigma`; [inferred below](#prior-bounds).
- The annealing schedule, proposal, starting point and number of iterations.
- The Metropolis-Hastings proposal, starting point, chain length and burn-in.
- The data used for the final prediction after `theta` is estimated: one fold or the whole training set.

## Prior bounds

The bounds are inferred from Figure 1. At low SNR the posterior is wide, so the MMSE estimate depends on where the prior box ends, and the plotted errors carry a trace of the box.

**Method.** For 672 candidate boxes, the exact MMSE estimate was computed on a grid for 300 simulated datasets at each noise level. The resulting D was compared with the paper's ML-MMSE and PCV-MMSE curves at `sigma` of 0.5 and above, ten values in all. The misfit is the typical relative error: 0.05 means about 5 percent. Scripts and outputs are in `evidence/prior_bounds/`.

**Result.** The most probable box is `lambda` in [2, 12].

| `lambda` lower bound | Best upper bound | Misfit |
|---|---|---|
| 0.02 | 16 | 0.071 |
| 1 | 15 | 0.054 |
| 1.5 | 14 | 0.046 |
| 2 | 12 | 0.042 |
| 2.5 | 10 | 0.063 |
| 3 | 7 | 0.123 |

- **Upper bound of `lambda`:** well determined. With a lower bound of 2, moving it from 12 to 7 or 20 raises the misfit from 0.042 to 0.23 or 0.24.
- **Lower bound of `lambda`:** weakly determined, and it trades off against the upper one. Resampling the simulated datasets picked 2 in 88 percent of draws, but this counts only the simulation noise, not errors in the paper's own sampling.
- **Upper bound of `sigma`:** any value from 2.5 up fits equally well. 5 is used.
- **Lower bound of `sigma`:** the figures do not determine it. 0.002 is used, a tenth of the smallest noise level.

At [2, 12] the simulated PCV-MMSE values for `sigma` of 2, 1, 0.8, 0.7 and 0.5 are 0.520, 0.280, 0.164, 0.119 and 0.046. The paper's are 0.525, 0.267, 0.170, 0.111 and 0.043.

**Independent check.** The MAP curves were not used to choose the box. At `sigma` of 0.7 and above they agree with the simulation to about 10 percent on average, both for [2, 12] and for [1, 15], so they do not separate the two.

**Limits.**

- The inference assumes that the paper's sampling was accurate at low SNR.
- At `sigma` of 0.2 and 0.3 the paper's errors are 10 to 25 percent below the simulated ones for most methods. The tested boxes do not explain this.
- Bounds do not explain the paper's ranking at high SNR. With `lambda` in [0.02, 15], [1, 15] or [2, 12], the four estimators stay nearly tied there.

## Accuracy check

The four estimators were computed without annealing or sampling, by evaluating each posterior on a 90 by 90 grid with `lambda` in [0.05, 10] and `sigma` in [0.005, 2]. The PCV normalizer was the correct one, ML had its factor one half, and the final prediction used the whole training set. Values are the mean D over 300 runs at N = 50. The paper's values are those of Figure 1.

| `sigma` | Source | ML-MAP | ML-MMSE | PCV-MAP | PCV-MMSE |
|---|---|---|---|---|---|
| 0.02 | Paper | 0.0036 | 0.0018 | 0.0012 | 0.0008 |
| 0.02 | Grid | 0.00017 | 0.00017 | 0.00016 | 0.00015 |
| 0.05 | Paper | 0.0039 | 0.0021 | 0.0016 | 0.0012 |
| 0.05 | Grid | 0.00084 | 0.00084 | 0.00087 | 0.00085 |
| 0.5 | Paper | 0.042 | 0.040 | 0.045 | 0.043 |
| 0.5 | Grid | 0.049 | 0.046 | 0.055 | 0.048 |

At high SNR the four estimators are nearly tied and more accurate than in the paper, whose ML-MAP error stops falling as the noise shrinks. A likely explanation, not yet tested, is that the paper's gap comes from how well its annealing and sampling converged, rather than from the PCV objective. The [prior bounds](#prior-bounds) were tested and do not produce it.

Other observations from the same check:

- A few runs dominate the averages: at `sigma` = 0.05 one set of 100 runs gave a mean ML-MAP D of 0.0013, and another of 300 runs gave 0.0008. The medians were 0.0007 and 0.0006.
- At low SNR the MMSE estimates depend on the prior bounds. At `sigma` = 1, raising the bounds from (10, 2) to (40, 5) moved the mean ML-MMSE `lambda` from 2.5 to 6.1.
- With 50 evenly spaced inputs and `sigma` = 1e-8, the Cholesky decomposition failed for `lambda` of 3 and 10.
