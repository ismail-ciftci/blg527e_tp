# Algorithms and mathematical specifications

Sources referenced below:

- **Paper:** Martino, Laparra, Camps-Valls, "Probabilistic Cross-Validation Estimators for Gaussian Process Regression" (`Martino17eusipcoPCV.pdf`).
- **Book 1:** Murphy, "Probabilistic Machine Learning: An Introduction", online version of April 18, 2025 (`book1.pdf`; PDF page = printed page + 30).
- **Book 2:** Murphy, "Probabilistic Machine Learning: Advanced Topics", online version of December 10, 2025 (`book2.pdf`; PDF page = printed page + 34).

Throughout, $\theta = [\lambda, \sigma]$ denotes the RBF length scale $\lambda$ and the observation noise standard deviation $\sigma$ (never the variance). Prior bounds are a flat box $[\text{lower}, \text{upper}]$ on $(\lambda, \sigma)$.

---

## Observation model and synthetic dataset

**Sources:** Paper Section V, eq. 13; Book 1 eq. 2.120 (p. 59).

**Model:** Noisy observations of a noise-free target function on $[0, 20]$:

$$f(x) = \sin(0.2 \pi x), \qquad y_i = f(x_i) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2).$$

**Dataset generation (for sample size $N$ and noise standard deviation $\sigma$):**

1. Draw $2N$ inputs $x_1, \dots, x_{2N} \sim \text{Uniform}(0, 20)$.
2. Draw independent noise $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ and set $y_i = \sin(0.2 \pi x_i) + \varepsilon_i$.
3. Randomly permute the $2N$ pairs and split into $N$ training pairs $(x_{\text{train}}, y_{\text{train}})$ and $N$ noisy test pairs $(x_{\text{test}}, y_{\text{test}})$.

---

## Gaussian process regression

**Sources:** Paper Section II, eq. 2; Book 1 eq. 17.3 (p. 568), eqs. 17.37 to 17.38 (p. 576), eqs. 17.47 to 17.48 and "Numerical issues" (p. 577 to 578), triangular solves (p. 267); Book 2 Section 18.3.6 (p. 697).

**Kernel (unit signal variance):**

$$k(x_a, x_b; \lambda) = \exp\!\left(-\frac{(x_a - x_b)^2}{2 \lambda^2}\right).$$

**Cholesky fit and prediction (given training data $(x, y)$, hyperparameters $\theta = [\lambda, \sigma]$, and test inputs $x_*$):**

1. Build the $n \times n$ training kernel matrix $K_{ij} = k(x_i, x_j; \lambda)$ and the $n \times m$ cross-covariance matrix $(K_*)_{ij} = k(x_i, x_{*,j}; \lambda)$.
2. Compute the lower-triangular Cholesky factor $L$ such that $L L^\top = K + \sigma^2 I$.
3. Solve $L z = y$ by forward substitution, then $L^\top \alpha = z$ by backward substitution, giving $\alpha = (K + \sigma^2 I)^{-1} y$ without inverting $K + \sigma^2 I$.
4. Compute the posterior mean at $x_*$:

   $$\hat{f}(x_*) = K_*^\top \alpha.$$

5. Compute the posterior variance of the noise-free function at each point of $x_*$ by solving $L V = K_*$ for $V$:

   $$\sigma_{\text{GP}}^2(x_{*,j}) = 1 - \sum_{i=1}^n V_{ij}^2.$$

---

## Marginal likelihood posterior

**Sources:** Paper Section III, eqs. 3 to 5; Book 1 eq. 17.49 (p. 578), eq. 17.52 (p. 579), Figure 17.9 (p. 580); Book 2 Figure 18.16 (p. 719).

**Source discrepancy:** Paper eq. 3 omits the factor $1/2$ in the log marginal likelihood (squaring the posterior density). We use the standard Gaussian log marginal likelihood of Book 1 eq. 17.49 and eq. 17.52. See [marginal likelihood without the factor one half](#marginal-likelihood-without-the-factor-one-half).

**Log posterior evaluation (up to an additive constant):**

1. If $\lambda \notin [\text{lower}_0, \text{upper}_0]$ or $\sigma \notin [\text{lower}_1, \text{upper}_1]$, return $-\infty$ before fitting.
2. Otherwise compute $(L, \alpha)$ via Cholesky fit on all $n$ training points $(x, y)$ with $\theta = [\lambda, \sigma]$.
3. Return the log marginal likelihood (flat prior inside the box):

   $$\log p_{\text{ML}}(\theta \mid x, y) = -\frac{1}{2} y^\top \alpha - \sum_{i=1}^n \log L_{ii} - \frac{n}{2} \log(2 \pi).$$

---

## Probabilistic cross-validation posterior

**Sources:** Paper Section IV, steps 1 to 3 and eqs. 8 to 11; Book 1 eq. 11.5 (p. 372), eq. 4.106 (p. 126, contrast with standard cross-validation).

**Source discrepancy:** Paper eq. 8 prints $-(1/2) \log(\sigma^2)$ instead of $-(m/2) \log(\sigma^2)$ for $m$ held-out points. We use the correct $m$-point Gaussian likelihood normalizer; see [normalizer of the PCV likelihood](#normalizer-of-the-pcv-likelihood). Notice $\sigma$ enters twice: inside the GP fit and inside the held-out residual likelihood. The GP predictive variance is not used.

**Single-fold log posterior (fit set $(x_{\text{fit}}, y_{\text{fit}})$, held-out set $(x_{\text{held}}, y_{\text{held}})$ of size $m$):**

1. If $\theta$ is outside $[\text{lower}, \text{upper}]$, return $-\infty$ before fitting.
2. Fit $(L, \alpha)$ on $(x_{\text{fit}}, y_{\text{fit}})$ with $\theta = [\lambda, \sigma]$ and compute $\hat{f}_{\text{held}} = \text{predict\_mean}(x_{\text{fit}}, \alpha, x_{\text{held}}, \lambda)$.
3. Let $S = \sum_{j=1}^m (\hat{f}_{\text{held}, j} - y_{\text{held}, j})^2$. Return:

   $$\log p_{\text{PCV}}(\theta) = -\frac{S}{2 \sigma^2} - \frac{m}{2} \log(2 \pi \sigma^2).$$

**K-fold PCV estimator (Paper Section IV, steps 1 to 3 and eq. 10; $K = 2$ in Section V):**

1. Partition the $N$ training points at random into $K$ disjoint folds.
2. For each fold $k = 1, \dots, K$, take fold $k$ as the fit set and the remaining points as the held-out set, form $\log p_{\text{PCV}}^{(k)}(\theta)$, and compute an estimate $\hat{\theta}^{(k)}$ (MAP via simulated annealing or MMSE via Metropolis-Hastings).
3. Return the average across folds (contrast with standard cross-validation in Book 1 eq. 4.106, which averages errors rather than hyperparameters):

   $$\hat{\theta}_{\text{PCV}} = \frac{1}{K} \sum_{k=1}^K \hat{\theta}^{(k)}.$$

---

## Simulated annealing for MAP

**Sources:** Paper Section V, eqs. 6 and 11; Book 1 eq. 2.95 (p. 55) and Figure 2.12 (p. 54); Book 2 Section 12.9.1, eqs. 12.144 to 12.146 and Figures 12.21 to 12.23 (p. 540 to 542), Section 6.7.2 (p. 307).

**Relation to source:** Book 2 states simulated annealing for minimizing an energy $\mathcal{E}(x)$ with acceptance probability $\alpha_{t+1} = \exp(-(\mathcal{E}(x') - \mathcal{E}(x_t)) / T_t)$ (eq. 12.146, p. 541), Gaussian random-walk proposal $x' = x_t + \epsilon_{t+1}$ with diagonal covariance $\Sigma$ (p. 540), and exponential (geometric) cooling $T_{t+1} = \gamma T_t$ (p. 542). Setting $\mathcal{E}(\theta) = -\log p(\theta)$ gives maximization of $\log p(\theta)$ directly.

**Algorithm (inputs: $\log p$, start $\theta_0$, step widths $s = [s_\lambda, s_\sigma]$, steps $M$, temperatures $T_{\text{start}} > T_{\text{end}} > 0$):**

1. Set $\theta \leftarrow \theta_0$, $\ell \leftarrow \log p(\theta)$, $\theta_{\text{best}} \leftarrow \theta$, $\ell_{\text{best}} \leftarrow \ell$, $T \leftarrow T_{\text{start}}$, and $\gamma \leftarrow (T_{\text{end}} / T_{\text{start}})^{1 / (M - 1)}$. Record $\theta$ as step 0 of the path.
2. For $t = 1, \dots, M$:
   1. Propose $\theta' = \theta + s \odot z$, where $z \sim \mathcal{N}(0, I_2)$.
   2. Evaluate $\ell' = \log p(\theta')$. (Outside the prior box, $\ell' = -\infty$.)
   3. Draw $u \sim \text{Uniform}(0, 1)$. If $\ell' > \ell$ or $u < \exp((\ell' - \ell) / T)$, accept: set $\theta \leftarrow \theta'$ and $\ell \leftarrow \ell'$.
   4. If $\ell > \ell_{\text{best}}$, update $\theta_{\text{best}} \leftarrow \theta$ and $\ell_{\text{best}} \leftarrow \ell$.
   5. Record $\theta$ in the path and cool: $T \leftarrow \gamma T$.
3. Return the best point visited $\theta_{\text{best}}$ (not the final iterate) and the full path of length $M + 1$.

---

## Random-walk Metropolis-Hastings for MMSE

**Sources:** Paper Section V, eqs. 7 and 12; Book 1 "MCMC approximation" (p. 153 to 154); Book 2 Section 12.2, Algorithm 12.1 (p. 501), Section 12.2.3.2 eq. 12.15 and Figure 12.1 (p. 503), Section 12.6 (p. 524 to 532, burn-in and convergence diagnostics).

**Relation to source:** Book 2 Algorithm 12.1 accepts a proposal $x' \sim q(x' \mid x)$ with probability $A = \min\!\left(1, \frac{\tilde{p}(x') q(x \mid x')}{\tilde{p}(x) q(x' \mid x)}\right)$. With a symmetric Gaussian random-walk proposal $q(\theta' \mid \theta) = \mathcal{N}(\theta' \mid \theta, \text{diag}(s_\lambda^2, s_\sigma^2))$ (Book 2 eq. 12.15 generalized to diagonal covariance), the proposal ratio cancels. Because GP densities underflow, the acceptance test is computed in logarithms: $\log u < \log p(\theta') - \log p(\theta)$.

**Algorithm (inputs: $\log p$, start $\theta_0$, step widths $s = [s_\lambda, s_\sigma]$, steps $M$, burn-in $B$):**

1. Set $\theta \leftarrow \theta_0$ and $\ell \leftarrow \log p(\theta)$.
2. For $t = 1, \dots, M$:
   1. Propose $\theta' = \theta + s \odot z$, where $z \sim \mathcal{N}(0, I_2)$.
   2. Evaluate $\ell' = \log p(\theta')$. (Outside the prior box, $\ell' = -\infty$.)
   3. Draw $u \sim \text{Uniform}(0, 1)$. If $\log u < \ell' - \ell$, accept: set $\theta \leftarrow \theta'$ and $\ell \leftarrow \ell'$.
   4. Store $\theta$ as sample $t$ of the chain (repeating the previous state on rejection).
3. Return the full chain $\theta^{(1)}, \dots, \theta^{(M)}$. The MMSE estimate is the post-burn-in sample mean:

   $$\hat{\theta}_{\text{MMSE}} = \frac{1}{M - B} \sum_{t=B+1}^M \theta^{(t)}.$$

---

## Grid posterior reference

**Sources:** Book 1 "Grid approximation" (p. 152), log-sum-exp trick (p. 56); Book 2 Section 18.6.2, eq. 18.166 and Figure 18.17 (p. 720).

**Algorithm (inputs: $\log p$, evenly spaced grids $\lambda_1, \dots, \lambda_A$ and $\sigma_1, \dots, \sigma_B$):**

1. Evaluate $V_{ij} = \log p([\lambda_i, \sigma_j])$ for all $i, j$.
2. Set the grid mode $\hat{\theta}_{\text{mode}} = [\lambda_{i^*}, \sigma_{j^*}]$ where $(i^*, j^*) = \arg\max_{i,j} V_{ij}$ and $V_{\max} = V_{i^* j^*}$.
3. Compute normalized weights using the log-sum-exp shift to prevent underflow:

   $$w_{ij} = \frac{\exp(V_{ij} - V_{\max})}{\sum_{a,b} \exp(V_{ab} - V_{\max})}.$$

4. Compute the grid posterior mean $\hat{\theta}_{\text{mean}} = \left[\sum_{i,j} w_{ij} \lambda_i,\; \sum_{i,j} w_{ij} \sigma_j\right]$ and return $(\hat{\theta}_{\text{mode}}, \hat{\theta}_{\text{mean}}, V)$.

---

## Trial protocol and evaluation metrics

**Sources:** Paper Section V and Figures 1 to 4; Book 1 eq. 3.64 (p. 90, SNR), eq. 4.105 (p. 125, refit on all training data), standard error (p. 126), eq. 11.50 (p. 381, test MSE), Figure 17.8 (p. 578), Figure 17.9(a) (p. 580); Book 2 Figures 18.15 to 18.16 (p. 718 to 719).

**Single trial (for setting $(N, \sigma)$ and seed):**

1. Generate $N$ training pairs and $N$ noisy test pairs using a dedicated RNG stream.
2. For each of the four methods `(objective, estimator)` in `{ML, PCV} x {MAP, MMSE}`, estimate $\hat{\theta} = [\hat{\lambda}, \hat{\sigma}]$ from the training set only, using its own spawned RNG stream so changes to one method do not perturb another.
3. Refit the GP on the entire training set with $\hat{\theta}$ (Book 1 eq. 4.105).
4. Evaluate two error metrics:
   - **Distance to the true function** (Paper Figures 1 and 3; trapezoid rule on an evenly spaced grid over $[0, 20]$):

     $$D(\hat{f}, f) = \frac{1}{20} \int_0^{20} \left(\hat{f}(x) - f(x)\right)^2 dx.$$

   - **Test prediction MSE** (Paper Figures 2 and 4; against noisy test outputs $y_{\text{test}}$):

     $$\text{MSE} = \frac{1}{N} \sum_{i=1}^N \left(\hat{f}(x_{\text{test}, i}) - y_{\text{test}, i}\right)^2.$$

**Sweep and figure summaries:**

- Repeat for 500 trials per $(N, \sigma)$ case: `SNR_CASES` ($N = 50$, eleven noise levels from 2.0 to 0.02) and `SIZE_CASES` ($\sigma = 0.05$, eight sizes from 25 to 250).
- Signal-to-noise ratio (Book 1 eq. 3.64, mean power of $\sin(0.2 \pi x)$ is $1/2$):

  $$\text{SNR} = \frac{0.5}{\sigma^2}.$$

- Plot log-log curves of mean (with standard error $s / \sqrt{R}$ over $R$ trials) and median across trials for each method.

---

## Modeling and numerical notes

- A flat prior on the logarithms of `lambda` and `sigma` is not flat on the parameters themselves, so posterior means differ; we use a flat prior on `(lambda, sigma)` as in the paper.
- GP likelihoods underflow in raw density space, so Metropolis-Hastings and simulated annealing must compare log densities.
- The paper averages the hyperparameters `theta` (MMSE) and predicts once on the full training set, rather than averaging GP predictions over posterior samples.
- Book 1 Figure 17.9 (p. 580) and Book 2 Figure 18.16 (p. 719) plot the marginal likelihood over length scale and noise with unit signal variance (the paper's parameterization) and show two local optima. Neither book covers PCV; it comes strictly from Section IV of the paper.

---

## Problems in the paper's equations

### Marginal likelihood without the factor one half

Eq. 3 is twice the Gaussian log-likelihood of Book 1 eq. 17.52, up to a constant. The mode does not move. The posterior is squared, so its mean can.

### Normalizer of the PCV likelihood

For N2 independent residuals the term in `sigma` is `-(N2/2) log(sigma^2)`. Eq. 8 prints `-(1/2) log(sigma^2)`, and the K-fold version prints `-log(sigma^2)`. For fixed residuals, eq. 8 makes the estimated noise variance N2 times too large.

The effect is large. In the [accuracy check](#accuracy-check) at N = 50 and `sigma` = 0.05, the printed eq. 8 gave a mean `sigma` estimate of 0.34 for MAP and 1.07 for MMSE, against 0.058 and 0.063 with the correct normalizer. Its MMSE estimate is also set mostly by the upper prior bounds. The printed form gave errors far above the paper's plotted PCV results, and no tested [prior box](#prior-bounds) makes it match them, so the authors' code most likely used the correct one.

### Fold direction

The paper trains on one fold and predicts all the others. Standard K-fold, as in Book 1 eq. 4.106, trains on all the others and predicts one. With the paper's K = 2 the two are the same.

### PCV-MAP and standard cross-validation

The paper says that PCV-MAP with a flat prior is the standard cross-validation solution. That holds when `sigma` is fixed. Here `sigma` is estimated too, and it appears both in the fit and in the likelihood, so minimizing the squared error gives different hyperparameters. PCV also averages one estimate per fold, while standard cross-validation minimizes the error summed over folds.

---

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

---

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

---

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
