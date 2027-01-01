# Conceptual notes: ML vs. PCV posteriors

Full equations and book/paper locators are in [algorithms.md](algorithms.md).

## Marginal likelihood, evidence, and marginal posterior

Gaussian process regression with unknown hyperparameters $\theta = [\lambda, \sigma]$ is a two-level hierarchical model: the latent function values $f = [f(x_1), \dots, f(x_n)]^\top$ sit at level 1, and $\theta$ sits at level 2.

Integrating (marginalizing) $f$ out against the GP prior $p(f \mid x, \lambda) = \mathcal{N}(0, K_\lambda)$ gives:

$$p(y \mid x, \theta) = \int p(y \mid f, \sigma)\, p(f \mid x, \lambda)\, df = \mathcal{N}(y \mid 0,\; K_\lambda + \sigma^2 I).$$

This same integral plays two roles depending on the level:

- **Level 1 (inferring $f$ for fixed $\theta$):** it sits in the denominator of Bayes' rule and acts as the **evidence** (normalizing constant).
- **Level 2 (inferring $\theta$):** it moves into the numerator as a function of $\theta$ and acts as the **marginal likelihood** (a likelihood of $\theta$ after marginalizing out $f$), while $p(y \mid x) = \int p(y \mid x, \theta)\, p(\theta)\, d\theta$ becomes the level-2 evidence.

Applying Bayes' rule to $\theta$ with the flat prior $p(\theta)$ on $[\text{lower}, \text{upper}]$ yields:

$$p_{\text{ML}}(\theta \mid x, y) \propto p(y \mid x, \theta)\, p(\theta).$$

This is mathematically identical to the **marginal posterior** of $\theta$ obtained by integrating $f$ out of the joint posterior $p(f, \theta \mid x, y)$:

$$p(\theta \mid x, y) = \int p(f, \theta \mid x, y)\, df \propto p(\theta)\, p(y \mid x, \theta).$$

**Terminology for the report:** calling $p_{\text{ML}}(\theta \mid x, y)$ simply "the marginal posterior" would suggest a contrast between marginal and joint inference, whereas this paper contrasts two competing posteriors over $\theta$ built from different likelihoods (ML vs. PCV). Phrasing it as **"posterior under the marginal likelihood (ML posterior)"** vs. **"PCV posterior"** avoids the awkward three-noun stack while keeping the paper's `ML` and `PCV` labels clear.

## How ML and PCV differ beyond data splitting

Both methods share the same outer inference wrapper: multiply a likelihood of $\theta$ by the same uniform prior $p(\theta)$ on $[\text{lower}, \text{upper}]$, then extract the mode (MAP via simulated annealing) or mean (MMSE via Metropolis-Hastings). Beyond that wrapper, they differ in two substantive ways:

1. **Exact marginalization (ML) vs. plug-in residual pseudo-likelihood (PCV):**
   - **ML** integrates out the latent function $f$ over all $N$ training points. Its log-likelihood naturally combines a data-fit term ($-\frac{1}{2} y^\top \alpha$) with an analytical complexity penalty ($-\sum \log L_{ii}$, the log-determinant / Occam's razor term).
   - **PCV** does **not** use the true GP posterior predictive likelihood on the held-out points, which would be the correlated Gaussian $\mathcal{N}(y_{\text{held}} \mid \hat{f}_{\text{held}},\; \Sigma_{\text{GP}}(x_{\text{held}}) + \sigma^2 I)$. Instead, PCV drops the GP predictive covariance $\Sigma_{\text{GP}}$ completely, treats the fitted mean $\hat{f}_{\text{held}}$ as a fixed point prediction, and scores independent residuals with observation noise $\sigma^2$ alone:

     $$p_{\text{PCV}}(y_{\text{held}} \mid x_{\text{held}}, \mathcal{D}_{\text{fit}}, \theta) = \mathcal{N}(y_{\text{held}} \mid \hat{f}_{\text{held}},\; \sigma^2 I).$$

     This is a cross-validation pseudo-likelihood rather than the generative GP likelihood: it guards against overfitting empirically via out-of-sample residuals $S = \|\hat{f}_{\text{held}} - y_{\text{held}}\|^2$ rather than through the analytical $\log |K + \sigma^2 I|$ determinant.

2. **One global posterior (ML) vs. averaged per-fold estimates (PCV):**
   - **ML** conditions on all $N$ training points once to form a single posterior over $\theta$.
   - **PCV** splits the data into $K$ folds, runs a separate Bayesian update on each fold's pseudo-likelihood to obtain $\hat{\theta}^{(k)}$, and averages the resulting estimates $\hat{\theta}_{\text{PCV}} = \frac{1}{K} \sum_{k=1}^K \hat{\theta}^{(k)}$ rather than multiplying the fold likelihoods into one combined posterior.

## Objective vs. solver: how estimators come from the PCV posterior

There are three separate layers in Paper Section IV (steps 1 to 3, eqs. 8 to 12):

1. **The posterior surface (objective):** Assuming held-out residuals follow $y_i^{(2)} = \hat{f}(x_i^{(2)} \mid \mathcal{D}^{(1)}, \theta) + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ (eq. 9) gives the Gaussian log-likelihood in eq. 8 (same form as Gaussian NLL, with the corrected normalizer $-\frac{N_2}{2}\log(2\pi\sigma^2)$). Multiplying by the flat prior on $[\text{lower}, \text{upper}]$ defines the fold posterior $\log p_{\text{PCV}}^{(k)}(\theta)$, equal to the log-likelihood up to a constant inside the box and $-\infty$ outside.
2. **The estimator definition:** Because $\hat{f}(x^{(2)} \mid \mathcal{D}^{(1)}, \theta) = K_*(\lambda)^\top (K(\lambda) + \sigma^2 I)^{-1} y^{(1)}$ is nonlinear in both $\lambda$ and $\sigma$, neither estimator has a closed-form algebraic solution:
   - **PCV-MAP (eq. 11)** is the mode $\arg\max_\theta \log p_{\text{PCV}}^{(k)}(\theta)$ (equivalently minimizing the NLL inside the prior box).
   - **PCV-MMSE (eq. 12)** is the posterior mean $\int \theta\, p_{\text{PCV}}^{(k)}(\theta)\, d\theta$.
3. **The numerical solver:**
   - **Simulated annealing** searches for the mode (`PCV-MAP`).
   - **Metropolis-Hastings** draws samples from $p_{\text{PCV}}^{(k)}(\theta)$ without needing the normalizing constant and averages them after burn-in (`PCV-MMSE`).
   - Repeating across all $K$ folds and averaging $\frac{1}{K}\sum_{k=1}^K \hat{\theta}^{(k)}$ gives the final PCV estimate (eq. 10).

## Gradient-based optimization for PCV and ML

Both $\log p_{\text{ML}}(\theta)$ and $\log p_{\text{PCV}}(\theta)$ are smooth, differentiable functions of $\theta$:

- **ML-MAP** has a closed-form gradient using $A = K + \sigma^2 I$ and $\alpha = A^{-1} y$ (Book 1 eqs. 17.53 to 17.54, p. 579):

  $$\frac{\partial \log p_{\text{ML}}}{\partial \theta_j} = \frac{1}{2} \operatorname{tr}\!\left((\alpha \alpha^\top - A^{-1}) \frac{\partial A}{\partial \theta_j}\right).$$

- **PCV-MAP** is also differentiable via $\frac{\partial A^{-1}}{\partial \theta_j} = -A^{-1} \frac{\partial A}{\partial \theta_j} A^{-1}$ (or automatic differentiation): with $r = \hat{f}_{\text{held}} - y_{\text{held}}$,

  $$\frac{\partial \hat{f}_{\text{held}}}{\partial \theta_j} = \left(\frac{\partial K_*}{\partial \theta_j}\right)^\top \alpha - K_*^\top A^{-1} \left(\frac{\partial A}{\partial \theta_j}\right) \alpha,$$

  and the chain rule gives $\nabla_\theta \log p_{\text{PCV}}$ (accounting for $\sigma$ both inside $A$ and in the residual likelihood).

When tuning many hyperparameters (such as separate ARD length scales), gradient descent / L-BFGS scales MAP (with multi-start to handle local optima) and gradient-based MCMC (HMC / Langevin) scales MMSE, avoiding the curse of dimensionality of grid search and slow random-walk mixing. In Section V's 2D experiment, the paper uses simulated annealing for both `ML-MAP` and `PCV-MAP` to handle multimodality globally under the same optimizer, and Metropolis-Hastings for `ML-MMSE` and `PCV-MMSE` because gradient descent finds a mode rather than the posterior mean integral.

