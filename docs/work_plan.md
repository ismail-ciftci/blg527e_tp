# Work plan: reproducing probabilistic cross-validation

The project compares four ways to choose the hyperparameters `theta = [lambda, sigma]` of a Gaussian process (GP): maximizing (MAP) or averaging over (MMSE) a posterior built from either the marginal likelihood (ML) or probabilistic cross-validation (PCV). The equations, the errors in the paper and the settings it leaves out are in the [paper and book notes](paper_and_book_notes.md).

## Shared contract

The work divides at one interface. The GP side provides a **log posterior**; the inference side takes one. Neither needs the other's code to be finished.

- **Hyperparameters:** a float array of shape `(2,)`, in the order `[lambda, sigma]`. `sigma` is a standard deviation everywhere, never a variance.
- **Log posterior:** a function from `theta` to one float, up to a constant. It returns minus infinity outside the prior bounds. `ml_log_posterior` and `pcv_log_posterior` also take the data and the bounds, so pass them to the inference functions through a `lambda`.
- **Inputs and outputs:** `x` and `y` have shape `(n,)`.
- **Randomness:** every function that draws random numbers takes a `numpy` generator or a seed. Nothing uses the global seed.
- **Simple code:** plain functions, arrays and tuples. No classes, no custom errors, no default arguments.

## Work packages

Paths are inside `src/blg527e_tp/`. Size is relative effort: S, M or L.

| Package | File | Needs | Size | Owner |
|---|---|---|---|---|
| [GP model](#gp-model) | `gp.py` | contract | M | You |
| [Inference](#inference) | `inference.py` | contract | L | Friend |
| [Data](#data) | `data.py` | contract | S | Friend |
| [Experiment](#experiment) | `experiment.py` | all above | M | You |
| [Figures and notebooks](#figures-and-notebooks) | `plotting.py`, `notebooks/` | saved results | M | Friend |

The signatures and docstrings are in place; each function raises `NotImplementedError` until it is written.

One person owns the GP mathematics and the other owns the algorithms and the evaluation. Each reviews the other's packages, since both have to explain the whole method in the video.

### GP model

| Function | Takes | Returns |
|---|---|---|
| `rbf_kernel` | two input sets, `lambda` | covariance matrix |
| `fit_gp` | `x`, `y`, `theta` | Cholesky factor `L` and weights `alpha` |
| `predict_mean` | training inputs, `alpha`, new inputs, `lambda` | posterior mean |
| `predict_variance` | training inputs, `L`, new inputs, `lambda` | posterior variance of the noise-free function |
| `ml_log_posterior` | `theta`, training data, bounds | one float |
| `pcv_log_posterior` | `theta`, fitting fold, held-out points, bounds | one float, for one fold |

Done when:

- `ml_log_posterior` equals the log density of a multivariate normal from `scipy` on random small cases.
- With tiny noise the mean passes through the training points; far from the data it returns to 0 and the variance to 1.
- The marginal likelihood surface for the 7 points in `gpr_demo_marglik` has optima near (1, 0.2) and (10, 0.8).
- `pcv_log_posterior` equals a sum of independent normal log densities from `scipy`, evaluated at the GP mean.
- Both log posteriors return minus infinity just outside each bound.

Watch for: inverting the matrix instead of solving with the Cholesky factor. `sigma` enters PCV twice, in the GP fit and in the likelihood; the GP predictive variance does not enter it at all.

### Inference

| Function | Takes | Returns |
|---|---|---|
| `simulated_annealing` | log posterior, start, step widths, number of steps, first and last temperature, generator | best point visited, path |
| `metropolis_hastings` | log posterior, start, step widths, number of steps, generator | the whole chain |
| `grid_posterior` | log posterior, grid of `lambda`, grid of `sigma` | mode, mean and grid values |

This package can be built and tested entirely on made-up log posteriors, such as a 2D Gaussian, a Gaussian cut off by a box, and a surface with two peaks. `grid_posterior` is the reference that the two random methods are judged against. With two parameters it is cheap.

Done when:

- Metropolis-Hastings recovers the mean and covariance of a known Gaussian within Monte Carlo error.
- Annealing finds the higher of two peaks from several starting points.
- Both agree with `grid_posterior` on the same log posterior.
- The same seed gives the same result.

Watch for: comparing densities instead of log densities, dropping the repeated sample when a proposal is rejected, returning the last annealing point instead of the best one, and one step width for two parameters of different scale. If steps are taken in logarithms, the acceptance ratio needs a correction term.

### Data

| Function | Takes | Returns |
|---|---|---|
| `sine_function` | `x` | noise-free `sin(0.2 pi x)` |
| `generate_dataset` | N, `sigma`, generator | N training and N test pairs, `x` uniform on [0, 20] |
| `function_distance` | predicted and true function values on the same even grid | mean squared difference |

Done when:

- The sample noise variance and signal power match `sigma^2` and 0.5 on a large sample.
- `function_distance` matches a case integrated by hand.
- Predicting with the true function gives an MSE near `sigma^2`.

Watch for: the MSE compares with noisy outputs and the distance with the noise-free function. That is intended, and it is why the MSE levels off at `sigma^2`.

### Experiment

| Function | Takes | Returns |
|---|---|---|
| `estimate_theta` | training data, ML or PCV, MAP or MMSE, bounds, number of steps, generator | `theta` |
| `run_trial` | N, `sigma`, seed, bounds, number of steps | one row per method |
| `run_sweep` | list of (N, `sigma`), number of trials, bounds, number of steps, output folder, workers | writes one CSV file per (N, `sigma`) |

A **trial** is one dataset with all four methods applied to it, so the methods are compared on the same data. The remaining settings are constants at the top of `experiment.py`.

Done when:

- The four methods agree with `grid_posterior` within a stated tolerance on a few datasets.
- The folds are disjoint and cover all points, including when N is odd.
- An interrupted sweep, once restarted, gives the same files as an uninterrupted one.

Watch for: PCV averages `theta` over the folds, then the final GP is refitted on the whole training set. Sharing one random stream between methods makes one method's settings change another's results.

### Figures and notebooks

`plotting.py` turns the saved CSV files into the paper's four log-log plots (`plot_metric`) and draws posterior surfaces and GP fits (`plot_log_posterior`, `plot_gp_fit`). The notebooks call the library and hold no algorithm code of their own.

| Notebook | Content |
|---|---|
| `gp_and_objectives` | GP fits on the sine, and the ML and PCV surfaces side by side |
| `inference_checks` | Annealing paths and Metropolis-Hastings chains drawn over those surfaces, against the grid answer |
| `snr_experiment` | Figures 1 and 2: N = 50, eleven noise levels |
| `sample_size_experiment` | Figures 3 and 4: `sigma` = 0.05, eight values of N |
| `deviations` | Prior bounds, annealing and sampling length |

Done when each figure can be rebuilt from the saved CSV files without rerunning the experiment, and shows uncertainty over the runs.

Watch for: a mean over runs can be set by a few bad fits, so show the median next to it.

## Order and gates

Dates are proposals, counting back from the January 10, 2027 deadline.

| Stage | By | Continue only if |
|---|---|---|
| Agree on the contract and the [decisions](#decisions) | Dec 27 | Both can write a function that fits the contract |
| GP model, inference and data, in parallel | Jan 1 | Every "Done when" check passes |
| Join them in the experiment; pilot of 20 trials per setting | Jan 3 | Random methods match the grid answer; the time of a full run is known |
| Full run of 500 trials per setting | Jan 5 | Every setting has its CSV file; figures rebuilt from them |
| Report and video | Jan 9 | Each deviation from the paper is justified |

A full run is 19 settings with 500 trials each. Every trial needs 6 chains: ML needs one annealing and one sampling chain, and PCV needs the same for each of two folds. That is 57,000 chains, so the pilot decides the number of iterations. The time per step grows quickly with N, and N = 250 will take the largest share.

## Main risk

The paper's ranking may not reappear. In the [accuracy check](paper_and_book_notes.md#accuracy-check), accurately computed estimators were nearly tied at high SNR, where the paper shows PCV clearly ahead. The tested [prior bounds](paper_and_book_notes.md#prior-bounds) do not recreate the gap; the `deviations` notebook tests whether short annealing and sampling do. Either outcome is a result for the report. Settings should be fixed before looking at the ranking, not tuned until it matches.

## Decisions

| Question | Decision | Why it matters |
|---|---|---|
| PCV normalizer | Correct form only; the effect of eq. 8 is [already measured](paper_and_book_notes.md#normalizer-of-the-pcv-likelihood) | Changes PCV results strongly |
| Factor one half in ML | Include it | Changes ML-MMSE slightly |
| Prior bounds | `lambda` in [2, 12], `sigma` in [0.002, 5], the most probable range [inferred from the paper's figures](paper_and_book_notes.md#prior-bounds); [1, 15] and [0.02, 16] for `lambda` as comparisons | Sets the MMSE estimates at low SNR |
| Sampling scale | Flat prior on `lambda` and `sigma`, as in the paper | A flat prior on logarithms is a different model |
| Distance D | Report the mean form | Matches the plotted values |
| Annealing and sampling settings | To be chosen in the pilot, the same for ML and PCV | The paper requires equal settings but does not give them |
