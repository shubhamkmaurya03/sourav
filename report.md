---
title: "Assignment 4 — Bayesian Models & Data Analysis: Solutions"
---

# Part 1: Estimating the posterior distribution — visual word recognition

## Model summary

Recognition time $rt_i$ is modeled as a two-component mixture:

$$rt_i \sim \theta \cdot \text{Lognormal}(\alpha + \beta \cdot \text{frequency}_i,\ \sigma) + (1-\theta)\cdot\text{Lognormal}(\gamma,\ \sigma)$$

with $\alpha = 6$, $\sigma = 0.4$ fixed, and priors $\beta \sim N(0, 0.5)$, $\gamma \sim N(5, 0.5)$, $\theta \sim \text{Beta}(70,30)$.

## Exercise 1.1 — Importance sampling

200,000 candidate values were drawn from diffuse proposal densities ($\beta \sim N(0,1)$, $\gamma \sim N(5,1)$, $\theta \sim \text{Uniform}(0.01,0.99)$), reweighted by likelihood × prior / proposal, and 100,000 samples resampled proportional to weight.

| Parameter | Posterior mean | Posterior SD |
|---|---|---|
| β | 0.323 | 0.149 |
| γ | 5.220 | 0.240 |
| θ | 0.712 | 0.043 |

Effective sample size ≈ 1,900 out of 200,000 draws — the weights are reasonably well-behaved (not dominated by one or two extreme draws), so the importance-sampling approximation is trustworthy.

## Exercise 1.2 — Markov chain Monte Carlo

A random-walk Metropolis sampler (20,000 iterations, 5,000 burn-in, acceptance rate ≈ 0.63) targeting the same posterior gives:

| Parameter | Posterior mean | Posterior SD |
|---|---|---|
| β | 0.320 | 0.148 |
| γ | 5.203 | 0.226 |
| θ | 0.713 | 0.043 |

These estimates agree closely with the importance-sampling results, which is a good cross-check that both samplers have converged to the same posterior.

## Exercise 1.3 — Comparing the β posterior: IS vs. MCMC

![Posterior of beta: Importance Sampling vs MCMC](beta_comparison.png)

The two independently-computed posteriors for β overlap almost perfectly, both centered around **+0.32** and excluding zero.

## Exercise 1.4 — Does the data support the lexical-access hypothesis?

The lexical-access hypothesis predicts **β < 0** (higher frequency → smaller location parameter → *faster*, i.e. shorter, recognition times).

Both samplers instead place essentially all posterior mass on **positive** values of β (P(β > 0 | data) ≈ 0.98–0.99, posterior mean ≈ +0.32). This is the *opposite* sign to the prediction of the hypothesis. This matches the raw data as well: mean RT for low-frequency words is ≈ 384 ms vs. ≈ 496 ms for high-frequency words, i.e. high-frequency words were *slower*, not faster, in this particular sample.

**Conclusion: the data do not support the lexical-access hypothesis.** Under this model, high-frequency words in this dataset were recognized, if anything, more slowly than low-frequency words — the reverse of what the hypothesis predicts. (As the assignment notes, a rigorous hypothesis *test* would additionally require comparing this model against a competing model, e.g. one without the frequency effect, via a Bayes factor or similar model-comparison method — a parameter estimate alone establishes what the data imply about β under this model, not evidence for/against the hypothesis in a formal testing sense.)

## Exercise 1.5 — Interpreting θ

θ is the probability that the participant was genuinely engaged in the lexical-decision task (rather than responding by random guessing) on any given trial. The posterior for θ is concentrated around **0.71**, very close to the prior mean of the Beta(70,30) prior (0.70) — with only n = 20 trials, the data carry limited information, so the posterior barely moves from the prior. The estimate suggests the participant was on-task on roughly 70% of trials, and effectively guessing (producing a generic, frequency-independent response time drawn from Lognormal(γ, σ)) on the remaining ~30%. This indicates a reasonably, but not perfectly, attentive participant.

\newpage

# Part 2: Hamiltonian Monte Carlo

Data: `y <- rnorm(500, mean = 800, sd = 10)` (true_mu = 800, true_var = 100).

Model: $y_i \sim N(\mu,\sigma^2)$, $\mu \sim N(1000,100)$, $\sigma \sim N(10,2)$.

## Exercise 2.1 — Baseline run (nsamp = 6000, nburn = 2000, step = 0.02, L = 12)

| Parameter | Posterior mean | Posterior SD | True value |
|---|---|---|---|
| μ | 800.01 | 0.45 | 800 |
| σ | 9.96 | 0.31 | 10 |

The sampler recovers both true parameters very accurately and precisely.

## Exercise 2.2 — Sensitivity to total number of samples

![Posterior of mu for nsamp = 100, 1000, 6000](hmc_nsamp_comparison.png)

| nsamp | nburn | mean(μ) | sd(μ) |
|---|---|---|---|
| 100 | 33 | 969.9 | 6.67 |
| 1000 | 333 | 813.3 | 24.0 |
| 6000 | 2000 | 800.1 | 0.45 |

With very few total samples (100), the chain has not had time to move away from its distant starting value (initial_q = 1000) and explore the true posterior — the resulting estimate is far from the truth. As nsamp grows to 1000 and then 6000, the estimated posterior progressively converges to the correct location (μ ≈ 800) and its spread shrinks/stabilizes, because there are more post-burn-in draws to approximate the posterior and more of the initial transient is discarded as burn-in.

## Exercise 2.3 — Sensitivity to step size

![Posterior of mu for step = 0.001, 0.005, 0.02](hmc_step_comparison.png)

| step | mean(μ) | sd(μ) |
|---|---|---|
| 0.001 | 987.6 | 1.75 |
| 0.005 | 902.0 | 22.8 |
| 0.02 | 800.0 | 0.43 |

With a very small step size (0.001), each leapfrog trajectory (L = 12 steps) only moves a tiny distance per iteration, so within 6000 iterations the chain barely leaves the region near its starting value (μ ≈ 1000) — this produces a *falsely precise but badly biased* posterior. Larger step sizes let the chain move further per iteration and explore the posterior properly, converging to the correct location and spread near μ = 800. (An excessively large step size would instead make the leapfrog discretization inaccurate and crash the acceptance rate — there is a sweet spot.)

## Exercise 2.4 — Visual inspection of the chains

**Baseline run (step = 0.02) — healthy mixing:**

![Trace plots for mu and sigma, Exercise 2.1](hmc_trace_21.png)

**Small step size (step = 0.001) — problematic:**

![Trace plot for mu, step = 0.001](hmc_trace_smallstep.png)

The step = 0.02 traces look like healthy "hairy caterpillars" — rapid, noisy fluctuation around a stable mean, indicating good mixing. The step = 0.001 trace instead shows a slow, smooth drift with almost no fast fluctuation: the chain has not converged/mixed within the sampled iterations, it is simply crawling toward the posterior mode. This confirms that step size (not something wrong with the sampler itself) is the practical problem when results look poor.

## Exercise 2.5 — Prior sensitivity for μ

![Posterior of mu under five different priors](hmc_prior_comparison.png)

| Prior on μ | Posterior mean(μ) |
|---|---|
| N(400, 5) | 796.5 |
| N(400, 20) | 799.8 |
| N(1000, 5) | 801.7 |
| N(1000, 20) | 800.1 |
| N(1000, 100) | 800.1 |

With n = 500 data points, the likelihood is highly informative (precision ≈ n/σ² = 500/100 = 5), so it dominates the posterior for μ unless the prior itself is quite precise:

- The diffuse priors (s = 20 or s = 100; prior precision ≤ 0.0025) are essentially overwhelmed by the likelihood — the posterior sits right on the true value (≈ 800) regardless of whether the prior mean is 400 or 1000.
- The tightest priors (s = 5; prior precision 0.04) pull the posterior mean measurably away from 800 toward the prior mean, since their precision is no longer negligible relative to the likelihood's. This is more visible when the prior mean (400) conflicts strongly with the data than when it is already close to the truth (1000).

**In short:** with a large sample size, the posterior for μ is fairly robust to the choice of prior, but a sufficiently *precise* (small-s) prior that conflicts with the data can still noticeably shift the posterior — illustrating the general principle that prior influence scales with prior precision relative to the likelihood's precision.
