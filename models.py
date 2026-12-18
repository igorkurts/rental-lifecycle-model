"""Snapshot likelihood, MCMC, daily arrival DLM, and finite-horizon queue."""
import itertools
import math

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit, logit

CATEGORY_NAMES = ['Shipped, low profit', 'Shipped, high profit', 'Returned']


def stage_probs(age, delay, rate, old_rate, old_probability):
    """New, Old and Returned probabilities, with a stable equal-rate limit."""
    t = np.maximum(np.asarray(age) - delay, 0.)
    new = np.exp(-rate * t)
    difference = abs(rate - old_rate)
    if difference < 1e-10:
        old = old_probability * rate * t * new
    else:
        old = (old_probability * rate * np.exp(-min(rate, old_rate) * t)
               * -np.expm1(-difference * t) / difference)
    return np.stack([new, old, np.maximum(1 - new - old, 0)], axis=-1)


def observed_probs(age, delay, rate, old_rate, old_probability, low_probability):
    new, old, returned = np.moveaxis(stage_probs(age, delay, rate, old_rate, old_probability), -1, 0)
    return np.stack([new + low_probability * old, (1 - low_probability) * old, returned], axis=-1)


@njit
def _logistic(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    y = math.exp(x)
    return y / (1.0 + y)


@njit
def _normal_log(x, mean, sd):
    return -0.5 * ((x - mean) / sd) ** 2 - math.log(sd)


@njit
def log_posterior(theta, ages, counts, cohort_index, hierarchical):
    """Gaussian priors on log rates/logits; multinomial likelihood by age and cohort."""
    if np.any(np.abs(theta) > 25):
        return -np.inf
    delay, rate, old_rate = np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2])
    low = _logistic(theta[3])
    lp = (_normal_log(theta[0], math.log(14), .65)
          + _normal_log(theta[1], math.log(.025), .8)
          + _normal_log(theta[2], math.log(.002), 1.1)
          + _normal_log(theta[3], -1.1, 1.1))
    if hierarchical:
        mean, sd = theta[4], math.exp(theta[5])
        lp += _normal_log(mean, -.4, 1.2) + _normal_log(theta[5], math.log(.6), .7)
        for logit_c in theta[6:]:
            lp += _normal_log(logit_c, mean, sd)
    else:
        lp += _normal_log(theta[4], -.4, 1.2)
    gap = abs(rate - old_rate)
    for i in range(len(ages)):
        c = _logistic(theta[6 + cohort_index[i]] if hierarchical else theta[4])
        t = max(ages[i] - delay, 0.)
        new = math.exp(-rate * t)
        if gap < 1e-10:
            old = c * rate * t * new
        else:
            old = c * rate * math.exp(-min(rate, old_rate) * t) * -math.expm1(-gap * t) / gap
        p0 = max(new + low * old, 1e-12)
        p1 = max((1 - low) * old, 1e-12)
        p2 = max(1 - new - old, 1e-12)
        lp += counts[i, 0] * math.log(p0) + counts[i, 1] * math.log(p1) + counts[i, 2] * math.log(p2)
    return lp


def sample_mcmc(ages, counts, cohort_index, n_months, hierarchical=False, seed=112,
                warmup=2400, draws=3200, chains=4, init=None):
    """Componentwise random-walk Metropolis with a joint adaptive proposal.

    Scale and covariance adaptation use warmup only. Sampling starts after those
    values are frozen. Each chain starts at a jittered point and uses its own RNG.
    """
    ages = np.asarray(ages, dtype=float)
    counts = np.asarray(counts, dtype=float)
    cohort_index = np.asarray(cohort_index, dtype=np.int64)
    initial = np.array([np.log(12), np.log(.03), np.log(.0025), logit(.20), logit(.38)])
    if init is not None:
        initial = np.asarray(init, dtype=float)
    if hierarchical:
        initial = np.r_[initial, np.log(.6), np.repeat(initial[4], n_months)]
    d = len(initial)
    samples = np.empty((chains, draws, d))
    accept = np.empty((chains, d))
    for chain in range(chains):
        rng = np.random.default_rng(seed + 101 * chain)
        theta = initial + rng.normal(0, .22, d)
        current = log_posterior(theta, ages, counts, cohort_index, hierarchical)
        scales = np.full(d, .16)
        accepted = np.zeros(d)
        saved_accepted = np.zeros(d)
        warm = np.empty((warmup, d))
        joint = np.diag(scales)
        for sweep in range(warmup + draws):
            for j in rng.permutation(d):
                proposal = theta.copy()
                proposal[j] += rng.normal(0., scales[j])
                trial = log_posterior(proposal, ages, counts, cohort_index, hierarchical)
                if np.log(rng.random()) < trial - current:
                    theta, current = proposal, trial
                    accepted[j] += 1
                    if sweep >= warmup:
                        saved_accepted[j] += 1
            if sweep >= 400:
                proposal = theta + joint @ rng.normal(size=d)
                trial = log_posterior(proposal, ages, counts, cohort_index, hierarchical)
                if np.log(rng.random()) < trial - current:
                    theta, current = proposal, trial
            if sweep < warmup:
                warm[sweep] = theta
                if (sweep + 1) % 50 == 0:
                    learning_rate = min(.25, 1 / np.sqrt((sweep + 1) / 50))
                    scales *= np.exp(learning_rate * (accepted / 50 - .44))
                    scales = np.clip(scales, .002, 1.0)
                    accepted[:] = 0
                if sweep >= 399 and (sweep + 1) % 200 == 0:
                    cov = np.cov(warm[(sweep + 1) // 3:sweep + 1].T)
                    joint = 2.38 / np.sqrt(d) * np.linalg.cholesky(cov + np.diag(scales**2) * .04 + np.eye(d) * 1e-8)
            else:
                samples[chain, sweep - warmup] = theta
        accept[chain] = saved_accepted / draws
    return samples, accept


def split_rhat(chains):
    """Classic split-Rhat. It is a diagnostic, not proof of convergence."""
    half = chains.shape[1] // 2
    split = np.concatenate([chains[:, :half], chains[:, -half:]], axis=0)
    within = split.var(axis=1, ddof=1).mean(axis=0)
    between = half * split.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((half - 1) * within / half + between / half) / within)


def _ess(chains):
    """Autocorrelation ESS using the initial positive pair sequence."""
    m, n, p = chains.shape
    centered = chains - chains.mean(axis=1, keepdims=True)
    spectra = np.fft.rfft(centered, n=2*n, axis=1)
    acov = np.fft.irfft(spectra * spectra.conj(), n=2*n, axis=1)[:, :n].mean(axis=0)
    rho = acov / np.maximum(acov[0], 1e-12)
    ess = []
    for j in range(p):
        pairs = rho[1:n-1:2, j] + rho[2:n:2, j]
        negative = np.flatnonzero(pairs <= 0)
        stop = negative[0] if len(negative) else len(pairs)
        positive = np.minimum.accumulate(pairs[:stop])
        ess.append(min(m*n, m*n / max(1., 1 + 2*positive.sum())))
    return np.asarray(ess)


def transform_samples(chains, hierarchical=False):
    result = chains.copy()
    result[..., :3] = np.exp(result[..., :3])
    result[..., 3:5] = expit(result[..., 3:5])
    if hierarchical:
        result[..., 5] = np.exp(result[..., 5])
        result[..., 6:] = expit(result[..., 6:])
    return result


def summarize(chains, names, truth):
    flattened = chains.reshape(-1, chains.shape[-1])
    lo, median, hi = np.quantile(flattened, [.025, .5, .975], axis=0)
    truth = np.array(truth)
    return pd.DataFrame({'truth': truth, 'median': median, 'lower_95': lo,
                         'upper_95': hi, 'covered': (lo <= truth) & (truth <= hi),
                         'split_rhat': split_rhat(chains), 'approx_ess': _ess(chains)}, index=names)


def dlm_matrices(phi):
    f = np.array([1., 1., 1., 0., 1., 0., 1., 0.])
    g = np.eye(len(f)); g[1, 1] = phi
    for k in range(1, 4):
        omega = 2 * np.pi * k / 7
        idx = 2 * k
        g[idx:idx+2, idx:idx+2] = [[np.cos(omega), np.sin(omega)], [-np.sin(omega), np.cos(omega)]]
    return f, g


def dlm_filter(y, level_sd, phi, swing_sd, observation_sd):
    """Gaussian DLM on log(1+daily arrivals), using a Kalman filter."""
    f, g = dlm_matrices(phi)
    w = np.diag([level_sd**2, swing_sd**2, 0., 0., 0., 0., 0., 0.])
    v = observation_sd**2
    m = np.zeros(len(f)); m[0] = y[:7].mean()
    c = np.eye(len(f)) * .35
    estimates, forecasts, scores = [], [], []
    for value in y:
        a = g @ m
        r = g @ c @ g.T + w
        forecast = f @ a
        q = f @ r @ f + v
        innovation = value - forecast
        gain = (r @ f) / q
        m = a + gain * innovation
        c = r - np.outer(gain, gain) * q
        c = (c + c.T) / 2
        scores.append(-.5 * (np.log(2*np.pi*q) + innovation**2/q))
        forecasts.append(forecast)
        estimates.append(f @ m)
    return {'m': m, 'c': c, 'f': f, 'g': g, 'w': w, 'v': v,
            'score': np.asarray(scores), 'estimate': np.asarray(estimates), 'forecast': np.asarray(forecasts)}


def choose_dlm(y):
    """Tune a small grid using only the training series available at each origin."""
    scale = max(.08, np.sqrt(np.var(np.diff(y)) / 2))
    choices = itertools.product([0., .015], [.9, .97], [.03, .08], [.7*scale, 1.1*scale])
    best, best_score = None, -np.inf
    for params in choices:
        fit = dlm_filter(y, *params)
        score = fit['score'][14:].sum()
        if score > best_score:
            best, best_score = fit, score
            best['parameters'] = params
    return best


def simulate_arrivals(fit, horizon, paths, seed):
    rng = np.random.default_rng(seed)
    theta = rng.multivariate_normal(fit['m'], fit['c'], size=paths)
    counts = np.empty((paths, horizon), dtype=int)
    sds = np.sqrt(np.diag(fit['w']))
    for h in range(horizon):
        theta = theta @ fit['g'].T + rng.normal(size=theta.shape) * sds
        log_count = theta @ fit['f'] + rng.normal(0, np.sqrt(fit['v']), paths)
        counts[:, h] = np.rint(np.maximum(np.expm1(log_count), 0)).astype(int)
    return counts


def _return_probabilities(survival):
    survival = np.minimum.accumulate(np.clip(survival, 0, 1), axis=-1)
    p = np.concatenate([survival[..., :-1] - survival[..., 1:], survival[..., -1:]], axis=-1)
    return p / p.sum(axis=-1, keepdims=True)


def queue_path(theta, groups, counts, future_month_index, rng):
    """One stochastic infinite-server queue path, including current stock and new arrivals."""
    delay, rate, old_rate, low, mean_c, sd_c = theta[:6]
    by_month = theta[6:]
    horizon = len(counts)
    h = np.arange(horizon + 1)
    age = groups['days_out'].to_numpy(float)
    c0 = by_month[groups['month_index'].to_numpy(int)]
    age_probs = stage_probs(age, delay, rate, old_rate, c0)
    p_new, p_old = age_probs[:, 0], age_probs[:, 1]
    p_new_given_low = p_new / np.maximum(p_new + low*p_old, 1e-12)
    p_new_given_observed = np.where(groups['high'].to_numpy(bool), 0., p_new_given_low)
    elapsed = np.maximum(age[:, None] + h - delay, 0) - np.maximum(age[:, None] - delay, 0)
    transition = stage_probs(elapsed, 0., rate, old_rate, c0[:, None])
    survival_new = transition[..., 0] + transition[..., 1]
    survival_old = np.exp(-old_rate*h)[None, :]
    survival = p_new_given_observed[:, None]*survival_new + (1-p_new_given_observed[:, None])*survival_old
    existing_n = groups['rows'].to_numpy(int)
    returned = rng.multinomial(existing_n, _return_probabilities(survival))[:, :horizon].sum(axis=0)
    existing_stock = existing_n.sum() - np.cumsum(returned)

    future_c = expit(rng.normal(logit(mean_c), sd_c, int(future_month_index.max()) + 1))
    new_returns = np.zeros(horizon, dtype=int)
    for d, n in enumerate(counts):
        ages = np.arange(horizon - d)
        probs = stage_probs(ages, delay, rate, old_rate, future_c[future_month_index[d]])
        surviving = probs[:, 0] + probs[:, 1]
        # At the end of arrival day, each new job has age zero; returns begin next day.
        outcome = rng.multinomial(int(n), _return_probabilities(surviving))
        new_returns[d+1:] += outcome[:-1]
    new_stock = np.cumsum(counts) - np.cumsum(new_returns)
    return existing_stock, new_stock
