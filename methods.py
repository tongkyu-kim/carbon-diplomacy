"""Lotteries and the conditional logit."""
import numpy as np
import pandas as pd
from scipy import optimize


def summary(observed, draws):
    """Expected value, 95% range and two-sided p-value of an observed number."""
    x = np.asarray(draws, float).ravel()
    p = 2 * min(1 + (x >= observed - 1e-12).sum(), 1 + (x <= observed + 1e-12).sum()) / (len(x) + 1)
    low, high = np.quantile(x, [.025, .975])
    return {"observed": observed, "expected": x.mean(), "low": low, "high": high, "p": min(1, p)}


def position(values):
    """Rank from 0 to 1, ties in the middle."""
    r = pd.Series(values).rank()
    return ((r - .5) / r.notna().sum()).to_numpy()


def draw_sets(weight, k, draws, rng):
    """Conditional Poisson sampling: sets of k countries, each set with probability proportional to the product of its weights.
    This is the distribution that the conditional logit assumes."""
    n = len(weight)
    w = weight / np.exp(np.log(weight).mean())
    q = np.zeros((n + 1, k + 1))
    q[n, 0] = 1
    for i in range(n - 1, -1, -1):
        q[i] = q[i + 1]
        q[i, 1:] += w[i] * q[i + 1, :-1]
    left, out = np.full(draws, k), np.zeros((draws, n), bool)
    for i in range(n):
        p = np.where(left > 0, w[i] * q[i + 1, np.maximum(left - 1, 0)] / q[i, left], 0)
        out[:, i] = rng.random(draws) < p
        left -= out[:, i]
    return out


def swap_lottery(buyers, hosts, eligible, statistic, rng, draws=10000, chains=4, thin=400, burn=20000):
    """Agreements exchange hosts, so that every buyer and every host keeps its number of agreements."""
    n, out = len(hosts), []
    for _ in range(chains):
        h, have = list(hosts), set(zip(buyers, hosts))
        steps = burn + thin * (draws // chains)
        picks, triple = rng.integers(0, n, (steps, 3)).tolist(), (rng.random(steps) < .2).tolist()
        for t, (pick, three) in enumerate(zip(picks, triple)):
            e = pick if three else pick[:2]
            if len(set(e)) == len(e):
                new = [h[i] for i in e[1:] + e[:1]]
                if all(y in eligible[buyers[i]] for i, y in zip(e, new)):
                    add = {(buyers[i], y) for i, y in zip(e, new)}
                    rest = have.difference((buyers[i], h[i]) for i in e)
                    if len(add) == len(e) and not add & rest:
                        have = rest | add
                        for i, y in zip(e, new):
                            h[i] = y
            if t >= burn and (t - burn + 1) % thin == 0:
                out.append(statistic(h))
    return np.array(out, float)


def inclusion(eta, idx, k):
    """Log-likelihood denominator and choice probabilities when k options are chosen in each group."""
    real = idx >= 0
    e = np.where(real, eta[idx], -np.inf)
    shift = np.array([r[m].mean() for r, m in zip(e, real)])
    w = np.where(real, np.exp(np.clip(e - shift[:, None], -500, 500)), 0.0)
    S, n = w.shape
    K = k.max()
    before, after = np.zeros((n + 1, S, K + 1)), np.zeros((n + 1, S, K + 1))
    before[0, :, 0] = after[n, :, 0] = 1
    for i in range(n):
        before[i + 1] = before[i]
        before[i + 1, :, 1:] += w[:, i, None] * before[i, :, :-1]
    for i in range(n - 1, -1, -1):
        after[i] = after[i + 1]
        after[i, :, 1:] += w[:, i, None] * after[i + 1, :, :-1]
    s = np.arange(S)
    total = before[n, s, k]
    p = np.zeros((S, n))
    for j in range(K):
        use = k - 1 - j >= 0
        p[use] += (before[:n, use, j] * after[1:, s[use], (k - 1 - j)[use]]).T
    return np.log(total) + k * shift, np.where(real, w * p / total[:, None], 0.0)


def conditional_logit(X, y, group, cluster=None, start=None):
    """Coefficients and, if `cluster` is given, their clustered covariance matrix."""
    groups = [g for g in (np.flatnonzero(group == s) for s in pd.unique(group)) if 0 < y[g].sum() < len(g)]
    n = max(map(len, groups))
    idx = np.array([np.r_[g, np.full(n - len(g), -1)] for g in groups])
    k = np.array([int(y[g].sum()) for g in groups])
    used = idx[idx >= 0]
    X = X - X[used].mean(0)

    def f(b):
        total, p = inclusion(X @ b, idx, k)
        r = np.zeros(len(y))
        r[used] = y[used] - p[idx >= 0]
        return total.sum() - X[used] @ b @ y[used], -(X.T @ r), r

    b = optimize.minimize(lambda b: f(b)[:2], np.zeros(X.shape[1]) if start is None else start, jac=True, method="BFGS", options={"gtol": 1e-5, "maxiter": 300}).x
    if cluster is None:
        return b
    step = 1e-4
    H = np.array([(f(b + step * e)[1] - f(b - step * e)[1]) / (2 * step) for e in np.eye(len(b))])
    V = np.linalg.pinv((H + H.T) / 2)
    score = pd.DataFrame(X * f(b)[2][:, None]).iloc[used].groupby(np.asarray(cluster)[used]).sum().to_numpy()
    G = len(score)
    return b, V @ (score.T @ score) @ V * G / (G - 1)
