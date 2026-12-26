"""Independent checks of the lotteries and simulations: exact counting, enumeration, and repetition in worlds where the null is true.
Uses the data of analysis.py, but none of the functions under test except where a check says so. Writes to results/checks_*.csv."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.discrete.conditional_models import ConditionalLogit

import analysis as a
import methods as m

B = a.BUYERS


# --- plain and attractiveness lotteries: exact expectations ---------------------------------------------------------------
def tail(p):
    """Expected number of hosts with at least two and three buyers, from the inclusion probabilities (buyers x hosts)."""
    f = np.zeros((p.shape[1], len(p) + 1))
    f[:, 0] = 1
    for row in p:      # Poisson-binomial distribution, one buyer at a time
        f[:, 1:] = f[:, 1:] * (1 - row[:, None]) + f[:, :-1] * row[:, None]
        f[:, 0] *= 1 - row
    return np.array([f[:, 2:].sum(), f[:, 3:].sum()])


def include(w, k):
    """Inclusion probabilities of a set of k drawn with probability proportional to the product of weights."""
    w, n = np.asarray(w, float) / np.mean(w), len(w)
    e = np.zeros((n + 1, k + 1))      # row i: symmetric polynomials without country i; last row: with all
    e[:, 0] = 1
    for i, x in enumerate(w):
        use = np.arange(n + 1) != i
        e[use, 1:] += x * e[use, :-1]
    return w * e[:n, k - 1] / e[n, k]


def table(developing=False):
    xs = a.STEPS["plus trade, distance"]
    d = a.pairs[~a.pairs.host.isin(a.pairs[a.pairs[xs].isna().any(axis=1)].host)].copy()
    d = d[d.annex_i.eq(0)] if developing else d
    d[xs] = (d[xs] - d[xs].mean()) / d[xs].std()
    y = d.pivot(index="buyer", columns="host", values="year").loc[B].notna().to_numpy()
    return np.stack([d.pivot(index="buyer", columns="host", values=x).loc[B].to_numpy() for x in xs], -1), y, xs


def leave_one_out(X, y, start=None):
    """Expected shared hosts when each buyer draws with weights estimated on the other five."""
    p = []
    for i in range(6):
        o = [j for j in range(6) if j != i]
        b = m.conditional_logit(X[o].reshape(-1, X.shape[-1]), y[o].ravel().astype(float), np.repeat(o, y.shape[1]), start=start)
        p.append(include(np.exp(X[i] @ b), int(y[i].sum())))
    return tail(np.array(p))


def null_worlds(args):
    """The null is true here: independent choices on observed traits. The full procedure is repeated in each world."""
    use, seed, draws = args
    X, y, xs = table()
    X, rng, out = X[..., [xs.index(u) for u in use]], np.random.default_rng([4, seed]), []
    b = m.conditional_logit(X.reshape(-1, X.shape[-1]), y.ravel().astype(float), np.repeat(range(6), y.shape[1]))
    for _ in range(draws):
        w = np.array([m.draw_sets(np.exp(X[i] @ b), int(y[i].sum()), 1, rng)[0] for i in range(6)])
        t = w.sum(0)
        out.append(np.array([(t >= 2).sum(), (t >= 3).sum()]) - leave_one_out(X, w, b))
    return np.array(out)


def check_shared(pool):
    rows = []
    for developing in (False, True):
        X, y, xs = table(developing)
        real, k, n = np.array([(y.sum(0) >= 2).sum(), (y.sum(0) >= 3).sum()]), y.sum(1), y.shape[1]
        for step, use in a.STEPS.items():
            Z = X[..., [xs.index(u) for u in use]]
            exact = leave_one_out(Z, y) if use else tail(np.repeat(k[:, None] / n, n, axis=1))
            gap = np.concatenate(list(pool.map(null_worlds, [(use, j, 20) for j in range(25)]))) if use and not developing else None
            if use:      # one model for all six buyers, own choices included
                b = m.conditional_logit(Z.reshape(-1, Z.shape[-1]), y.ravel().astype(float), np.repeat(range(6), n))
                pooled = tail(np.array([include(np.exp(Z[i] @ b), int(k[i])) for i in range(6)]))
            for j in (0, 1):
                row = {"pool": "developing" if developing else "all", "candidates": n, "lottery": step, "buyers_at_least": j + 2, "observed": real[j], "exact_expected": exact[j]}
                if use:
                    row["expected_one_model"] = pooled[j]
                if gap is not None:
                    row |= {"gap_when_null_true": gap[:, j].mean(), "gap_high": np.quantile(gap[:, j], .975), "calibrated_p": (1 + (gap[:, j] >= real[j] - exact[j]).sum()) / (len(gap) + 1), "worlds": len(gap)}
                rows.append(row)
    a.save(pd.DataFrame(rows), "checks_shared_hosts")


def check_definitions():
    """Other definitions of an agreement, against the plain lottery (exact expectation)."""
    hosts = set(a.pairs[~a.pairs.host.isin(a.pairs[a.pairs[a.STEPS["plus trade, distance"]].isna().any(axis=1)].host)].host)
    d, early = a.agreements, len(a.early_japan)
    rows = []
    for name, keep in {"all": d.year > 0, "without Japan": d.buyer.ne("JPN"), "since 2020": d.year.ge(2020), "implementation agreements": d.implementation.eq(1)}.items():
        x = d[keep]
        p = np.array([np.full(len(hosts), n / len(hosts)) for n in x.buyer.value_counts()])
        if name == "since 2020":      # Japan could not choose its earlier partners again
            order = sorted(hosts - a.early_japan) + sorted(a.early_japan)
            p[list(x.buyer.value_counts().index).index("JPN")] = np.r_[np.full(len(order) - early, x.buyer.eq("JPN").sum() / (len(order) - early)), np.zeros(early)]
        n, e = x.host.value_counts(), tail(p)
        rows += [{"definition": name, "agreements": len(x), "buyers_at_least": k, "observed": (n >= k).sum(), "exact_expected": v} for k, v in zip((2, 3), e)]
    a.save(pd.DataFrame(rows), "checks_definitions")


# --- swaps: exact uniform distribution over all networks with the same margins ------------------------------------------------
class Networks:
    """All networks in which every buyer and host keeps its number of agreements and no excluded pair occurs, counted host by host.
    State: agreements that five of the buyers still have to place; the sixth follows from the total."""

    def __init__(self, edges, eligible, score=None, tilt=0.0):
        self.hosts = sorted({h for _, h in edges})
        deg = [sum(h == x for _, h in edges) for x in self.hosts]
        self.k = np.array([sum(b == x for x, _ in edges) for b in B])
        self.last = int(self.k.argmax())
        self.five = [i for i in range(6) if i != self.last]
        self.left = np.r_[np.cumsum(deg[::-1])[::-1], 0]
        self.sets = [[s for s in combinations(range(6), d) if all(h in eligible[B[i]] for i in s)] for h, d in zip(self.hosts, deg)]
        self.value = [[sum(score.get((B[i], h), 0) for i in s) if score else 0 for s in ss] for h, ss in zip(self.hosts, self.sets)]
        self.shape = tuple(self.k[self.five] + 1)
        total = sum(np.ix_(*[np.arange(n) for n in self.shape]))
        N = np.zeros(self.shape)
        N[(0,) * 5] = 1
        M, Q = np.zeros(self.shape), np.zeros(self.shape)
        self.N = [N]
        for j in range(len(self.hosts) - 1, -1, -1):
            n2, m2, q2 = np.zeros(self.shape), np.zeros(self.shape), np.zeros(self.shape)
            for s, v in zip(self.sets[j], self.value[j]):
                to = tuple(slice(1, None) if i in s else slice(None) for i in self.five)
                fr = tuple(slice(None, -1) if i in s else slice(None) for i in self.five)
                w = np.exp(tilt * v)
                n2[to] += w * N[fr]
                m2[to] += w * (M[fr] + v * N[fr])
                q2[to] += w * (Q[fr] + 2 * v * M[fr] + v * v * N[fr])
            rest = self.left[j] - total
            bad = (rest < 0) | (rest > self.k[self.last])
            for x in (n2, m2, q2):
                x[bad] = 0
            N, M, Q = n2, m2, q2
            self.N.insert(0, N)
        end = tuple(self.k[self.five])
        self.count, self.mean = N[end], M[end] / N[end]
        self.sd, self.tilt = np.sqrt(Q[end] / N[end] - self.mean ** 2), tilt

    def draw(self, draws, rng):
        """Independent networks, no Markov chain."""
        state, total = np.tile(self.k[self.five], (draws, 1)), np.zeros(draws)
        for j, (ss, vv) in enumerate(zip(self.sets, self.value)):
            moves = np.array([[i in s for i in self.five] for s in ss], int)
            w = np.empty((draws, len(ss)))
            for c, move in enumerate(moves):
                to = state - move
                ok = (to >= 0).all(1)
                w[:, c] = np.where(ok, self.N[j + 1][tuple(np.maximum(to, 0).T)], 0) * np.exp(self.tilt * vv[c])
            c = (rng.random((draws, 1)) * w.sum(1, keepdims=True) > w.cumsum(1)).sum(1)
            state, total = state - moves[c], total + np.array(vv)[c]
        return total


def tie_setup(name):
    who = a.TIES[name]
    d = a.pairs[~a.pairs.year.lt(2020)]
    d = d[d.aid_recipient.eq(1)] if name == "log_aid" else d[d.annex_i.eq(0)] if name == "old_tie" else d
    d = d[~d.host.isin(d[d.buyer.isin(who) & d[name].isna()].host)]
    e = a.new[a.new.host.isin(d.host)]
    score = {}
    for b in who:
        g = d[d.buyer.eq(b)]
        v = g[name].to_numpy()
        v = v if name == "old_tie" else np.array([((v < x).sum() + .5 * (v == x).sum()) / len(v) for x in v])      # position, written out
        score |= {(b, h): x for h, x in zip(g.host, v)}
    return list(zip(e.buyer, e.host)), d.groupby("buyer").host.agg(set).to_dict(), score, sum(b in who for b in e.buyer)


def check_swaps(name):
    edges, eligible, score, own = tie_setup(name)
    size, rng = 1 if name == "old_tie" else own, np.random.default_rng([5, list(a.TIES).index(name)])
    real = sum(score.get(e, 0) for e in edges)
    exact = Networks(edges, eligible, score)
    x = exact.draw(100000, rng)
    p = min(1, 2 * (1 + min((x >= real - 1e-9).sum(), (x <= real + 1e-9).sum())) / (len(x) + 1))
    # the chain of the package, looked at closely
    chain = m.swap_lottery([b for b, _ in edges], [h for _, h in edges], eligible, lambda h: sum(score.get((b, y), 0) for (b, _), y in zip(edges, h)), rng).reshape(4, -1)
    n = chain.shape[1]
    half = np.concatenate([chain[:, :n // 2], chain[:, n // 2:]])
    W, between = half.var(1, ddof=1).mean(), half.mean(1).var(ddof=1)
    rhat = np.sqrt((W * (n // 2 - 1) / (n // 2) + between) / W)
    z = chain - chain.mean()
    rho = np.array([(z[:, t:] * z[:, :n - t]).mean() / (z ** 2).mean() for t in range(1, 40)])
    cut = np.argmax(rho < .02) if (rho < .02).any() else len(rho)
    ess = chain.size / (1 + 2 * rho[:cut].sum())
    row = {"tie": name, "agreements": own, "networks": exact.count, "observed": real / size, "exact_expected": exact.mean / size, "exact_low": np.quantile(x, .025) / size, "exact_high": np.quantile(x, .975) / size,
           "exact_p": p, "chain_expected": chain.mean() / size, "z": (real - exact.mean) / exact.sd, "difference_in_sd": (chain.mean() - exact.mean) / exact.sd, "rhat": rhat, "effective_draws": ess}
    power = []
    if name == "old_tie":      # how strong must loyalty be before this test sees it
        order = np.sort(x)
        hit = lambda v: 2 * np.minimum(1 - np.searchsorted(order, v - 1e-9) / len(x), np.searchsorted(order, v + 1e-9) / len(x)) <= .05
        power = [{"odds_of_loyalty": o, "power": hit(Networks(edges, eligible, score, np.log(o)).draw(20000, rng)).mean()} for o in (1, 1.5, 2, 3, 4)]
    return row, power


# --- set sampler and conditional logit ---------------------------------------------------------------------------------------
def check_sets():
    """Small case by enumeration: the sampler of the package against sequential weighted sampling."""
    w, k, rng = np.array([8, 4, 2, 1, 1, .5]), 3, np.random.default_rng(6)
    sets = list(combinations(range(6), k))
    p = np.array([np.prod(w[list(s)]) for s in sets])
    p, member = p / p.sum(), np.array([[i in s for i in range(6)] for s in sets])
    x = m.draw_sets(w, k, 400000, rng)
    code = x @ (2 ** np.arange(6))
    freq = np.array([(code == (row * 2 ** np.arange(6)).sum()).mean() for row in member])
    top = np.argsort(-(np.log(w) + rng.gumbel(size=(400000, 6))), axis=1)[:, :k]
    seq = np.array([(top == i).any(1).mean() for i in range(6)])
    t = pd.DataFrame({"weight": w, "exact": p @ member, "include": include(w, k), "sampler": x.mean(0), "sequential": seq})
    a.save(t.assign(largest_set_error=np.abs(freq - p).max()), "checks_sets")


def check_logit():
    r = a.risk_set()
    xs = [*a.BASE, "prior"]
    keep = r.groupby("group").y.transform("sum") > 0
    s = ConditionalLogit(r.y[keep].to_numpy(), r.loc[keep, xs].to_numpy(float), groups=r.group[keep].to_numpy()).fit(disp=False)
    b, V = m.conditional_logit(r[xs].to_numpy(float), r.y.to_numpy(), r.group.to_numpy(), r.host)
    a.save(pd.DataFrame({"term": xs, "package": b, "statsmodels": s.params, "se_host_clustered": np.sqrt(np.diag(V)), "se_model": s.bse}), "checks_logit")


def main():
    check_sets(), check_logit(), check_definitions()
    with ProcessPoolExecutor() as pool:
        ties = pool.map(check_swaps, a.TIES)
        check_shared(pool)
        rows, power = zip(*ties)
    t = pd.DataFrame(rows)
    o = np.argsort(t.exact_p.to_numpy())      # Holm correction over the ties
    t.loc[o, "holm_p"] = np.minimum(1, np.maximum.accumulate(t.exact_p.to_numpy()[o] * (len(t) - np.arange(len(t)))))
    a.save(t, "checks_ties"), a.save(pd.DataFrame(sum(power, [])), "checks_power")
    for f in ("sets", "logit", "definitions", "shared_hosts", "ties", "power"):
        print(f"\n{f}\n{pd.read_csv(a.RESULTS / f'checks_{f}.csv').round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
