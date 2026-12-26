"""Numbers behind the figures. Run this first; it writes to results/."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import methods as m

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BUYERS = ["JPN", "SGP", "CHE", "KOR", "NOR", "SWE"]
YEARS = range(2020, 2027)
read = lambda n: pd.read_csv(HERE / "data" / f"{n}.csv", keep_default_na=False, na_values="")
shares = lambda x, digits, **key: [{**key, "value": v, "share": c / np.size(x)} for v, c in zip(*np.unique(np.round(np.ravel(x), digits), return_counts=True))]      # distribution of the draws
save = lambda t, n: t.to_csv(RESULTS / f"{n}.csv", index=False, lineterminator="\n", float_format="%.6g")

agreements = read("agreements").assign(year=lambda d: pd.to_datetime(d.date).dt.year)
hosts = read("hosts").assign(log_un_projects=lambda d: np.log1p(d.un_projects))
pairs = read("pairs").merge(hosts.drop(columns=["lon", "lat"]), on="host").merge(agreements[["buyer", "host", "year"]], how="left", on=["buyer", "host"])
pairs = pairs.sort_values(["buyer", "host"]).reset_index(drop=True)
new = pairs[pairs.year.ge(2020)].sort_values(["buyer", "year", "host"])
early_japan = set(pairs[pairs.buyer.eq("JPN") & pairs.year.lt(2020)].host)      # partners of Japan's older scheme

# 1. Shared hosts, against lotteries that know more and more about each host
STEPS = {"random": [], "size, income, governance": ["log_gdp", "log_gdp_pc", "governance"]}
STEPS["plus UN projects"] = STEPS["size, income, governance"] + ["log_un_projects"]
STEPS["plus trade, distance"] = STEPS["plus UN projects"] + ["log_trade", "closeness"]


def shared_hosts(draws=20000):
    xs = STEPS["plus trade, distance"]
    d = pairs[~pairs.host.isin(pairs[pairs[xs].isna().any(axis=1)].host)].copy()
    d[xs] = (d[xs] - d[xs].mean()) / d[xs].std()
    d["y"] = d.year.notna().astype(float)
    real, rows, drawn = d.groupby("host").y.sum(), [], []
    for j, (step, use) in enumerate(STEPS.items()):
        rng, count = np.random.default_rng([1, j]), 0
        for b in BUYERS:
            own, rest = d[d.buyer.eq(b)], d[d.buyer.ne(b)]
            w = np.ones(len(own))
            if use:      # weights come from the choices of the other five buyers
                w = np.exp(own[use].to_numpy() @ m.conditional_logit(rest[use].to_numpy(), rest.y.to_numpy(), rest.buyer.to_numpy()))
            count = count + m.draw_sets(w, int(own.y.sum()), draws, rng).astype(int)
        rows += [{"lottery": step, "buyers_at_least": k, **m.summary(int((real >= k).sum()), (count >= k).sum(1))} for k in (2, 3)]
        drawn += [row for k in (2, 3) for row in shares((count >= k).sum(1), 0, lottery=step, buyers_at_least=k)]
    save(pd.DataFrame(rows), "shared_hosts")
    save(pd.DataFrame(drawn), "shared_hosts_draws")


# 2. Are chosen hosts closer, larger trade partners and so on than a lottery would give
DONORS, UN_BUYERS = [b for b in BUYERS if b != "SGP"], ["JPN", "CHE", "NOR", "SWE"]
TIES = {"closeness": BUYERS, "log_trade": BUYERS, "fuel_rank": BUYERS, "log_aid": DONORS, "un_votes": BUYERS, "old_tie": UN_BUYERS}


def tie(name):
    who = TIES[name]
    d = pairs[~pairs.year.lt(2020)]
    d = d[d.aid_recipient.eq(1)] if name == "log_aid" else d[d.annex_i.eq(0)] if name == "old_tie" else d
    d = d[~d.host.isin(d[d.buyer.isin(who) & d[name].isna()].host)]
    e = new[new.host.isin(d.host)]
    buyer, own = list(e.buyer), [i for i, b in enumerate(e.buyer) if b in who]
    size, score, plain = 1 if name == "old_tie" else len(own), {}, 0
    rng = np.random.default_rng([2, list(TIES).index(name)])
    for b in who:
        g = d[d.buyer.eq(b)]
        s = g[name].to_numpy() if name == "old_tie" else m.position(g[name])
        score |= {(b, h): v for h, v in zip(g.host, s)}
        k = buyer.count(b)
        plain = plain + s[np.argpartition(rng.random((10000, len(s))), k - 1, axis=1)[:, :k]].sum(1)
    stat = lambda h: sum(score[buyer[i], h[i]] for i in own) / size
    popular = m.swap_lottery(buyer, list(e.host), d.groupby("buyer").host.agg(set).to_dict(), stat, rng)
    both = (("plain", plain / size), ("popular", popular))
    return ([{"tie": name, "lottery": k, "agreements": len(own), **m.summary(stat(list(e.host)), x)} for k, x in both],
            [row for k, x in both for row in shares(x, 0 if name == "old_tie" else 3, tie=name, lottery=k)])


# 3. Does an earlier buyer predict the next one, and would it in a world without copying
BASE = ["log_gdp", "log_gdp_pc", "log_un_projects", "closeness", "log_trade"]


def risk_set():
    """Every buyer, host and year in which a first agreement was still possible."""
    r = pairs.rename(columns={"year": "first"}).merge(pd.DataFrame({"year": YEARS}), how="cross")
    r = r[(r.party_year <= r.year) & ~(r["first"] < r.year) & ~(r.host.eq("USA") & r.year.isin([2020, 2026]))]
    r = r.assign(y=r["first"].eq(r.year).astype(float), group=r.buyer + r.year.astype(str))
    r[BASE] = (r[BASE] - r[BASE].mean()) / r[BASE].std()
    first = {b: g.set_index("host").year for b, g in new.groupby("buyer")}
    r["prior"] = sum((r.host.map(first[b]) < r.year) & r.buyer.ne(b) for b in BUYERS) + (r.host.isin(early_japan) & r.buyer.ne("JPN"))
    return r.dropna(subset=BASE).reset_index(drop=True)


def simulate(args):
    """Choices in an invented world: `appeal` is the spread of host qualities nobody measured, `copying` the pull of earlier buyers."""
    appeal, copying, seed, draws = args
    r = risk_set()
    names = np.array(sorted(r.host.unique()))
    beta = m.conditional_logit(r[BASE].to_numpy(), r.y.to_numpy(), r.group.to_numpy())
    x = r.drop_duplicates(["buyer", "host"]).set_index(["buyer", "host"])[BASE]
    X = np.stack([x[c].unstack().reindex(index=BUYERS, columns=names).to_numpy() for c in BASE], -1)
    joined = [np.isin(names, r[r.year.eq(y)].host) for y in YEARS]
    k, japan = r.groupby("group").y.sum(), np.isin(names, list(early_japan))
    rng, out = np.random.default_rng([3, seed]), []
    for _ in range(draws):
        u, when = rng.normal(0, appeal, len(names)), np.full((6, len(names)), 9999)
        rows, ys, group = [], [], []
        for y, party in zip(YEARS, joined):
            before, picks = when < y, {}
            for i, b in enumerate(BUYERS):
                n = int(k.get(f"{b}{y}", 0))
                if not n:
                    continue
                free = np.flatnonzero(party & (when[i] == 9999) & np.isfinite(X[i]).all(1) & ~(japan & (b == "JPN")))
                prior = (before.sum(0) - before[i] + (japan if b != "JPN" else 0))[free]
                picks[i] = free[np.argsort(-(X[i][free] @ beta + u[free] + copying * prior + rng.gumbel(size=len(free))))[:n]]
                rows.append(np.column_stack([X[i][free], prior])), ys.append(np.isin(free, picks[i]).astype(float)), group.append(np.full(len(free), f"{b}{y}"))
            for i, c in picks.items():
                when[i, c] = y
        out.append(m.conditional_logit(np.concatenate(rows), np.concatenate(ys), np.concatenate(group))[-1])
    return [(appeal, copying, b) for b in out]


def earlier_buyers():
    r = risk_set()
    b, se = m.conditional_logit(r[[*BASE, "prior"]].to_numpy(float), r.y.to_numpy(), r.group.to_numpy(), r.host)
    b, se = b[-1], se[-1]
    save(pd.DataFrame([{"odds": np.exp(b), "low": np.exp(b - 1.96 * se), "high": np.exp(b + 1.96 * se), "agreements": int(r.y.sum())}]), "copying_real")


def main():
    RESULTS.mkdir(exist_ok=True)
    worlds = [(s, 0) for s in (0, .5, 1, 1.5, 2)] + [(0, c) for c in (.3, .6, 1)]
    jobs = [(s, c, 100 * i + j, 25) for i, (s, c) in enumerate(worlds) for j in range(8)]
    with ProcessPoolExecutor(8) as pool:
        ties, sims = pool.map(tie, TIES), pool.map(simulate, jobs)
        shared_hosts(), earlier_buyers()
        ties = list(ties)
        save(pd.DataFrame([row for t, _ in ties for row in t]), "ties")
        save(pd.DataFrame([row for _, t in ties for row in t]), "ties_draws")
        s = pd.DataFrame([row for part in sims for row in part], columns=["hidden_appeal", "copying", "b"])
    save(s.assign(odds=np.exp(s.b)).drop(columns="b"), "copying_draws")
    q = s.groupby(["hidden_appeal", "copying"]).b
    save(np.exp(pd.DataFrame({"odds": q.mean(), "low": q.quantile(.025), "high": q.quantile(.975)})).reset_index(), "copying_simulated")
    for f in ("shared_hosts", "ties", "copying_real", "copying_simulated"):
        print(f"\n{f}\n{pd.read_csv(RESULTS / (f + '.csv')).round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
