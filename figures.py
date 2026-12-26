"""Figures 1 to 6 and Table 1. Run analysis.py first."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea

from analysis import BUYERS, HERE, RESULTS, agreements, hosts, pairs, read

RED, GRAY, GRID = "#B22222", "#6E6E6E", "#E8E8E8"
TEAL = ["#B5D1AE", "#80AE9A", "#568B87", "#326B77", "#1B485E", "#122740"]
DOTS = (0, (1, 1.6))      # reference lines
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
NAMES = hosts.set_index("host").name.to_dict() | {"JPN": "Japan", "SGP": "Singapore", "CHE": "Switzerland", "KOR": "South Korea", "NOR": "Norway", "SWE": "Sweden"}
HOME = {"JPN": (138, 36), "SGP": (104, 1), "CHE": (8, 47), "KOR": (127.5, 36.5), "NOR": (9, 61), "SWE": (16, 60)}
buyers_of = agreements.groupby("host").buyer.nunique()
result = lambda n: pd.read_csv(RESULTS / f"{n}.csv")


def save(fig, name):
    for kind in ("png", "pdf"):
        fig.savefig(RESULTS / f"{name}.{kind}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.6, zorder=0), ax.set_axisbelow(True)


def interval(ax, low, high, y, color=TEAL[5]):
    low, high = np.asarray(low, float), np.asarray(high, float)
    ax.errorbar((low + high) / 2, y, xerr=(high - low) / 2, fmt="none", ecolor=color, elinewidth=1.3, capsize=3, capthick=1.3, zorder=4)


def hill(ax, value, share, y, color, height=.72, smooth=0):
    """Distribution of the draws, standing on the line y (the y axis points down)."""
    value, share = np.asarray(value, float), np.asarray(share, float)
    if smooth:
        x = np.linspace(value.min() - 3 * smooth, value.max() + 3 * smooth, 300)
        top = (share * np.exp(-((x[:, None] - value) / smooth) ** 2 / 2)).sum(1)
        ax.fill_between(x, y, y - height * top / top.max(), color=color, lw=0, zorder=2)
    else:
        ax.bar(value, -height * share / share.max(), bottom=y, width=.86, color=color, zorder=2)


def flag(ax, code, xy, offset, name=None, color="black", size=7.5, line=False):
    """Flag and country name, `offset` points away from xy."""
    image = plt.imread(HERE / f"data/flags/{code}.png")[..., :3].copy()
    image[:2], image[-2:], image[:, :2], image[:, -2:] = .6, .6, .6, .6
    box = HPacker(children=[OffsetImage(image, zoom=1.35 * size / image.shape[1]), TextArea(name or NAMES[code], textprops={"color": color, "fontsize": size})], pad=0, sep=2.5, align="center")
    ax.add_artist(AnnotationBbox(box, xy, offset, boxcoords="offset points", frameon=False, pad=.1, zorder=6, arrowprops={"arrowstyle": "-", "lw": .5, "color": GRAY, "shrinkA": 0, "shrinkB": 1} if line else None))


def figure1():
    d = read("credits_used_mt")
    parts = (("country_known", TEAL[4], "Country of the user known"), ("name_only", TEAL[1], "Name, but no clear country"), ("no_name", RED, "No user name"))
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(6.2, 3.1), gridspec_kw={"wspace": .06, "width_ratios": [3.1, 1]})
    base, low, total = 0, 0, d[[c for c, *_ in parts]].to_numpy().sum()
    show = d[d.year >= 2009]
    for column, color, label in parts:
        ax.bar(show.year, show[column], bottom=base, color=color, width=.84, zorder=2)
        base = base + show[column]
        share = 100 * d[column].sum() / total
        bar.bar(0, share, bottom=low, color=color, width=.8)
        bar.text(0, low + share / 2, f"{share:.1f}%", color="white" if color != TEAL[1] else TEAL[5], ha="center", va="center", fontsize=13)
        low += share
    for k, (_, color, label) in enumerate(reversed(parts)):
        ax.scatter(2009, 168 - 14 * k, marker="s", s=42, color=color), ax.text(2009.7, 168 - 14 * k, label, va="center")
    ax.set_title("Million tonnes per year"), ax.set_xticks(range(2010, 2027, 4)), ax.set_xlim(2008.2, 2026.8), ax.set_ylim(0, 178), grid(ax), ax.tick_params(length=0), ax.spines["left"].set_visible(False)
    bar.set_title("All years"), bar.set_xlim(-.55, .45), bar.set_ylim(0, 178 / 175 * 100), bar.axis("off")
    save(fig, "figure1")


def equal_earth(lon, lat):
    a = (1.340264, -.081106, .000893, .003796)
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(np.radians(lat)))
    return 2 * np.sqrt(3) * np.radians(lon) * np.cos(t) / (3 * (9 * a[3] * t ** 8 + 7 * a[2] * t ** 6 + 3 * a[1] * t ** 2 + a[0])), a[3] * t ** 9 + a[2] * t ** 7 + a[1] * t ** 3 + a[0] * t


def figure2():
    shade = dict(zip(range(1, 6), [*TEAL[:4], TEAL[5]]))
    borders = json.loads((HERE / "data/borders.json").read_text("utf-8"))
    at = {r.host: equal_earth(r.lon, r.lat) for r in hosts.dropna(subset=["lon"]).itertuples()} | {b: equal_earth(*HOME[b]) for b in BUYERS}
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.add_collection(PolyCollection([np.column_stack(equal_earth(*np.array(p).T)) for _, p in borders], facecolors=[shade.get(buyers_of.get(c, 0), "#EBEBEB") for c, _ in borders],
                                     edgecolors="white", linewidths=.35))
    for h in sorted(set(buyers_of.index) - {c for c, _ in borders} | {"FJI", "VUT"}):      # islands too small for the map
        ax.scatter(*at[h], s=13, color=shade[buyers_of[h]], edgecolor=GRAY, linewidth=.4, zorder=3)
    for h in agreements[agreements.buyer.eq("KOR")].host:
        a, b, t = np.array(at["KOR"]), np.array(at[h]), np.linspace(0, 1, 60)[:, None]
        top = (a + b) / 2 + [0, .2 * np.hypot(*(b - a))]
        ax.plot(*((1 - t) ** 2 * a + 2 * t * (1 - t) * top + t ** 2 * b).T, color=RED, lw=.8, alpha=.6, zorder=3)
        ax.scatter(*at[h], s=13, facecolor="white", edgecolor=RED, linewidth=1.1, zorder=4)
    for b in BUYERS:
        ax.scatter(*at[b], s=22, marker="D", color="black", edgecolor="white", linewidth=.5, zorder=5)
    # hosts with three or more buyers, and the buyers themselves
    label = {"JPN": (36, 2), "KOR": (14, 17), "SGP": (-31, -5), "CHE": (-58, 0), "NOR": (-34, 7), "SWE": (24, 15), "KEN": (27, -16), "GHA": (-22, -18), "SEN": (-34, -5), "ZMB": (-30, -9), "MNG": (5, 25),
             "IDN": (6, -20), "CHL": (-28, 2), "MAR": (-36, 2), "GEO": (8, 27), "THA": (-46, -7), "LAO": (45, 13), "VNM": (47, 1), "KHM": (52, -8)}
    for c, offset in label.items():
        flag(ax, c, at[c], offset, {"KOR": "S. Korea"}.get(c), "black" if c in BUYERS else TEAL[4], 6.8, line=True)
    ax.set_xlim(-2.2, 2.72), ax.set_ylim(-1.08, 1.3), ax.set_aspect("equal"), ax.axis("off")
    keys = [ax.scatter([], [], marker="s", s=44, color=c) for c in shade.values()] + [ax.scatter([], [], marker="D", s=22, color="black"), ax.scatter([], [], s=22, facecolor="white", edgecolor=RED, linewidth=1.2)]
    ax.legend(keys, ["1 buyer", "2", "3", "4", "5 buyers", "Buyer government", "Partner of South Korea"], loc="upper center", ncol=7, bbox_to_anchor=(.5, .02), columnspacing=1, handletextpad=.2, fontsize=7.5)
    save(fig, "figure2")


def figure3():
    t, draws = result("shared_hosts"), result("shared_hosts_draws")
    label = ["Any country", "Size, income, governance", "+ earlier UN projects", "+ trade and distance"]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.3), sharey=True, gridspec_kw={"wspace": .08})
    for ax, k, title, limits in zip(axes, (2, 3), ("Two or more buyers", "Three or more buyers"), ((9, 36), (-2.2, 16))):
        g, real = t[t.buyers_at_least.eq(k)].reset_index(drop=True), t[t.buyers_at_least.eq(k)].observed.iloc[0]
        for i, r in g.iterrows():
            q = draws[draws.buyers_at_least.eq(k) & draws.lottery.eq(r.lottery)]
            hill(ax, q.value, q.share, i, TEAL[i])
            ax.text(r.low - .025 * (limits[1] - limits[0]), i + .1, f"{r.expected:.0f}", ha="right", va="center", color=TEAL[5])
        interval(ax, g.low, g.high, np.arange(4) + .1)
        ax.scatter(g.expected, np.arange(4) + .1, color=TEAL[5], s=16, zorder=5)
        ax.vlines(real, -.85, 3.45, color=RED, lw=1.8, ls=DOTS, zorder=5), ax.text(real, -.92, f"Real: {real}", color=RED, ha="center", va="bottom")
        ax.set_yticks(np.arange(4) - .25, label), ax.set_ylim(3.6, -1.3), ax.set_xlim(limits), ax.set_title(title), grid(ax, "x"), ax.tick_params(length=0), ax.spines["left"].set_visible(False)
    fig.supxlabel("Number of host countries", fontsize=9, y=-.03)
    save(fig, "figure3")


def figure4():
    d = hosts[hosts.annex_i.eq(0)].assign(buyers=lambda x: x.host.map(buyers_of).fillna(0).astype(int))
    place = {"CHN": (0, 13), "IND": (0, 12), "BRA": (0, 12), "ZAF": (30, -11), "KEN": (0, 13), "ZMB": (-32, 0), "MNG": (-12, 12), "GHA": (6, -12), "SEN": (36, 0), "IDN": (0, 12),
             "VNM": (10, 12), "MEX": (0, 12), "GEO": (-32, 0), "ARG": (-10, 12)}
    shift = np.where(d.host.isin(place), 0, np.random.default_rng(1).uniform(-.17, .17, len(d)))
    x, y = np.log10(d.un_projects + 1), d.buyers + shift
    shade = [TEAL[0], *TEAL[:4], TEAL[5]]
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for k in range(0, 6, 2):
        ax.axhspan(k - .5, k + .5, color="#F6F8F6", lw=0, zorder=0)
    ax.scatter(x, y, s=[46 if h in place else 24 for h in d.host], color=[RED if h == "CHN" else "#C4C4C4" if n == 0 else shade[n] for h, n in zip(d.host, d.buyers)], edgecolor="white", linewidth=.5, zorder=3)
    for h, a, b in zip(d.host, x, y):
        if h in place:
            flag(ax, h, (a, b), place[h], color=RED if h == "CHN" else TEAL[5], size=8.5)
    ax.set_xticks(np.log10(np.array([0, 1, 10, 100, 1000]) + 1), ["0", "1", "10", "100", "1,000"]), ax.set_yticks(range(6)), ax.set_ylim(-.5, 5.7), ax.set_xlim(-.15, 3.9)
    ax.set_xlabel("UN carbon projects registered before 2020 (log scale)"), ax.set_ylabel("Buyer governments today"), ax.tick_params(length=0), ax.spines["left"].set_visible(False)
    save(fig, "figure4")


def figure5():
    t, draws = result("ties"), result("ties_draws")
    label = {"closeness": "Closer on the map", "log_trade": "More trade", "fuel_rank": "More fuel imports", "log_aid": "More aid", "un_votes": "Votes alike in the UN"}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.4), gridspec_kw={"wspace": .5, "width_ratios": [1.5, 1]})
    g = t[t.lottery.eq("popular")].set_index("tie").loc[list(label)]
    outside = (g.observed > g.high) | (g.observed < g.low)
    for i, name in enumerate(label):
        q = draws[draws.tie.eq(name) & draws.lottery.eq("popular")]
        hill(axes[0], q.value, q.share, i, TEAL[1], .62, .004)
    interval(axes[0], g.low, g.high, np.arange(5) + .1)
    axes[0].scatter(g.observed, np.arange(5) + .1, marker="D", color=[RED if o else "white" for o in outside], edgecolor=RED, linewidth=1.2, s=36, zorder=6)
    axes[0].axvline(.5, color=GRAY, lw=1, ls=DOTS, zorder=1)
    axes[0].set_yticks(np.arange(5) - .15, label.values()), axes[0].set_ylim(4.5, -.8), axes[0].set_xlim(.42, .72), axes[0].set_xticks([.5, .6, .7]), axes[0].set_title("Rank of chosen partners"), axes[0].set_xlabel("0.5 = middle of all candidates")
    g = t[t.tie.eq("old_tie")].set_index("lottery").loc[["plain", "popular"]]
    for i, name in enumerate(g.index):
        q = draws[draws.tie.eq("old_tie") & draws.lottery.eq(name)]
        hill(axes[1], q.value, q.share, i, TEAL[2 * i + 1])
    interval(axes[1], g.low, g.high, np.arange(2) + .06)
    axes[1].vlines(g.observed.iloc[0], -.8, 1.3, color=RED, lw=1.8, ls=DOTS, zorder=5)
    axes[1].text(g.observed.iloc[0], -.83, f"Real: {g.observed.iloc[0]:.0f} of {g.agreements.iloc[0]}", color=RED, ha="center", va="bottom")
    axes[1].set_yticks([-.3, .7], ["Plain", "Swapping"]), axes[1].set_ylim(1.35, -1.05), axes[1].set_xlim(2, 32), axes[1].set_title("Old UN partners"), axes[1].set_xlabel("New agreements")
    for ax in axes:
        grid(ax, "x"), ax.tick_params(length=0), ax.spines["left"].set_visible(False)
    keys = [plt.Rectangle((0, 0), 1, 1, color=TEAL[1])] + [plt.Line2D([], [], color=c, markeredgecolor=RED, marker="D", ls="") for c in (RED, "white")]
    fig.legend(keys, ["Lotteries", "Real, outside 95%", "Real, inside 95%"], loc="lower center", ncol=3, bbox_to_anchor=(.45, -.12))
    save(fig, "figure5")


def figure6():
    t, draws, real = result("copying_simulated"), result("copying_draws"), result("copying_real").odds[0]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.4), sharey=True, gridspec_kw={"wspace": .06, "width_ratios": [5, 3.2]})
    rng = np.random.default_rng(1)
    for ax, g, colors, title, ticks, name in ((axes[0], t[t.copying.eq(0)], TEAL[:5], "Nobody copies", ["none", "small", "medium", "large", "very large"], "Hidden appeal of some hosts"),
                                              (axes[1], t[t.copying.gt(0)], ["#E3A9A9", "#CB6464", RED], "Governments do copy", ["weak", "medium", "strong"], "Strength of copying")):
        for i, (r, color) in enumerate(zip(g.itertuples(), colors)):
            v = draws[draws.hidden_appeal.eq(r.hidden_appeal) & draws.copying.eq(r.copying)].odds
            ax.scatter(i + rng.uniform(-.27, .27, len(v)), v, s=6, color=color, alpha=.55, lw=0, zorder=2)
        x = np.arange(len(g))
        ax.errorbar(x, g.odds, yerr=[g.odds - g.low, g.high - g.odds], fmt="o", color=TEAL[5], ms=5, elinewidth=1.3, capsize=4, capthick=1.3, zorder=4)
        ax.axhline(real, color=RED, lw=1.8, ls=DOTS, zorder=3), ax.axhline(1, color=GRAY, lw=1, ls=DOTS, zorder=1)
        ax.set_yscale("log"), ax.set_yticks([.5, 1, 2, 4], ["0.5", "1", "2", "4"]), ax.minorticks_off(), ax.set_ylim(.5, 4.6)
        ax.set_xticks(x, ticks), ax.set_xlabel(name), ax.set_title(title), ax.set_xlim(-.55, len(g) - .45), grid(ax), ax.tick_params(length=0), ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Odds per earlier buyer"), axes[0].text(-.45, real * 1.06, f"Real: {real:.1f}", color=RED)
    save(fig, "figure6")


def table1():
    fuel, korea, rows = read("korea_fuel").set_index("host").share, agreements[agreements.buyer.eq("KOR")].sort_values("date"), []
    for r in korea.itertuples():
        others = agreements[agreements.host.eq(r.host) & agreements.buyer.ne("KOR")].sort_values("date")
        listed = lambda d: ", ".join(NAMES[b] for b in d.buyer) or "–"
        rows.append({"Host": NAMES[r.host], "Korea signed": r.date[:4], "Already there": listed(others[others.date < r.date]), "Came later": listed(others[others.date >= r.date]),
                     "Old UN projects": int(hosts.set_index("host").un_projects[r.host]), "Share of fuel (%)": round(100 * fuel.get(r.host, 0), 1)})
    pd.DataFrame(rows).to_csv(RESULTS / "table1.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    for make in (figure1, figure2, figure3, figure4, figure5, figure6, table1):
        make()
