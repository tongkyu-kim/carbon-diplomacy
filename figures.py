"""Figures 1 to 7 and Table 1. Run analysis.py first."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea

from analysis import BUYERS, HERE, RESULTS, agreements, hosts, pairs, read

RED, NAVY, GRAY, LIGHT, GRID = "#B22222", "#244668", "#6E6E6E", "#A6A6A6", "#E8E8E8"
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


def hill(ax, value, share, y, color, height=.72):
    """Distribution of the draws, standing on the line y (the y axis points down)."""
    ax.bar(value, -height * share / share.max(), bottom=y, width=.86, color=color, zorder=2)


def flag(ax, code, xy, offset, name=None, color="black", size=7.5, line=False):
    """Flag and country name, `offset` points away from xy."""
    image = plt.imread(HERE / f"data/flags/{code}.png")[..., :3].copy()
    image[:2], image[-2:], image[:, :2], image[:, -2:] = .6, .6, .6, .6
    box = HPacker(children=[OffsetImage(image, zoom=1.35 * size / image.shape[1]), TextArea(name or NAMES[code], textprops={"color": color, "fontsize": size})], pad=0, sep=2.5, align="center")
    ax.add_artist(AnnotationBbox(box, xy, offset, boxcoords="offset points", frameon=False, pad=.1, zorder=6, arrowprops={"arrowstyle": "-", "lw": .5, "color": GRAY, "shrinkA": 0, "shrinkB": 1} if line else None))


def figure1():
    d = read("credits_used_mt").query("year >= 2009")
    fig, ax = plt.subplots(figsize=(6.2, 3))
    base = 0
    for column, color, label, y in (("country_known", NAVY, "Country of the user known", 130), ("name_only", LIGHT, "Name, but no clear country", 145), ("no_name", RED, "No user name", 160)):
        ax.bar(d.year, d[column], bottom=base, color=color, zorder=2)
        ax.text(2008.6, y, label, color=GRAY if color == LIGHT else color)
        base = base + d[column]
    ax.set_ylabel("Credits used (Mt CO$_2$e)"), ax.set_xticks(range(2010, 2027, 4)), grid(ax)
    save(fig, "figure1")


def equal_earth(lon, lat):
    a = (1.340264, -.081106, .000893, .003796)
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(np.radians(lat)))
    return 2 * np.sqrt(3) * np.radians(lon) * np.cos(t) / (3 * (9 * a[3] * t ** 8 + 7 * a[2] * t ** 6 + 3 * a[1] * t ** 2 + a[0])), a[3] * t ** 9 + a[2] * t ** 7 + a[1] * t ** 3 + a[0] * t


# Figure 2: distance in points between a country and its flag and name
MAJOR = {"JPN": (36, 2), "KOR": (14, 17), "SGP": (-32, -6), "CHE": (-50, 0), "NOR": (-34, 7), "SWE": (24, 15), "KEN": (30, -14), "GHA": (-22, -18), "SEN": (-34, -5), "ZMB": (-32, -9), "MNG": (4, 24), "IDN": (6, -20),
         "CHL": (-28, 2), "MAR": (-36, 2), "GEO": (15, 29), "THA": (-46, -9), "LAO": (45, 13), "VNM": (47, 1), "KHM": (52, -8), "CHN": (-6, 2), "IND": (1, -4), "BRA": (-3, 9)}
# Figure 3: longitude and latitude at which each name stands
NAMED = {"MEX": (-103, 24), "CRI": (-105, 10), "PAN": (-99, 5), "COL": (-95, 0), "PER": (-92, -10), "BOL": (-65, -18.8), "PRY": (-88, -24), "CHL": (-86, -34), "URY": (-37, -36), "BRA": (-51, -9), "DOM": (-54, 24),
         "DMA": (-46, 19), "SEN": (-30, 13), "CIV": (-25, 4), "GHA": (-10, -1), "BEN": (-6, -6.5), "GAB": (-4, -12), "MAR": (-22, 35), "TUN": (10, 28.5), "JOR": (17, 23.5), "ETH": (40, 8.5), "RWA": (18, -4), "ZMB": (13, -17),
         "KEN": (51, -2), "TZA": (53, -8.5), "MWI": (48, -14), "MDV": (61, 3), "ARE": (59, 9.5), "OMN": (62, 15.5), "SAU": (43, 21), "PAK": (55, 28.5), "UZB": (52, 33), "AZE": (48, 37.5), "ISL": (-38, 63), "NOR": (-9, 70),
         "SWE": (24, 71), "CHE": (-12, 46), "MDA": (13, 52), "UKR": (38, 58.3), "GEO": (56, 63.5), "KAZ": (69, 54.7), "MNG": (105, 52.3), "KGZ": (95, 40.5), "NPL": (96, 35.5), "BTN": (101, 31), "BGD": (107, 27), "MMR": (87, 15.5),
         "IND": (78, 22), "LKA": (87, 4), "MYS": (87, -1.5), "SGP": (88, -7), "IDN": (107, -12), "LAO": (131, 26.5), "VNM": (135, 21.5), "THA": (87, 10), "PHL": (141, 15.5), "KHM": (141, 10.5), "PLW": (149, 6), "PNG": (142, -16),
         "VUT": (160, -23), "FJI": (177, -12), "KOR": (135, 46), "JPN": (155, 37)}
SHORT = {"DOM": "Dominican Rep.", "ARE": "UAE"}


def world():
    """Host countries by number of buyers, with the buyers and South Korea's partners."""
    shade = dict(zip(range(1, 6), [*TEAL[:4], TEAL[5]]))
    borders = json.loads((HERE / "data/borders.json").read_text("utf-8"))
    at = {r.host: equal_earth(r.lon, r.lat) for r in hosts.dropna(subset=["lon"]).itertuples()} | {b: equal_earth(*HOME[b]) for b in BUYERS} | {"CHN": equal_earth(103, 34), "IND": equal_earth(79, 22)}
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.add_collection(PolyCollection([np.column_stack(equal_earth(*np.array(p).T)) for _, p in borders], facecolors=[shade.get(buyers_of.get(c, 0), "#EBEBEB") for c, _ in borders],
                                     edgecolors="white", linewidths=.35))
    for h in sorted(set(buyers_of.index) - {c for c, _ in borders} | {"FJI", "VUT"}):      # islands too small for the map
        ax.scatter(*at[h], s=13, color=shade[buyers_of[h]], edgecolor=GRAY, linewidth=.4, zorder=3)
    for h in agreements[agreements.buyer.eq("KOR")].host:
        ax.scatter(*(equal_earth(77.2, 28.6) if h == "IND" else at[h]), s=11, facecolor="white", edgecolor=RED, linewidth=1, zorder=7)
    for b in BUYERS:
        ax.scatter(*at[b], s=18, marker="D", color="black", edgecolor="white", linewidth=.5, zorder=7)
    ax.set_xlim(-2.05, 2.72), ax.set_ylim(-1.08, 1.33), ax.set_aspect("equal"), ax.axis("off")
    keys = [ax.scatter([], [], marker="s", s=44, color=c) for c in shade.values()] + [ax.scatter([], [], marker="D", s=22, color="black"), ax.scatter([], [], s=22, facecolor="white", edgecolor=RED, linewidth=1.2)]
    ax.legend(keys, ["1 buyer", "2", "3", "4", "5 buyers", "Buyer government", "Partner of South Korea"], loc="upper center", ncol=7, bbox_to_anchor=(.5, .02), columnspacing=1, handletextpad=.2, fontsize=7.5)
    return fig, ax, at


def figure2():
    fig, ax, at = world()
    for c, offset in MAJOR.items():
        inside = c in ("CHN", "IND", "BRA")
        flag(ax, c, at[c], offset, {"KOR": "S. Korea"}.get(c), "black" if c in BUYERS or c == "CHN" else TEAL[5], 7, line=not inside)
    save(fig, "figure2")


def figure3():
    fig, ax, at = world()
    for c, place in NAMED.items():
        xy = equal_earth(*place)
        if c not in ("BRA", "IND", "MEX", "KAZ", "MNG", "ETH", "SAU", "BOL"):
            ax.plot(*zip(at[c], xy), color=GRAY, lw=.4, zorder=3)
        ax.text(*xy, SHORT.get(c, NAMES[c]), fontsize=6, color="black" if c in BUYERS else TEAL[5], ha="center", va="center", zorder=6, bbox={"facecolor": "white", "alpha": .8, "lw": 0, "pad": .7})
    save(fig, "figure3")


def figure4():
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
    save(fig, "figure4")


def figure5():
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
    save(fig, "figure5")


def figure6():
    t = result("ties")
    label = {"closeness": "Closer on the map", "log_trade": "More trade", "fuel_rank": "More fuel imports", "log_aid": "More aid", "un_votes": "Votes alike in the UN"}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw={"wspace": .5, "width_ratios": [1.45, 1]})
    g, y = t[t.lottery.eq("popular")].set_index("tie").loc[list(label)], np.arange(5)
    interval(axes[0], g.low, g.high, y, GRAY)
    axes[0].scatter(g.observed, y, color=[RED if o > h or o < l else GRAY for o, l, h in zip(g.observed, g.low, g.high)], s=34, zorder=3)
    axes[0].set_yticks(y, label.values()), axes[0].set_ylim(4.6, -.6), axes[0].set_xlim(.4, .75), axes[0].set_title("Position of chosen partners"), axes[0].set_xlabel("0.5 = middle of all candidates")
    g = t[t.tie.eq("old_tie")].set_index("lottery").loc[["plain", "popular"]]
    interval(axes[1], g.low, g.high, [0, 1], GRAY), axes[1].vlines(g.observed, -.25, 1.5, color=RED, lw=1.8, ls=DOTS)
    axes[1].text(g.observed.iloc[0], -.3, f"Real: {g.observed.iloc[0]:.0f} of {g.agreements.iloc[0]}", color=RED, ha="center", va="bottom")
    axes[1].set_yticks([0, 1], ["Plain lottery", "Popular hosts"]), axes[1].set_ylim(1.6, -.65), axes[1].set_xlim(0, 32), axes[1].set_title("Old UN partners"), axes[1].set_xlabel("New agreements")
    for ax in axes:
        grid(ax, "x"), ax.tick_params(axis="y", length=0)
    handles = [plt.errorbar([], [], xerr=[], color=GRAY, elinewidth=1.4, capsize=3.5, fmt="none", label="95% of lotteries")] + [plt.Line2D([], [], color=c, marker="o", ls="", label=s) for c, s in ((RED, "Real, outside"), (GRAY, "Real, inside"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.45, -.2))
    save(fig, "figure6")


def figure7():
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
    save(fig, "figure7")


def table1():
    fuel, korea, rows = read("korea_fuel").set_index("host").share, agreements[agreements.buyer.eq("KOR")].sort_values("date"), []
    for r in korea.itertuples():
        others = agreements[agreements.host.eq(r.host) & agreements.buyer.ne("KOR")].sort_values("date")
        listed = lambda d: ", ".join(NAMES[b] for b in d.buyer) or "–"
        rows.append({"Host": NAMES[r.host], "Korea signed": r.date[:4], "Already there": listed(others[others.date < r.date]), "Came later": listed(others[others.date >= r.date]),
                     "Old UN projects": int(hosts.set_index("host").un_projects[r.host]), "Share of fuel (%)": round(100 * fuel.get(r.host, 0), 1)})
    pd.DataFrame(rows).to_csv(RESULTS / "table1.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    for make in (figure1, figure2, figure3, figure4, figure5, figure6, figure7, table1):
        make()
