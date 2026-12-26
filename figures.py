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

RED, NAVY, GRAY, LIGHT, GRID = "#B22222", "#244668", "#6E6E6E", "#A6A6A6", "#E5E5E5"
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


def interval(ax, low, high, y, color=GRAY):
    low, high = np.asarray(low, float), np.asarray(high, float)
    ax.errorbar((low + high) / 2, y, xerr=(high - low) / 2, fmt="none", ecolor=color, elinewidth=1.4, capsize=3.5, capthick=1.4, zorder=2)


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


def figure2():
    shade = {1: "#B5D1AE", 2: "#80AE9A", 3: "#568B87", 4: "#326B77", 5: "#122740"}
    borders = json.loads((HERE / "data/borders.json").read_text("utf-8"))
    at = {r.host: equal_earth(r.lon, r.lat) for r in hosts.dropna(subset=["lon"]).itertuples()} | {b: equal_earth(*HOME[b]) for b in BUYERS}
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.add_collection(PolyCollection([np.column_stack(equal_earth(*np.array(p).T)) for _, p in borders], facecolors=[shade.get(buyers_of.get(c, 0), "#F0F0F0") for c, _ in borders],
                                     edgecolors="white", linewidths=.3))
    for h in sorted(set(buyers_of.index) - {c for c, _ in borders} | {"FJI", "VUT"}):      # islands too small for the map
        ax.scatter(*at[h], s=12, color=shade[buyers_of[h]], edgecolor=GRAY, linewidth=.4, zorder=3)
    for h in agreements[agreements.buyer.eq("KOR")].host:
        ax.scatter(*at[h], s=13, facecolor="white", edgecolor=RED, linewidth=1.1, zorder=4)
    for b in BUYERS:
        ax.scatter(*at[b], s=18, marker="D", color="black", edgecolor="white", linewidth=.4, zorder=5)
    # hosts with three or more buyers, and the buyers themselves
    label = {"JPN": (36, 2), "KOR": (12, 16), "SGP": (-31, -5), "CHE": (-58, 0), "NOR": (-34, 7), "SWE": (24, 15), "KEN": (27, -16), "GHA": (-22, -18), "SEN": (-34, -5), "ZMB": (-30, -9), "MNG": (16, 23),
             "IDN": (6, -20), "CHL": (-28, 2), "MAR": (-36, 2), "GEO": (17, 25), "THA": (-47, -6), "LAO": (44, 12), "VNM": (46, 2), "KHM": (52, -8)}
    for c, offset in label.items():
        flag(ax, c, at[c], offset, {"KOR": "S. Korea"}.get(c), "black" if c in BUYERS else NAVY, 6.5, line=True)
    ax.set_xlim(-2.45, 2.75), ax.set_ylim(-1.1, 1.32), ax.set_aspect("equal"), ax.axis("off")
    for k, c in shade.items():
        ax.scatter([], [], marker="s", s=40, color=c, label=f"{k} buyer{'s' if k > 1 else ''}")
    ax.scatter([], [], marker="D", s=20, color="black", label="Buyer government"), ax.scatter([], [], s=20, facecolor="white", edgecolor=RED, linewidth=1.2, label="Partner of South Korea")
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(.5, -.2), columnspacing=1.4, handletextpad=.4)
    save(fig, "figure2")


def figure3():
    t = result("shared_hosts")
    label = ["Any country", "Size, income, governance", "+ earlier UN projects", "+ trade and distance"]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), sharey=True, gridspec_kw={"wspace": .1})
    for ax, k, title, limits in zip(axes, (2, 3), ("Two or more buyers", "Three or more buyers"), ((10, 35), (-1, 15))):
        g, y = t[t.buyers_at_least.eq(k)], np.arange(4)
        interval(ax, g.low, g.high, y), ax.scatter(g.expected, y, color=GRAY, s=28, zorder=3)
        real = g.observed.iloc[0]
        ax.vlines(real, -.45, 3.5, color=RED, lw=1.8), ax.text(real, -.55, f"Real: {real}", color=RED, ha="center", va="bottom")
        for i, v in enumerate(g.expected):
            ax.text(v, i + .18, f"{v:.0f}", ha="center", va="top", fontsize=7.5, color=GRAY)
        ax.set_yticks(y, label), ax.set_ylim(3.6, -1.05), ax.set_xlim(limits), ax.set_title(title), grid(ax, "x"), ax.tick_params(axis="y", length=0)
    fig.supxlabel("Number of host countries", fontsize=9, y=-.07)
    save(fig, "figure3")


def figure4():
    d = hosts[hosts.annex_i.eq(0)].assign(buyers=lambda x: x.host.map(buyers_of).fillna(0))
    place = {"CHN": (0, 10), "IND": (0, 10), "BRA": (0, 10), "ZAF": (30, -10), "KEN": (0, 10), "ZMB": (-28, 0), "MNG": (-8, 10), "GHA": (6, -11), "SEN": (30, 5), "IDN": (0, 10),
             "VNM": (8, 10), "MEX": (0, 10), "GEO": (-28, 0), "ARG": (-6, 10)}
    shift = np.where(d.host.isin(place), 0, np.random.default_rng(1).uniform(-.16, .16, len(d)))
    x, y = np.log10(d.un_projects + 1), d.buyers + shift
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.scatter(x, y, s=16, color=[RED if h == "CHN" else NAVY if h in place else LIGHT for h in d.host], edgecolor="white", linewidth=.3, zorder=3)
    for h, a, b in zip(d.host, x, y):
        if h in place:
            flag(ax, h, (a, b), place[h], color=RED if h == "CHN" else NAVY)
    ax.set_xticks(np.log10(np.array([0, 1, 10, 100, 1000]) + 1), ["0", "1", "10", "100", "1,000"]), ax.set_yticks(range(6)), ax.set_ylim(-.5, 5.7), ax.set_xlim(-.15, 3.85)
    ax.set_xlabel("UN carbon projects registered before 2020 (log scale)"), ax.set_ylabel("Buyer governments today"), grid(ax)
    save(fig, "figure4")


def figure5():
    t = result("ties")
    label = {"closeness": "Closer on the map", "log_trade": "More trade", "fuel_rank": "More fuel imports", "log_aid": "More aid", "un_votes": "Votes alike in the UN"}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw={"wspace": .5, "width_ratios": [1.45, 1]})
    g, y = t[t.lottery.eq("popular")].set_index("tie").loc[list(label)], np.arange(5)
    interval(axes[0], g.low, g.high, y)
    axes[0].scatter(g.observed, y, color=[RED if o > h or o < l else GRAY for o, l, h in zip(g.observed, g.low, g.high)], s=34, zorder=3)
    axes[0].set_yticks(y, label.values()), axes[0].set_ylim(4.6, -.6), axes[0].set_xlim(.4, .75), axes[0].set_title("Position of chosen partners"), axes[0].set_xlabel("0.5 = middle of all candidates")
    g = t[t.tie.eq("old_tie")].set_index("lottery").loc[["plain", "popular"]]
    interval(axes[1], g.low, g.high, [0, 1]), axes[1].vlines(g.observed, -.25, 1.5, color=RED, lw=1.8)
    axes[1].text(g.observed.iloc[0], -.3, f"Real: {g.observed.iloc[0]:.0f} of {g.agreements.iloc[0]}", color=RED, ha="center", va="bottom")
    axes[1].set_yticks([0, 1], ["Plain lottery", "Popular hosts"]), axes[1].set_ylim(1.6, -.65), axes[1].set_xlim(0, 32), axes[1].set_title("Old UN partners"), axes[1].set_xlabel("New agreements")
    for ax in axes:
        grid(ax, "x"), ax.tick_params(axis="y", length=0)
    handles = [plt.errorbar([], [], xerr=[], color=GRAY, elinewidth=1.4, capsize=3.5, fmt="none", label="95% of lotteries")] + [plt.Line2D([], [], color=c, marker="o", ls="", label=s) for c, s in ((RED, "Real, outside"), (GRAY, "Real, inside"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.45, -.2))
    save(fig, "figure5")


def figure6():
    t, real = result("copying_simulated"), result("copying_real").odds[0]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), sharey=True, gridspec_kw={"wspace": .08, "width_ratios": [5, 3.4]})
    for ax, g, color, title, ticks, name in ((axes[0], t[t.copying.eq(0)], NAVY, "Nobody copies", ["none", "small", "medium", "large", "very large"], "Hidden appeal of some hosts"),
                                             (axes[1], t[t.copying.gt(0)], RED, "Governments do copy", ["weak", "medium", "strong"], "Strength of copying")):
        x = np.arange(len(g))
        ax.axhline(1, color=GRAY, lw=.7), ax.axhline(real, color="black", lw=1.2)
        ax.errorbar(x, g.odds, yerr=[g.odds - g.low, g.high - g.odds], fmt="o", color=color, ms=5.5, elinewidth=1.4, capsize=3.5, capthick=1.4, zorder=3)
        ax.set_yscale("log"), ax.set_yticks([.5, 1, 2, 4], ["0.5", "1", "2", "4"]), ax.minorticks_off(), ax.set_ylim(.5, 4)
        ax.set_xticks(x, ticks), ax.set_xlabel(name), ax.set_title(title), ax.set_xlim(-.5, len(g) - .5), grid(ax)
    axes[0].set_ylabel("Odds per earlier buyer"), axes[0].text(-.42, real * 1.06, f"Real data: {real:.1f}")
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
