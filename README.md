# Geography of Carbon Diplomacy

Data and code for the blog post "Geography of Carbon Diplomacy: Why do governments keep choosing the same countries?"

## Run

Python 3.12 or later.

```
pip install -r requirements.txt
python analysis.py
```

It takes about five minutes on twelve cores and writes to `results/`. `python checks.py` repeats the main results in other ways (exact counting, enumeration, worlds in which the null is true) and takes about two minutes.

`APPENDIX.md` explains each lottery and simulation, the checks and their limits.

| Output | Content | In the post |
|---|---|---|
| `shared_hosts` | Hosts with several buyers, real and in four lotteries | Figure 3 |
| `ties` | Distance, trade, fuel, aid, votes and old UN partners, real and in two lotteries | Figure 5 |
| `copying_real`, `copying_simulated` | Odds per earlier buyer and shared hosts, real and in simulated worlds | Figure 6 |

Files ending in `_draws` hold the distribution of the simulated draws. The other figures and tables show the data directly. The code that draws them is not included.

`methods.py` holds the lotteries and the conditional logit. `checks_*` are written by `checks.py`.

## Data

`data/` contains derived data as of 26 December 2026. The original files are available from the sources below.

| File | Content | Source |
|---|---|---|
| `agreements.csv` | 109 pairs of buyer and host, with the first public date found; `implementation` marks implementation agreements | UNEP Copenhagen Climate Centre, Article 6 Pipeline and archived versions; Global Environment Centre Foundation for Japan |
| `hosts.csv` | Year of joining the Paris Agreement; GDP, income and governance, mean 2015 to 2019; UN (CDM) projects registered before 2020; coordinates | UN Treaty Collection; World Bank; UNEP Copenhagen Climate Centre, CDM Pipeline |
| `pairs.csv` | Trade, aid, UN voting and fuel imports, 2015 to 2019; closeness (minus log distance); earlier CDM buyer | CEPII Gravity; OECD; Bailey, Strezhnev and Voeten; UN Comtrade; CDM Pipeline |
| `credits_used_mt.csv` | Credits used per year, million tonnes | Berkeley Voluntary Registry Offsets Database; CarbonPlan OffsetsDB (Cercarbono); names matched to the GLEIF register |
| `korea_fuel.csv` | Shares in South Korea's fuel imports (HS 27), 2015 to 2019 | UN Comtrade |
| `forecast_2026-12-26.csv` | Ranking of possible new partners for each buyer (Table 2), fixed on 26 December 2026 and not edited since. Not recomputed here | Conditional logit on the 92 agreements since 2020 |

`fuel_rank` is a rank, because UN Comtrade limits redistribution of its values. Records of individual credit users are not included, since some name private persons.

An agreement is any public step between two governments, from a memorandum to an implementation agreement. Dates are reliable to the year.

## License

Code: MIT. Data remain under the terms of their sources.

## Citation

Kim, T. (2026). *carbon-diplomacy: Data and code for "Geography of Carbon Diplomacy"* [Computer software]. GitHub. https://github.com/tongkyu-kim/carbon-diplomacy
