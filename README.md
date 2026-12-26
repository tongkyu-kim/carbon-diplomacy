# Geography of Carbon Diplomacy

Data and code for the blog post "Geography of Carbon Diplomacy: Why do governments keep choosing the same countries?"

## Run

Python 3.12 or later.

```
pip install -r requirements.txt
python analysis.py
python figures.py
```

`analysis.py` takes about one to two minutes on eight cores. Everything is written to `results/`.

| Output | Made by | Content |
|---|---|---|
| `figure1` | `figures.py` | Voluntary credits used, by what is known about the user |
| `figure2`, `figure3`, `table1` | `figures.py` | Host countries and South Korea's partners |
| `figure4`, `shared_hosts` | `analysis.py`, `figures.py` | Shared hosts against lotteries |
| `figure5` | `figures.py` | Old UN projects and buyers today |
| `figure6`, `ties` | `analysis.py`, `figures.py` | Distance, trade, fuel, aid, votes, old UN partners |
| `figure7`, `copying_*` | `analysis.py`, `figures.py` | Earlier buyers, real and simulated |

Files ending in `_draws` hold the distribution of the simulated draws.

`methods.py` holds the lotteries and the conditional logit.

## Data

`data/` contains derived data as of 26 December 2026. The original files are available from the sources below.

| File | Content | Source |
|---|---|---|
| `agreements.csv` | 109 pairs of buyer and host, with the first public date found | UNEP Copenhagen Climate Centre, Article 6 Pipeline and archived versions; Global Environment Centre Foundation for Japan |
| `hosts.csv` | Year of joining the Paris Agreement; GDP, income and governance, mean 2015 to 2019; UN (CDM) projects registered before 2020 | UN Treaty Collection; World Bank; UNEP Copenhagen Climate Centre, CDM Pipeline |
| `pairs.csv` | Trade, aid, UN voting and fuel imports, 2015 to 2019; closeness (minus log distance); earlier CDM buyer | CEPII Gravity; OECD; Bailey, Strezhnev and Voeten; UN Comtrade; CDM Pipeline |
| `credits_used_mt.csv` | Credits used per year, million tonnes | Berkeley Voluntary Registry Offsets Database; CarbonPlan OffsetsDB (Cercarbono); names matched to the GLEIF register |
| `korea_fuel.csv` | Shares in South Korea's fuel imports (HS 27), 2015 to 2019 | UN Comtrade |
| `borders.json`, `flags/` | Map outlines, 1:110m; flags | Natural Earth; Flagpedia (both public domain) |

`fuel_rank` is a rank, because UN Comtrade limits redistribution of its values. Records of individual credit users are not included, since some name private persons.

An agreement is any public step between two governments, from a memorandum to an implementation agreement. Dates are reliable to the year.

## License

Code: MIT. Data remain under the terms of their sources.

## Citation

Kim, T. (2026). *carbon-diplomacy: Data and code for "Geography of Carbon Diplomacy"* [Computer software]. GitHub. https://github.com/tongkyu-kim/carbon-diplomacy
