# Technical appendix

What each lottery and simulation does, whether the code does it, and what follows from it. `analysis.py` holds the analysis, `methods.py` the samplers and the estimator, and `checks.py` the independent checks. All results are exploratory.

## Setup

Buyers *b*: Japan, Singapore, Switzerland, South Korea, Norway, Sweden. An agreement *A*(*b*,*h*) = 1 if buyer and host have taken any public step. Buyer *b* has *n*(*b*) agreements; there are 109, of which 92 date from 2020 or later. The other 17 are partners of Japan's older scheme.

Candidates are the parties to the Paris Agreement without the six buyers (188), minus seven without data on income, trade or governance (none has an agreement): **181 hosts, including 36 developed ones**. Agreements among the six buyers are left out.

*T*(*k*) is the number of hosts with at least *k* buyers.

## 1. Plain lottery

- **Name.** Null model with fixed row sums and equiprobable columns (Gotelli, 2000); the fixed row model for bipartite networks (Neal et al., 2021).
- **Question and null.** Do the six meet more often than buyers that choose independently and evenly? H0: each buyer's partners are a simple random sample of *n*(*b*) of the 181 hosts, independent across buyers.
- **Preserved / random.** Number of agreements per buyer / everything else, including the popularity of hosts.
- **Formula.** P(*A*(*b*,*h*) = 1) = *n*(*b*)/181. The buyers of a host follow a Poisson-binomial distribution, so E[*T*(*k*)] is exact.
- **Uncertainty.** 20,000 draws; 2.5% and 97.5% quantiles; two-sided p = 2 min(tails), each tail (1 + count)/(1 + draws) (Phipson & Smyth, 2010).
- **Permits.** The crowd is not an accident of six governments with many agreements each. Nothing about why.

Other definitions (exact expectation; since 2020 Japan cannot choose its 17 earlier partners again):

| Definition | Agreements | At least | Observed | Expected |
|---|---|---|---|---|
| all | 109 | 2 | 32 | 20.25 |
| all | 109 | 3 | 13 | 2.53 |
| without Japan | 77 | 2 | 20 | 10.51 |
| without Japan | 77 | 3 | 7 | 0.82 |
| since 2020 | 92 | 2 | 28 | 15.08 |
| since 2020 | 92 | 3 | 8 | 1.62 |
| implementation agreements | 46 | 2 | 12 | 4.01 |
| implementation agreements | 46 | 3 | 4 | 0.18 |

## 2. Attractiveness lottery

- **Name.** Conditional Poisson sampling, also called maximum entropy sampling (Chen et al., 1994), with weights from a conditional logit with several choices per set (Gail et al., 1981).
- **Question and null.** Would independent choices on *observed* host traits produce the crowd? H0: buyer *b* chooses the set *S* with probability proportional to the product over *h* in *S* of exp(*x*(*b*,*h*)'β).
- **Implementation.** For buyer *b*, β is estimated from the other five buyers (strata: buyers). Sets are drawn exactly by dynamic programming over the elementary symmetric polynomials of the weights.
- **Same distribution for estimation and sampling.** The conditional logit assumes set probabilities proportional to the product of weights. Weighted sampling one country at a time does not give them: with weights 8, 4, 2, 1, 1, 0.5 and three draws, the first is included with probability 0.860 here and 0.932 sequentially, the last 0.183 and 0.154. The sampler matches full enumeration of all 20 sets (largest error 0.0006 in 400,000 draws).
- **Preserved / random.** Agreements per buyer, and on average the pull of traits / the hosts.
- **Coefficient uncertainty.** β is drawn 400 times from a normal distribution with the host-clustered covariance, 50 lotteries each. The range is therefore predictive.
- **Dependence from leaving one buyer out.** The weights of one buyer use the choices of the other five, which are part of the crowd, and the six sets of weights share data. The range is then not an exact null distribution. So the whole procedure, estimation included, was repeated in 500 worlds in which H0 is true (parametric bootstrap; Davison & Hinkley, 1997). The gap between observed and expected *T* is centered near zero there (-0.28 for *T*(2), -0.06 for *T*(3), all traits), and the calibrated p-value (one-sided) is the share of these worlds with a gap at least as large as the real one.

| Traits | At least | Observed | Exact expected (fixed β) | Expected | 95% range | p | Calibrated p | Developing countries only: observed / expected |
|---|---|---|---|---|---|---|---|---|
| random | 2 | 32 | 20.25 | 20.27 | 15 to 26 | < .001 | exact null | 31 / 22.6 |
| random | 3 | 13 | 2.53 | 2.52 | 0 to 6 | < .001 | exact null | 13 / 3.5 |
| size, income, governance | 2 | 32 | 23.90 | 23.75 | 18 to 29 | .004 | .002 | 31 / 25.5 |
| size, income, governance | 3 | 13 | 5.82 | 5.71 | 2 to 10 | .001 | .002 | 13 / 7.9 |
| plus UN projects | 2 | 32 | 24.49 | 24.40 | 19 to 30 | .008 | .002 | 31 / 25.1 |
| plus UN projects | 3 | 13 | 7.93 | 7.81 | 4 to 12 | .028 | .002 | 13 / 8.1 |
| plus trade, distance | 2 | 32 | 24.26 | 24.15 | 19 to 29 | .007 | .006 | 31 / 25.1 |
| plus trade, distance | 3 | 13 | 8.16 | 7.93 | 4 to 12 | .026 | .012 | 13 / 8.6 |

- **One model for all six buyers,** own choices included, gives 24.4 and 8.4 with all traits. Leaving a buyer out is not what drives the result.
- **Permits.** Observed traits, in this linear form, do not account for the crowd. The rest may be unobserved traits, a wrong functional form, or interdependence. "Explained" means reproduced by a model, not caused.

## 3. Swapping lottery

- **Name.** Fixed degree sequence model, sampled by a swap Markov chain (Rao et al., 1996; Verhelst, 2008; Neal et al., 2021).
- **Question and null.** Given who is active and who is popular, are buyers matched with closer hosts, larger trade partners and so on? H0: every network with the same number of agreements per buyer and per host, and without excluded pairs, is equally likely.
- **Preserved / random.** Both sets of totals / who goes with whom. Only the 92 agreements since 2020 move. Japan's earlier partners are excluded for Japan. Aid: aid recipients, five donors counted. Old UN partners: countries outside Annex I, four buyers counted, although all six swap.
- **Statistic.** Mean position (0 to 1, ties in the middle) of the chosen hosts among the buyer's candidates. For old partners, the number of agreements.
- **Chain.** Two agreements exchange hosts (80%) or three rotate (20%). Proposals are symmetric and rejected ones count as a step, so the uniform distribution is stationary. Excluded pairs can disconnect a chain that uses only pairs of agreements, hence the rotations. Four chains, 20,000 steps discarded, every 400th kept, 10,000 networks.
- **Exact check.** With six buyers the networks can be counted host by host (compare Miller & Harrison, 2013). There are 2.2e+39 of them for distance and 3.5e+37 for old partners. Counting gives the exact expectation, and 100,000 independent draws without any chain. The chain differs from the exact expectation by at most 0.017 standard deviations; the largest R-hat is 1.0004. This also rules out that the chain is stuck in a part of the space that matters for these statistics.

| Tie | Agreements | Observed | Exact expected | Exact 95% range | Chain expected | Exact p | Holm p (six ties) |
|---|---|---|---|---|---|---|---|
| Closeness | 92 | 0.594 | 0.5148 | 0.481 to 0.548 | 0.5146 | < .001 | < .001 |
| Trade | 92 | 0.635 | 0.6066 | 0.589 to 0.624 | 0.6067 | .001 | .005 |
| Fuel imports | 92 | 0.544 | 0.5162 | 0.494 to 0.539 | 0.5163 | .015 | .059 |
| Aid | 60 | 0.658 | 0.6474 | 0.606 to 0.689 | 0.6475 | .601 | .916 |
| UN voting | 92 | 0.503 | 0.4831 | 0.455 to 0.512 | 0.483 | .168 | .505 |
| Old UN partner (count) | 45 | 21 | 23.16 | 19 to 28 | 23.2 | .458 | .916 |

- **What is built in.** Popularity is held fixed, so anything that makes a host popular with everyone cannot show up here. The test sees only what distinguishes one buyer's hosts from another's. The fall of the aid result and of old ties is therefore not evidence that they do not matter for popularity.
- **Power for old partners.** If an old tie multiplied the odds of a pair by 2, the test (two-sided, 5%) would notice in 20% of cases; by 3, 51%; by 4, 74%.
- **Permits.** Distance and trade are related to who goes with whom beyond popularity. Fuel imports do not pass a correction for six tests. No finding on loyalty either way.

## 4. Conditional logit for earlier buyers

- **Model.** Strata are buyer and year, 2020 to 2026. Within a stratum the buyer chooses its actual number of new partners from the parties it has not signed with; the likelihood is that of section 2. *x* holds GDP, GDP per head, UN projects (logs), closeness, log trade, and the number of *other* buyers that signed in an earlier year, Japan's older scheme included. Agreements of the same year do not count as earlier.
- **Result.** exp(b) = 2.08 per earlier buyer (95% interval 1.61 to 2.68; 92 agreements; standard errors clustered by host, normal approximation). With six buyers, clustering by buyer is not reliable.
- **Check.** `statsmodels.ConditionalLogit` gives the same coefficients (largest difference 0.0003).
- **Permits.** Earlier buyers predict later ones, given these traits. Not that they cause them.

## 5. Invented worlds

- **Name.** Simulation study with calibration by indirect inference (Gourieroux et al., 1993). The problem is the classic one of heterogeneity and state dependence (Heckman, 1981), known in networks as the confounding of homophily and contagion (Shalizi & Thomas, 2011).
- **Question.** Could the coefficient of section 4, and the crowd of section 1, arise without copying?
- **Process.** For each year and buyer, a set of the real size is drawn with weights exp(*x*'β + *u*(*h*) + γ × earlier buyers) from the hosts still open. *u* is hidden appeal, the same for all buyers. Without copying γ = 0; with copying *u* = 0.
- **Preserved.** Buyers, years, number of agreements per buyer and year, host traits, Japan's earlier partners.
- **Calibration.** β is adjusted (four rounds, 120 worlds, common random numbers) until the model of section 4, estimated in the invented worlds, returns the real trait coefficients on average (largest remaining gap 0.09). The coefficient of earlier buyers and the crowd are left free. They are the results.
- **Shapes.** *u* normal with standard deviation 0.5 to 2; two types of host, a share that is open and the rest 4 log odds lower; or the same with random opening years between 2020 and 2026. Copying per earlier buyer, or of the first buyer only. Only the normal shape and copying per buyer were planned; the others were added after seeing the first results, and no more were tried.
- **Uncertainty.** 400 worlds per row; ranges are 2.5% and 97.5% quantiles across worlds.

| World | Value | Odds per earlier buyer | Hosts with 2+ buyers | Hosts with 3+ buyers | Worlds with at least as many of both |
|---|---|---|---|---|---|
| **Real** | | **2.08** | **32** | **13** | |
| Normal appeal | 0 | 0.93 (0.63 to 1.35) | 24.3 (19 to 29) | 6.7 (3 to 10) | 0.0% |
| Normal appeal | 0.5 | 1.10 (0.73 to 1.53) | 24.8 (20 to 30) | 8.0 (4 to 12) | 0.0% |
| Normal appeal | 1 | 1.51 (1.08 to 2.09) | 26.0 (21 to 31) | 10.6 (7 to 14) | 0.2% |
| Normal appeal | 1.5 | 1.95 (1.32 to 2.71) | 26.1 (21 to 31) | 12.6 (9 to 17) | 1.0% |
| Normal appeal | 2 | 2.42 (1.73 to 3.18) | 25.7 (22 to 30) | 14.1 (11 to 18) | 0.0% |
| Copying, each buyer counts | 0.3 | 1.29 (0.92 to 1.77) | 25.0 (20 to 30) | 9.0 (6 to 13) | 0.0% |
| Copying, each buyer counts | 0.6 | 1.75 (1.29 to 2.33) | 25.1 (20 to 30) | 10.7 (7 to 14) | 0.0% |
| Copying, each buyer counts | 1 | 2.65 (2.01 to 3.45) | 24.4 (20 to 29) | 12.7 (9 to 16) | 0.0% |
| Two types of host, share open | 0.3 | 2.26 (1.71 to 3.01) | 27.1 (22 to 31) | 14.5 (11 to 18) | 2.0% |
| Two types of host, share open | 0.45 | 1.85 (1.37 to 2.40) | 27.1 (22 to 32) | 12.5 (8 to 17) | 0.2% |
| Two types of host, share open | 0.6 | 1.55 (1.07 to 2.05) | 26.3 (21 to 30) | 10.5 (7 to 14) | 0.2% |
| Hosts open in random years, share open | 0.5 | 1.75 (1.33 to 2.30) | 27.0 (22 to 32) | 12.9 (9 to 16) | 2.2% |
| Hosts open in random years, share open | 0.7 | 1.58 (1.19 to 2.07) | 26.7 (22 to 31) | 11.4 (8 to 15) | 0.5% |
| Hosts open in random years, share open | 0.9 | 1.33 (0.95 to 1.76) | 26.3 (22 to 31) | 9.8 (6 to 13) | 0.2% |
| Copying, first buyer only | 0.5 | 1.25 (0.91 to 1.71) | 27.0 (22 to 32) | 9.2 (6 to 13) | 0.0% |
| Copying, first buyer only | 1 | 1.55 (1.22 to 1.98) | 29.1 (24 to 33) | 11.8 (7 to 16) | 5.2% |
| Copying, first buyer only | 1.5 | 1.84 (1.42 to 2.27) | 30.5 (26 to 35) | 13.9 (10 to 18) | 19.2% |

- **What is built in.** Any spread of *u* that is not in the model must push the coefficient above 1. The simulation does not discover this; it shows how much spread is needed. A standard deviation of 1.5 means that a host one standard deviation above the average has 4.5 times the odds of an average one.
- **Permits.** The odds ratio alone does not separate copying from hidden appeal. The crowd narrows the field: none of the eleven versions without copying (three shapes, including the case without any hidden appeal) gives as many shared hosts as the real world in more than about 2% of the runs, and neither does copying that grows with every buyer. A pull of the first buyer comes closest. This shape was tried after the others had failed, reaches the real crowd in about one world in five, and need not mean imitation: a first agreement may lower the cost of the next one for anyone. Other shapes without copying may exist. The evidence favors some effect of a first agreement among the processes tried here; it does not establish it.

## 6. Benchmark for the ranking of next partners

With *n* candidates and *m* new partners, ten countries drawn at random contain at least one of them with probability 1 - C(*n* - 10, *m*)/C(*n*, *m*). Summed over the 24 cases (buyer and year) this gives the 4 random successes in the post. The ranking itself was fixed on 26 December 2026 and is not affected by this audit.

## 7. Corrections made in this audit

| Problem | Correction | Effect |
|---|---|---|
| Invented worlds drew partners one after another, although the estimator assumes sets | Both now use the same distribution | Small |
| Trait coefficients were not adjusted when hidden appeal or copying was added | Calibration, section 5 | Odds at a spread of 1.5: 2.09 before, 1.95 now |
| Only the odds were compared with the real world | The crowd is compared too | The earlier reading, that one world gives "the same" result as the real one, was too strong |
| Estimated coefficients treated as known in the attractiveness lottery | Drawn from their distribution | Expected *T*(2) with all traits: 24.26 before, 24.15 now |
| Reference distribution of that lottery not exact | Calibrated p-values | Conclusion unchanged |
| Post: "all countries in the Paris Agreement" | 181 candidates, exclusions stated | Wording |
| Post: other definitions used 188 candidates, the main result 181 | 181 throughout, exact expectation | Table in section 1 |
| No correction for testing six ties | Holm | Fuel imports no longer reported as a finding |
| Power of the test for old partners taken from an approximate one-sided calculation (33% if the odds double) | Exact, two-sided | 20% |

## 8. What remains

- Six buyers. No procedure here can replace more independent governments.
- Traits enter linearly. A richer model could explain more of the crowd.
- The year of an agreement is the first one found; months are not reliable.
- The choice of traits, ties and shapes was made with knowledge of the data.

## References

Chen, X.-H., Dempster, A. P., & Liu, J. S. (1994). Weighted finite population sampling to maximize entropy. *Biometrika, 81*(3), 457-469. https://doi.org/10.1093/biomet/81.3.457

Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap methods and their application*. Cambridge University Press. https://doi.org/10.1017/CBO9780511802843

Gail, M. H., Lubin, J. H., & Rubinstein, L. V. (1981). Likelihood calculations for matched case-control studies and survival studies with tied death times. *Biometrika, 68*(3), 703-707. https://doi.org/10.1093/biomet/68.3.703

Gotelli, N. J. (2000). Null model analysis of species co-occurrence patterns. *Ecology, 81*(9), 2606-2621.

Gourieroux, C., Monfort, A., & Renault, E. (1993). Indirect inference. *Journal of Applied Econometrics, 8*(S1), S85-S118. https://doi.org/10.1002/jae.3950080507

Heckman, J. J. (1981). Heterogeneity and state dependence. In S. Rosen (Ed.), *Studies in labor markets* (pp. 91-140). University of Chicago Press.

Miller, J. W., & Harrison, M. T. (2013). Exact sampling and counting for fixed-margin matrices. *The Annals of Statistics, 41*(3), 1569-1592. https://doi.org/10.1214/13-AOS1131

Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing alternatives to the fixed degree sequence model for extracting the backbone of bipartite projections. *Scientific Reports, 11*, 23929. https://doi.org/10.1038/s41598-021-03238-3

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Rao, A. R., Jana, R., & Bandyopadhyay, S. (1996). A Markov chain Monte Carlo method for generating random (0,1)-matrices with given marginals. *Sankhya, Series A, 58*(2), 225-242.

Shalizi, C. R., & Thomas, A. C. (2011). Homophily and contagion are generically confounded in observational social network studies. *Sociological Methods & Research, 40*(2), 211-239. https://doi.org/10.1177/0049124111404820

Verhelst, N. D. (2008). An efficient MCMC algorithm to sample binary matrices with fixed marginals. *Psychometrika, 73*(4), 705-728. https://doi.org/10.1007/s11336-008-9062-3
