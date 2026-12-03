# Lab 4: Glowless Black Holes and Where to Find Them

Replicating a Gaia DR3 search for dormant black holes (Müller-Horn et al. 2026, [arXiv:2510.05982](https://arxiv.org/abs/2510.05982), A&A 709, A62), then checking it against Gaia DR4 (released 2 Dec 2026).

**Start with [`Lab4_BH_Binaries.ipynb`](Lab4_BH_Binaries.ipynb).** It runs top to bottom in ~4 minutes and downloads its own data.

| Result | Value |
|---|---|
| Replication, 200 of the paper's stars | median mass ratio ×0.99, 0.08 dex scatter, 98% inside their error bars, same black-hole call for 97% |
| Injected companions, 100–1,000 d | 5 / 10 / 20 M☉ caught 73 / 90 / 100%; 1.5 M☉ wrongly flagged 7% |
| Gaia BH3 from DR3 summary statistics | 1.2 M☉ (true 32.7): its 11.6-yr orbit is longer than DR3's 34 months |
| Gaia BH3 from DR4 epoch astrometry (our fit) | 34.7 [34.2, 35.1] M☉, P = 4,181 d, e = 0.728 |

## Files

| File | What it is |
|---|---|
| `Lab4_BH_Binaries.ipynb` | the analysis, in the order of the presentation |
| `lab4_utils.py` | DR3 method: forward models for RUWE and σ_RV, likelihood, priors, emcee and our Metropolis–Hastings, injection-recovery, batch runs |
| `lab4_dr4.py` | DR4 extension: reading epoch astrometry, periodogram + 8-parameter orbit MCMC, archive cross-match and DataLink downloads |
| `BlackHole_Binaries_filled.pptx` | the in-class presentation (3 Dec 2026) |
| `figures/` | figures written by the notebook |
| `data/` | `dr4_targets.csv` (the 1,091-star DR4 target list), plus cached results that make the notebook fast: `paper_subset_posteriors.csv` (200-star replication) and `injection_results.npy` (240 injection runs). Delete them to recompute. Downloaded inputs are not tracked. |

## Setup

```
pip install numpy scipy matplotlib astropy astroquery emcee joblib
```

Inputs downloaded by the notebook into `data/`: the paper's 21,028-star catalogue ([Zenodo 19181131](https://zenodo.org/records/19181131)) and ESA's DR4 pre-release epoch astrometry for 12 stars including Gaia BH3.

The last section (DR4's verdict on the paper's 389 candidates against 300 controls) is ready but switched off (`DR4_LIVE = False`): the Gaia archive was overloaded on release day.
