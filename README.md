# Reported Crime and Home Prices in Chicago (2022–2025)
**MSDA7005 · Programming for Social Scientists · Group 3**  
Zeming Li, Ka Yu Chan, Hongye Lin, Shuo Zhao, Pinyan Li

This repository reproduces the final report using the **combined sample of detached houses and residential condominiums**: 97,052 transactions and 308 community-years (77 areas × 2022–2025). It is not the earlier detached-only version.

## Quick start

Python 3.10+ with the libraries in requirements.txt. From the repository root:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python run_all.py

For Windows use .venv\Scripts\activate instead of source. No internet, GIS software, notebooks or raw multi-gigabyte downloads are required after installing dependencies. The script checks the report's numeric results and stops if a check fails.

| Report item | Generated file |
| --- | --- |
| Table 1: annual sale prices | [output/Table_1_annual_housing.csv](output/Table_1_annual_housing.csv) |
| Figure 1: indexed citywide price/crime trends | [output/annual_index.png](output/annual_index.png) |
| Table 2: annual Spearman correlations | [output/Table_2_spearman.csv](output/Table_2_spearman.csv) |
| Table 3: crime coefficients | [output/Table_3_OLS.csv](output/Table_3_OLS.csv) |
| Full M1–M3 estimates | [output/regression_results.csv](output/regression_results.csv) |
| Separate housing-type estimates | [output/housing_type_results.csv](output/housing_type_results.csv) |
| Paired housing-type comparison | [output/paired_comparison.csv](output/paired_comparison.csv) |
| New spatial maps (final housing scope) | [output/spatial_patterns.png](output/spatial_patterns.png) |
| Model coefficient plot | [output/coefficient_plot.png](output/coefficient_plot.png) |
| Run log | [output/run_log.txt](output/run_log.txt) |

## Code and workflow

- verify_raw_crime.py: optional raw crime cleaning and classification from the original Dataset.zip (excluded because of size). Run python verify_raw_crime.py /path/to/Dataset.zip to compare every area-year.
- source/housing/: original M2 house-and-condo scripts, notebook, handoff documentation, auxiliary area extracts and validation reports. See housing_handoff.md for raw-source requirements. Root reproducibility uses the already cleaned housing tables. A personal machine path was replaced in the handoff instructions.
- verify_descriptive.py: original descriptive-verification script, using transaction-level prices and community-year crime counts.
- extract_cmap.py: reads the four supplied CMAP release snapshots, retaining year-specific socioeconomic variables and ACS reference periods.
- build_panel.py: validated one-to-one join of the final housing, cleaned crime counts and CMAP data.
- verify_regression.py: M1–M3, property-type regressions and paired log-price-gap regression. Uses community-clustered, small-sample-corrected standard errors, Student t inference (G−1 degrees of freedom) and equal-weight pooled OLS. Its NumPy/SciPy implementation is tested against the original Member 5 statsmodels outputs (coefficients, standard errors, CIs, p-values and R²).
- make_spatial_maps.py: new maps drawn from official community boundaries with Matplotlib using the final scope. These are not pixel-identical copies of the presentation.
- archive/member5_detached_only/: original Member 5 notebook, data, results and documentation for the historical **39,995-sale detached-only** version. Do not use those archived estimates as final results. The current detached-only subset contains 40,699 transactions.

## Models

Dependent variable: natural log of annual community median sale price. Crime rates: counts / CMAP population × 1,000.

- M1: total crime rate.
- M2: violent + property crime rates.
- M3: M2 + log median household income + unemployment rate + year indicators.
- Percentage price differences: 100 × (exp(beta) − 1); confidence bounds use the same transformation.
- Paired comparison: regress log(detached median price) − log(condo median price) on the M3 predictors in the 259 area-years with both types. The property-rate p-value tests the difference on the common sample, not a difference between estimates from unequal samples.

The pooled model has no community fixed effects and is observational, not causal. The crime-rate denominator represents residents, not commuter/visitor exposure. CMAP releases use overlapping ACS five-year estimates rather than independent annual observations. Housing prices are nominal transaction medians/means, not repeat-sales indices.

## Data provenance and version control

See [data/README.md](data/README.md) for sources, versions and limitations. The full raw assessor and police archives are not hosted here. This reproduces the final report from the included cleaned analysis inputs; a full end-to-end rerun of raw housing cleaning is not certified. The raw crime script is optional.

The final housing input is identical to the M2 handoff and descriptive-verification supplement. M2's duplicate cleaned tables in its source folder are retained for its notebook; root data/ is canonical for the final report. Older Member 5 inputs are archived for provenance and numerical cross-check only. Review permission to redistribute before making a public repository. New integration scripts and automated checks were prepared with AI assistance and tested against the group-provided results.

