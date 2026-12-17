# Final reproduction status

- PASS: all 308 cleaned crime rows reproduced from annual raw police CSVs in the supplied Dataset.zip (see raw_crime_run_log.txt and raw_crime_audit.csv).
- PASS: 97,052 qualifying sales; community-year counts and medians agree exactly with the individual transactions; 53,481 valid area observations.
- PASS: all four annual housing means/medians, counts and crime totals; Table 2 correlations and 76-area endpoint change rho = −0.077.
- PASS: Table 3 coefficients, CIs and p-values at report precision; M1–M3 R² and N = 308; detached and condominium models; paired result p = .0044.
- PASS: the clustered OLS calculation was checked numerically against the original Member 5 statsmodels output on the historical detached-only panel.
- Figures regenerated: indexed trend, final spatial maps, regression coefficient plot. Their data match the final report, not the old detached-only panel; styling is not identical to the presentation.

Not verified: full raw assessor cleaning from the large original parcel files. The original M2 pipeline, auxiliary data and validation reports are included but the default run uses cleaned inputs. The raw crime archives are not included in the package. See README for the optional raw-input command.

Current verification environment: Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, matplotlib 3.10.8.
