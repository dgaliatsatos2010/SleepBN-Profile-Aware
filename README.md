# SleepBN Profile-Aware Evaluation

**Version 1.0.0 — release candidate; not yet published.**

Reproducibility materials for *Explainable Bayesian Networks for Joint Sleep Disorder and Stress Classification: A Profile-Aware Evaluation on a Synthetic Sleep-Health Benchmark*.

## Input and rights
The original semicolon-delimited categorical derivative `Sleep_data_discretization1.csv` (374 rows, 12 fields) is not distributed in this candidate package. The public source benchmark is identified in the manuscript as Sleep Health and Lifestyle (Tharmalingam, Kaggle); the historical discretization rules and redistribution rights remain unverified. Obtain the exact categorical input from the author subject to permission. The numerical source benchmark alone cannot substitute for the derivative. Expected SHA256: `13401b6398fdfca03fd7be46026eb7b5bcd85b7d8fea1c1404dde7a8aaeb3109`. The candidate contains source code and selected aggregate reference outputs; review rights and author approval before public release. No software license has been assigned pending author authorization; no license for the third-party data is implied.

## Reproduction
Python 3.13.5; dependencies pinned to the current analysis environment; install Graphviz (dot executable on PATH). The scripts use CPU only. From the extracted root:

```bash
python -m pip install -r requirements.txt
python run_all.py --data /path/to/Sleep_data_discretization1.csv
```

The wrapper copies the verified input into each script directory, runs the single-outcome and joint models, bootstraps the joint graph and fixed predictions, recreates the network and probability figures, and compares selected regenerated outputs with archived numerical tables. The wrapper was added for packaging and has not been rerun end-to-end in this revision. The previously executed individual scripts and numerical reference files are retained unchanged. The figure-generation script recreates figures 5 and 6; the remaining original plotting scripts were not recovered in the source archive. The archived metric replay CSV is evidence of prior checks, not a standalone executable replay.

## Structure
- `single_outcome/`: NB, TAN, K2-style and HC, row and grouped CV.
- `joint_outcome/`: HC, LR, RF, joint and marginal predictions, inference and sensitivity.
- `stability_and_inference/`: profile-bootstrap structure stability, paired conditional intervals, full CPT export, network and probability figures.
- `reference_results/`: selected aggregate archived numerical outputs for comparison.

The data are treated as synthetic, not a clinical cohort. No causal inference, external validation or general model superiority is claimed. The single-outcome experiments condition on the other outcome. LLM-assisted development of executable Python code and computational reanalysis is disclosed in the manuscript Methods.

## Citation
See `CITATION.cff`. Cite the version-specific Zenodo DOI only after an actual release has been archived.
