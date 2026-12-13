# Quantum Machine Learning with Grey Wolf Optimization for Business Analytics

Code and fold-level results for the paper

> **Do Quantum Classifiers Outperform Classical Models? A Grey Wolf Optimization Benchmark on Four Business Datasets**

Every table and figure in the paper is computed from the results in [`results/paper/`](results/paper).

## Summary

A Grey Wolf Optimizer (GWO) selects the architecture and hyper-parameters of four quantum
classifiers and six classical baselines on four public business datasets:

* **Quantum models:** variational quantum classifier (VQC), quantum neural network with data
  re-uploading (QNN), quantum-kernel support vector classifier (QSVC) and a decision tree on a
  quantum feature embedding (QDT).
* **Classical baselines:** logistic regression, SVC, decision tree, random forest, MLP and XGBoost.

Performance is estimated by repeated stratified nested cross-validation (5 folds × 3 repeats
outer, 3-fold inner). All preprocessing, including class balancing and PCA/LDA, is fitted inside
the training folds. Models are compared with paired Wilcoxon signed-rank tests and Holm
correction; the Nadeau–Bengio corrected resampled t-test serves as a conservative check. GWO is
benchmarked against Particle Swarm Optimization and Random Search under an equal budget of 96
objective evaluations. Quantum circuits are simulated with PennyLane (`default.qubit`, analytic
expectation values, no noise model).

## Repository structure

```
qmlgwo/                  Python package
  config.py              protocol, stateless seed streams, environment manifest
  data.py                dataset specifications and the leakage-free preprocessing pipeline
  quantum.py             feature maps, VQC, QNN, QSVC, QDT (scikit-learn API)
  optim.py               Grey Wolf Optimizer, Particle Swarm, Random Search (equal budget)
  evaluate.py            model registry, search spaces, nested cross-validation, metrics
  stats.py               Wilcoxon + Holm, Cliff's delta, Friedman–Nemenyi, BCa bootstrap,
                         Nadeau–Bengio corrected t-test, fold-pairing check
  diagnostics.py         gradient-variance (barren-plateau) scan, circuit-optimizer comparison
  viz.py                 plotting style and figure helpers
scripts/
  run_experiments.py     all experiments for one configuration file
  make_tables.py         all tables and statistical tests from the fold-level CSVs
  make_paper_figures.py  Figures 1–8 (PNG at 600 dpi and vector PDF)
notebooks/               Jupyter version of the same pipeline (A, B: experiments; C: tables, figures)
configs/                 full.yaml (paper protocol), smoke.yaml (synthetic data, CPU, minutes)
tests/                   unit tests
data/                    location of the four datasets (not redistributed; see data/README.md)
results/paper/          fold-level results, tables and audit of the run reported in the paper
assets/fonts/            icon font used in Figure 1 (Font Awesome Free, SIL OFL 1.1)
reproduce.sh             tests → experiments → tables → figures
```

## Installation

Python 3.10 or later. The paper run used Python 3.10.11 with the versions pinned in
`requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests          # 13 tests
```

## Data

The four datasets are public and are not redistributed here. Download them from their original
sources and place them under `data/` as described in [`data/README.md`](data/README.md).

| Dataset | Source | Records | Features (num./cat.) | Positive class |
|---|---|---|---|---|
| Bank Customer Churn | Kaggle, *Bank Customer Churn Prediction* | 10,000 | 10 (8/2) | 2,037 (20.4%) |
| Bank Marketing | UCI Machine Learning Repository, `bank.csv` | 4,521 | 15 (6/9) | 521 (11.5%) |
| HR Promotion | Kaggle / Analytics Vidhya, *HR Analytics: Employee Promotion* | 54,808 | 11 (6/5) | 4,668 (8.5%) |
| Loan Approval | Analytics Vidhya, *Loan Prediction Problem* | 614 | 11 (5/6) | 422 (68.7%) |

## Reproducing the results

**1. Tables from the released results (minutes, no data needed).**

```bash
python scripts/make_tables.py --results results/paper --out tables_check
python scripts/make_paper_figures.py --results results/paper --out figures_check
```

The tables in `tables_check/` equal those in `results/paper/tables/`. Figures 1–7 are
drawn from the fold-level results; Figure 8 needs the per-dataset SHAP panels, which the `shap`
stage of a full run writes to `figures/full/`.

**2. Full protocol.** New runs write to `results/full/`, so the released results in
`results/paper/` are never overwritten. Place the datasets in `data/`, then either run the notebooks in
`notebooks/` in the order A, B, C (`RUN_MODE = "full"`), or use the command line:

```bash
python scripts/run_experiments.py --config configs/full.yaml        # groups A and B
python scripts/make_tables.py     --results results/full
python scripts/make_paper_figures.py --results results/full --figures figures/full --out paper_figures/full
```

Each (dataset, model, reduction, optimizer) cell is checkpointed, so an interrupted run resumes
where it stopped. The quantum models account for almost all of the compute; in the paper run they
took about 15 h (group A) and 8 h (group B) on the workstation described below.

**3. Smoke test (synthetic data, CPU, about 10–20 min).**

```bash
./reproduce.sh smoke
```

### Determinism

Every random draw comes from a named stream derived statelessly from the master seed
(20250917), so fold assignment, subsampling, search and initialisation are identical across runs
and machines. All configurations of a dataset share one set of outer folds; each fold record
carries a fingerprint of its test partition (`test_hash`), and `make_tables.py` verifies the
pairing before any paired test (`audit.json`). Scores agree across machines to within numerical
tolerance only, because multithreaded floating-point arithmetic is not bit-deterministic.

## Results and paper mapping

`results/paper/notebook_A` (Bank Customer Churn, Bank Marketing) and `notebook_B` (HR
Promotion, Loan Approval) contain one row per outer fold and configuration (2,400 rows, no failed
fits), the outer splits (`splits_<dataset>.json`) and the run manifest. `tables/` holds the
derived tables.

| Paper | File |
|---|---|
| Table 2 | `notebook_*/table_datasets.csv` |
| Tables 3–4 | `notebook_*/table_gwo_settings.csv`, `notebook_*/table_search_space.csv` |
| Tables 5–8 | `tables/table_results_<dataset>.csv` |
| Section 4.2, Figure 4 | `tables/stats_pairwise_<dataset>.csv`, `tables/stats_friedman_shortlist_<dataset>.csv` |
| Table 9, Section 4.3 | `tables/table_gwo_effect_top10.csv`, `tables/table_gwo_effect_full.csv` |
| Table 10 | `tables/table_optimizer_comparison.csv`, `tables/stats_optimizer_comparison.csv` |
| Table 11 | `tables/table_cost.csv` |
| Table 12, Figure 6 | `notebook_*/barren_plateau_fits.csv`, `notebook_*/barren_plateau_scan.csv` |
| Table 13, Figure 7 | `notebook_*/table_optimizer_trajectories.csv`, `notebook_*/optimizer_trajectories.csv` |
| Table 14 | `tables/table_reduction.csv` |
| Table 15 | `tables/table_imbalance_ablation.csv` |
| Figure 8 | `notebook_*/shap_importance_<dataset>.csv` |
| Counts quoted in the text | `tables/audit.json` |

## Computational environment

Windows workstation, Intel Core i7-14700KF (28 threads), 32 GB RAM. The GPU was not used: the
PennyLane `default.qubit` simulator and all classical learners ran on the CPU. Software versions
are pinned in `requirements.txt` and recorded in each `MANIFEST.json`.

## Citation

If you use this code, please cite the paper and the archived software release:

* Paper: [TBD: full reference after publication]
* Software: qmlgwo v1.0.0, Zenodo, DOI [TBD: Zenodo DOI of this release].

## License

Code: MIT License (see [LICENSE](LICENSE)). The datasets remain under the terms of their
original providers. The icon font in `assets/fonts/` is Font Awesome Free 6.6.0, licensed under
the SIL Open Font License 1.1 (see `assets/fonts/LICENSE-FontAwesome.txt`).
