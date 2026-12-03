# Class-Conditional Agentic Feature Reasoning for Network Intrusion Detection (NSL-KDD)

Code for the paper *"Class-Conditional Agentic Feature Reasoning for Network Intrusion Detection: A Rigorously Validated Hybrid Architecture on NSL-KDD"*.

The pipeline compares a class-conditional, multi-agent intrusion detector against standard single classifiers and against a flat (soft-voting) ensemble of the same classifiers. Everything is evaluated on the official NSL-KDD **KDDTest+** split, which contains attack types that never appear in training.

```
KDDTrain+ ──► Feature Reasoning Agent ──► per-class top-k mutual-information subsets F_c
                                             │
                    ┌────────────────────────┼────────────────────────┐
                    ▼                        ▼                        ▼
             Normal agent   DoS agent   Probe agent   R2L agent   U2R agent     (one-vs-rest XGBoost on F_c)
                    └────────────────────────┬────────────────────────┘
                                             ▼
                 Decision Agent:  p_hyb = α · p_narrow + (1 − α) · p_global      (global = full-feature XGBoost)
                                             ▼
                         predicted class + class-specific feature rationale
```

* **Agentic v1:** narrow class agents only (α = 1).
* **Hybrid v2:** narrow agents blended with the global model, with α tuned on an 80/20 validation split of KDDTrain+. KDDTest+ is never used for tuning.

## Repository layout

All files sit in one folder:

```
├── download_data.py        # fetches KDDTrain+.txt / KDDTest+.txt into data/
├── dataset.py              # loading, attack-family mapping, one-hot + min-max preprocessing
├── models.py               # Tier 1 baselines, flat ensemble, Feature Reasoning / Classification / Decision agents
├── evaluation.py           # metrics, paired bootstrap, paired t-test
├── run_experiments.py      # reproduces every table (CSV/JSON written next to the code)
├── make_figures.py         # draws the Jaccard heatmap and the results figure
└── *.csv, *.json, *.png    # outputs of the reference run (see below)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_data.py                                 # or place the two .txt files in a data/ folder yourself
python run_experiments.py                               # main results, about 5 min on 2 CPU cores
python run_experiments.py --cv                          # plus 5-fold in-distribution CV, about 10 min
python make_figures.py
```

The data comes from the Canadian Institute for Cybersecurity, University of New Brunswick: <https://www.unb.ca/cic/datasets/nsl.html>. The download script uses a public GitHub mirror of the same files and checks the row counts (125,973 / 22,544).

The mutual-information scores are cached in `mi_cache_*.pkl` after the first run. Delete these files to recompute them.

## Outputs

Running the scripts regenerates these files in the repository folder:

| File | Contents |
|---|---|
| `dataset_report.json` | duplicate check, class counts, encoded feature count, class weights |
| `table2_jaccard.csv` | pairwise Jaccard similarity of the k = 35 class-conditional subsets |
| `feature_subsets_k35.json`, `top10_features_per_class.json` | selected features per class |
| `table3_baselines_and_flat_ensemble.csv` | six Tier 1 baselines + flat ensemble, binary and 5-class |
| `alpha_tuning.json` | validation macro-F1 for every α in {0.0, …, 1.0} and the selected α |
| `ablation_feature_width.csv` | Agentic v1 / Hybrid v2 at k = 15, 25, 35 |
| `table4_architecture_progression.csv` | Tier 1 best vs. flat ensemble vs. v1 vs. v2 (k = 35) |
| `table5_bootstrap.csv` | paired bootstrap (B = 500) on KDDTest+ |
| `cv_in_distribution.json` | 5-fold CV fold scores and paired t-tests (with `--cv`) |
| `test_predictions_5class.npz` | KDDTest+ predictions of every 5-class model |

## Reference run

Run settings: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, `random_state = 42`. The model settings match the original experiment notebook:

- XGBoost: 200 trees, depth 6, no class weights.
- Class agents: 150 trees, depth 5, `scale_pos_weight`.
- Random Forest: 200 trees.
- Mutual information: estimated on a 15,046-row stratified subsample that keeps every U2R row.

The 5-class macro-F1 scores on KDDTest+ were:

| Model | Macro-F1 | Δ vs. XGBoost | Δ vs. flat ensemble |
|---|---|---|---|
| XGBoost (Tier 1 best) | 0.549 | — | +0.023 |
| Flat ensemble (DT + RF + XGB, soft voting) | 0.526 | −0.023 | — |
| Agentic v1, k = 35 | 0.533 | −0.016 | +0.007 |
| Hybrid v2, k = 35, α = 0.7 (tuned on validation) | 0.537 | −0.012 | +0.012 |
| *Sensitivity:* Hybrid v2, k = 15 / k = 25 | 0.531 / 0.547 | | |

The paired bootstrap on KDDTest+ (B = 500) gave:

| Comparison | Mean Δ | 95% CI | p (one-sided) |
|---|---|---|---|
| Hybrid v2 vs. flat ensemble | +0.0117 | [+0.004, +0.021] | 0.004 |
| Hybrid v2 vs. XGBoost | −0.0117 | [−0.020, −0.005] | < 0.002 |

**Jaccard similarity (k = 35).**

| Pair | Jaccard |
|---|---|
| U2R vs. DoS / Probe / R2L | 0.52 / 0.49 / 0.52 |
| DoS–Probe | 0.75 |
| DoS–R2L | 0.63 |
| Probe–R2L | 0.63 |
| U2R vs. global | 0.56 |

U2R's top features are duration, root_shell, hot, service_telnet and num_file_creations.

**In-distribution 5-fold CV.** Mean macro-F1 was 0.935 for XGBoost, 0.928 for the flat ensemble and 0.935 for the hybrid. No pair differs significantly (paired t-test, p > 0.6).

**Other results.**

- The best binary model is the Decision Tree (macro-F1 0.815), against 0.802 for the flat ensemble.
- The encoded feature space has 122 columns.
- The KDDTest+ class counts are 9,711 / 7,458 / 2,421 / 2,754 / 200.

## Known limitations of the code

* The 5-fold CV reuses the feature subsets selected on all of KDDTrain+, so the in-distribution CV is mildly optimistic for the agentic models. The KDDTest+ results are not affected.
* The subset width k = 35 was fixed in advance. The k = 15 / 25 rows are test-set sensitivity checks, not tuning.
* Only a single seed is run. Variance across seeds is not reported.

## Citation

```
Jennyfer Susan M B, Sheela Rini A & Mohanasundari (2026) "Class-Conditional Agentic Feature Reasoning for Network Intrusion Detection:
A Rigorously Validated Hybrid Architecture on NSL-KDD", International Journal of Computer Networks & Communications (IJCNC), under review.
```

## Acknowledgements

Computing resources were provided by PSGR Krishnammal College for Women, Coimbatore.

## License

MIT. See `LICENSE`.
