# Multi-seed evaluation (IJIT manuscript)

These scripts produce every table and figure in the journal version of the paper. They reuse `dataset.py` and `models.py` from the repository root.

## Setup
1. Install the requirements: `pip install -r ../requirements.txt lightgbm shap statsmodels matplotlib`
2. Put `KDDTrain+.txt`, `KDDTest+.txt` and `KDDTest-21.txt` (NSL-KDD) in a folder, e.g. `../data`.

## Run (from this folder)
```bash
# 1. Core results: 5 seeds x (5-class, binary)
for t in 5 2; do for s in 42 1 2 3 4; do python core.py .. ../data $s $t out; done; done
# 2. Validation-only selection of feature width k (5 seeds)
for s in 42 1 2 3 4; do python ksel.py .. ../data $s out; done
# 3. Interpretability, k sweep and alpha curve (seed 42)
python interp.py .. ../data out
# 4. Tables, significance tests and figures
python report.py out
python ksig.py out
python paper_tables.py
python paper_figs.py out figures
```
Note: `paper_tables.py` reads from `out/`, so run it from this folder.

## Protocol
All settings (alpha and k) are chosen on an 80/20 stratified split of KDDTrain+ only. Final models are refit on the full KDDTrain+ and scored once on KDDTest+ and KDDTest-21.
