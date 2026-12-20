# Verification log (Part A)

Commands run from repository root:

```text
$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

$ PYTHONPATH=. python scripts/partA_clean_and_audit.py
Cleaned rows: 11960 train: 9568 test: 2392
Outliers train/test: 124 30
NumPy max differences: 0.0 1.4210854715202004e-14
Hypothesis p-values: 1.7299909884441077e-13 0.5588984070362503 2.9172325184655284e-39
Part A assertions passed
```

Parts B-E not yet executed.
