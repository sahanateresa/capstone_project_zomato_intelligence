# Zomato Order Intelligence Platform (synthetic capstone)

This repository is an educational simulation, not real Zomato data, policies, or systems.

## Status
Part A implemented and executed. Parts B, C, D, E remain to be implemented. Do not describe this repository as a completed capstone.

## Environment
Tested for Part A with Python, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, scikit-learn 1.5.1. Dependencies for later parts will be added and pinned when implemented.

## Reproduction from repository root

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

Generator prints 12,400 rows, 400 exact duplicates, 19,694 ratings, 600 tickets, 18 policies, 16 golden questions. Part A prints 11,960 cleaned rows, 9,568 training rows, 2,392 test rows and passing assertions. All generated datasets and reports are committed in this package.

## Data dictionary: orders.csv

| Column | Meaning |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer key for customers.csv |
| restaurant_id | Restaurant key for restaurants.csv |
| order_ts | Order timestamp; YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM |
| city | City, with case, whitespace and Bangalore spelling variations |
| items | Basket item count; some invalid zeros |
| order_value_inr | Basket INR value, sometimes text like INR 1,240 |
| distance_km | Restaurant-to-customer distance; some missing or negative |
| prep_time_min | Kitchen preparation time, sometimes missing |
| rider_load | Rider's existing order load, sometimes missing |
| weather | clear, rain, heavy_rain, or text NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | Whether promotion was used (0/1) |
| delivery_time_min | ETA regression target |
| cancelled | Cancellation classifier target (0/1) |
| refund_issued | Post-outcome refund indicator; leaky, exclude from models |

## Other datasets

| File | Columns and meaning |
|---|---|
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3) |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share |
| interactions.csv | user_id, restaurant_id, rating (1 to 5); user_id is **not** customers.csv customer_id |
| tickets.csv | ticket_id, text, category (six support classes) |
| anomaly_truth.csv | order_id for 120 injected anomalous baskets; evaluation only |
| help_center.json | doc_id, text for 18 synthetic policies |
| golden_set.json | question, expected_doc_id for 16 retrieval checks |
| train.csv / test.csv | 80/20 stratified split, with outlier flag and missing values retained |
| train_imputed.csv / test_imputed.csv | Same split, numeric medians and weather mode fitted only on training |

## Repository structure
`data/`: generator, raw data, train/test splits. `src/`: reusable cleaning. `scripts/`: reproducible Part A execution. `reports/`: Part A audit. Additional directories are reserved for later stages.

## Integrity and limitations
The test set is not used for outlier thresholds, imputation, EDA or hypothesis tests. The generator retains seed 2026. Other randomness uses seed 42. No actual GitHub repository has been created or published by this package. The Git commit-history rubric must be satisfied by genuine historical commits; it cannot be fabricated.
