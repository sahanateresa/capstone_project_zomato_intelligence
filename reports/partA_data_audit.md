# Part A: Data foundation and statistical audit

All exploratory statistics and inferential tests use **training data only** (n=9568). Seed 42. Test data is held out.

## Cleaning and imputation log

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw | 12,400 | 1,245 |
| 1. Remove exact duplicates | 12,000 | 1,200 |
| 2. Standardise strings | 12,000 | 1,440 |
| 3. Correct types | 12,000 | 1,440 |
| 4. Remove impossible values | 11,960 | 1,437 |
| Outlier flag (retain rows) | 11,960 | 1,437 |
| Training-only imputation | 11,960 | 0 |

Cleaned rows: **11,960**. Train: **9,568**; test: **2,392**.
Outlier fences from training Q1/Q3: -589.00 to 2059.00; train flagged 124, test flagged 30. Rows retained.
Training medians: {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}; training weather mode: clear. Imputed missing cells: 0.

## Merge and grouped results

Both named merge indicators contain only `both`.

|                             |   mean_eta |      orders |   cancel_rate |
|:----------------------------|-----------:|------------:|--------------:|
| ('Bengaluru', 'clear')      |  51.683033 | 1332.000000 |      0.059309 |
| ('Bengaluru', 'heavy_rain') |  65.616429 |  140.000000 |      0.164286 |
| ('Bengaluru', 'rain')       |  57.987857 |  420.000000 |      0.052381 |
| ('Delhi', 'clear')          |  51.387730 | 1304.000000 |      0.052147 |
| ('Delhi', 'heavy_rain')     |  64.714094 |  149.000000 |      0.134228 |
| ('Delhi', 'rain')           |  57.213203 |  409.000000 |      0.046455 |
| ('Hyderabad', 'clear')      |  51.418014 | 1249.000000 |      0.056845 |
| ('Hyderabad', 'heavy_rain') |  65.838655 |  119.000000 |      0.117647 |
| ('Hyderabad', 'rain')       |  56.650411 |  365.000000 |      0.063014 |
| ('Mumbai', 'clear')         |  51.495473 | 1502.000000 |      0.073236 |
| ('Mumbai', 'heavy_rain')    |  64.611290 |  186.000000 |      0.134409 |
| ('Mumbai', 'rain')          |  58.149884 |  431.000000 |      0.074246 |
| ('Pune', 'clear')           |  51.621429 | 1372.000000 |      0.051020 |
| ('Pune', 'heavy_rain')      |  67.693827 |  162.000000 |      0.160494 |
| ('Pune', 'rain')            |  57.215187 |  428.000000 |      0.056075 |

### Percentage of ETA above 60 minutes by city

| city      |   percent_over_60 |
|:----------|------------------:|
| Bengaluru |         30.285412 |
| Delhi     |         30.719656 |
| Hyderabad |         29.197923 |
| Mumbai    |         30.108542 |
| Pune      |         30.020387 |

NumPy/pandas maximum differences: city percentage **0.000000000000**, 5x3 weather matrix **0.000000000000**. Assertions passed.

## Exploratory statistics

| Feature | Original skewness | log1p skewness |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

Three strongest absolute numeric correlations with ETA (signed coefficient):

|               |   Pearson r |
|:--------------|------------:|
| distance_km   |    0.782005 |
| prep_time_min |    0.370282 |
| rider_load    |    0.191450 |

## Data quality

| Dimension | Concrete issue | Affected raw rows | Resolution |
|---|---|---:|---|
| Accuracy | 25 zero-item and 15 negative-distance rows | 40 | Cleaning step 4 |
| Completeness | 480 missing distance, 360 prep, 360 rider load, 240 text NA weather before duplicates | 1,440 cells | Step 2 recognises NA; training-only imputation after split |
| Consistency | 2,400 alternate dates, 1,800 city variants, 1,200 INR text values | 5,400 field edits | Steps 2 and 3 |
| Timeliness | Timestamps outside Jan-Apr 2026 | 0 | Step 3 parses and asserts bounds |

## Hypothesis tests (alpha = 0.05)

Shapiro-Wilk clear: W=0.961879, p=4.31397e-10; rain: W=0.976336, p=3.0709e-07. Both samples n=500. Chose Mann-Whitney U based on normality.

1. **Weather:** H0: clear and rain ETA distributions are equal; H1: they differ. Mann-Whitney U statistic=91352.000000, p=1.72999e-13, alpha=0.05. Decision: evidence of different delivery times between clear and rainy orders.

2. **City:** H0: all city ETA distributions are equal; H1: at least one differs. Kruskal-Wallis statistic=2.993592, p=0.558898, alpha=0.05. Decision: no statistically established city difference; this is not proof of causation.

3. **Payment and cancellation:** H0: independent; H1: associated. Chi-square=182.224912, df=3, p=2.91723e-39, alpha=0.05. Decision: association detected. Confounding factors mean association does not prove payment mode causes cancellation.

Observed frequencies:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequencies:

| payment_mode   |           0 |          1 |
|:---------------|------------:|-----------:|
| card           | 1810.269022 | 126.730978 |
| cod            | 1701.858487 | 119.141513 |
| upi            | 4577.541388 | 320.458612 |
| wallet         |  852.331104 |  59.668896 |

4. **ETA mean 95% CI:** sample mean=53.916607, sample SD=14.557477, n=9568; interval = [53.624911, 54.208304] minutes using mean ± 1.96×s/√n. Across repeated samples, 95% of intervals constructed this way would contain the population mean.

Type I error for test 1: concluding weather groups differ when they do not. Type II error: failing to detect a real difference.

## Audit notes

The raw generator retains its seed 2026; all other random choices use seed 42. The anomaly baskets were not removed or capped. `train.csv` and `test.csv` retain missing values so downstream CV pipelines can impute within folds.
