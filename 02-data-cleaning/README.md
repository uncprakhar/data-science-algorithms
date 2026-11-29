# Data cleaning

`messy_data.py` generates a fake customer database with the usual problems:
the same person entered 2-3 times with typos, "Bombay" vs "Mumbai", phone
numbers in different formats, mixed date formats, ages like 212, bad emails,
missing values, negative amounts and orphaned foreign keys.

`cleaning.py` goes through it step by step:

1. profile the tables (missing counts, duplicates, rule violations, broken foreign keys)
2. standardise names, emails, phones, cities and dates
3. blocking: only compare rows with the same city and birth year, or the same last 4 phone digits
4. compare pairs (Jaro-Winkler on names, Levenshtein on emails, exact match on phone / city / dob) and score them
5. merge matches with union-find and build one record per person
6. check whether income is missing at random, compare KNN / iterative / median imputation on hidden values
7. outliers: modified z-score, IQR, robust Mahalanobis, LOF
8. train/test feature matrices where medians, scaling and one-hot columns come from the train rows only

`python demo.py`:

```
Blocking: 100 candidate pairs instead of 11476 possible pairs
Entity resolution: 152 rows -> 120 distinct customers

Imputation RMSE on hidden values (in standard deviations):
ITERATIVE  0.731
KNN        0.816
MEDIAN     0.857
```

Iterative imputation does best here because income depends on age in the
generated data.

![data cleaning](figures/data_cleaning.png)
