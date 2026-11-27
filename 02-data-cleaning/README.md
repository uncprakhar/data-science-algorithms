# Data Cleaning and Entity Resolution

An end-to-end pipeline that takes a messy three-table customer database
(customers, transactions, contacts) to clean, de-duplicated, model-ready
matrices, with an audit trail of every change.

```bash
python demo.py        # generates the messy data itself (messy_data.py)
```

![Data cleaning demo](figures/data_cleaning.png)

## Pipeline (`cleaning.py`)

1. **Profile** – row, missing and distinct counts, exact duplicates, rule
   violations (impossible ages, invalid emails, unparseable dates, negative
   amounts) and broken foreign keys.
2. **Standardise** – Unicode normalisation, lower-cased names and emails,
   phone numbers reduced to 10 digits, city aliases (Bombay → Mumbai), mixed
   date formats → ISO.
3. **Block** – only compare records sharing (city, birth year) or the last four
   phone digits: 100 candidate pairs instead of 11,476.
4. **Compare and classify** – Jaro-Winkler on names, Levenshtein on emails,
   exact agreement on phone / city / date of birth; weighted score →
   match / review / non-match.
5. **Resolve** – union-find merges matches transitively; one golden record per
   person (median for numbers, most frequent value for text).
6. **Missing data** – test whether values are missing at random, compare KNN,
   iterative and median imputation on deliberately hidden values, log every
   imputed cell.
7. **Outliers** – modified z-score (median / MAD), Tukey fences, robust
   Mahalanobis distance (Minimum Covariance Determinant), Local Outlier Factor.
8. **Model matrices** – imputation, scaling and one-hot encoding learned on
   training rows only, plus two engineered features.

## Demo results

```
Blocking: 100 candidate pairs instead of 11476 possible pairs
Entity resolution: 152 rows -> 120 distinct customers

Imputation RMSE on deliberately hidden values (in standard deviations):
ITERATIVE  0.731
KNN        0.816
MEDIAN     0.857
```

Income was generated to be missing more often for poorer customers, and the
missingness diagnostics pick that up. Iterative imputation wins because it
uses the relationship between age and income.
