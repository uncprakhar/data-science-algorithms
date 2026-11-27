"""Data cleaning pipeline for a messy customer database.

Part 1 is a toolbox: column profiling, distance and string-similarity
measures, imputation, outlier scores and feature transformations.

Part 2 chains them into an end-to-end pipeline over three linked tables
(customers, transactions, contacts):
profile -> standardise -> block candidate pairs -> compare -> classify
-> resolve duplicates into golden records -> diagnose and impute missing
values -> detect outliers -> build leakage-free model matrices -> audit summary.
"""
from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler, Levenshtein
from scipy.spatial import distance
from sklearn.covariance import MinCovDet
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, PowerTransformer,
                                   RobustScaler, StandardScaler)

MAD_CUTOFF = 3.5          # modified z-score threshold (Iglewicz and Hoaglin)
MAD_CONSTANT = 0.6745     # makes the MAD consistent with the standard deviation


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _median_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _clean_text(value: Any, lower: bool = False) -> Any:
    """Unicode NFKC normalisation, collapsed whitespace, optional lower-casing."""
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip()
    return text.lower() if lower else text


def _parse_dates(values) -> pd.Series:
    """Parse dates written in mixed formats (2024-01-31, 31 Jan 2024, 2024/01/31);
    anything unparseable becomes NaT."""
    return pd.to_datetime(pd.Series(values), errors="coerce", format="mixed")


def _exact_agree(a: Any, b: Any) -> float:
    """1.0 if equal, 0.0 if different, NaN if either value is missing."""
    if pd.isna(a) or pd.isna(b):
        return np.nan
    return float(a == b)


def _modified_z(x: np.ndarray) -> np.ndarray:
    """Robust z-score 0.6745 (x - median) / MAD, column-wise; 0 where MAD = 0."""
    med = np.nanmedian(x, axis=0)
    mad = np.nanmedian(np.abs(x - med), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = MAD_CONSTANT * (x - med) / mad
    return np.where(mad > 0, z, 0.0)


def _iqr_flags(x: np.ndarray) -> np.ndarray:
    """Tukey fences: outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR], column-wise."""
    q1, q3 = np.nanquantile(x, [0.25, 0.75], axis=0)
    iqr = q3 - q1
    return (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)


# ===========================================================================
# Part 1: toolbox
# ===========================================================================
def profile_column(frame: pd.DataFrame, column: str) -> dict:
    """Counts for any column; mean, median and quartiles for numeric columns."""
    s = frame[column]
    valid = s.dropna()
    numeric = pd.api.types.is_numeric_dtype(s)
    nan = np.nan
    return {
        "non_missing": int(s.notna().sum()),
        "missing": int(s.isna().sum()),
        "distinct": int(valid.nunique()),
        "min": valid.min() if len(valid) else nan,
        "max": valid.max() if len(valid) else nan,
        "mean": float(valid.mean()) if numeric and len(valid) else nan,
        "median": float(valid.median()) if numeric and len(valid) else nan,
        "q1": float(valid.quantile(0.25)) if numeric and len(valid) else nan,
        "q3": float(valid.quantile(0.75)) if numeric and len(valid) else nan,
    }


def top_category_frequencies(frame: pd.DataFrame, column: str, k: int) -> pd.DataFrame:
    """k most frequent values; ties broken alphabetically."""
    counts = frame[column].dropna().value_counts().rename_axis("value").reset_index(name="count")
    counts["_key"] = counts["value"].astype(str)
    counts = counts.sort_values(["count", "_key"], ascending=[False, True], kind="mergesort")
    return counts.drop(columns="_key").head(k).reset_index(drop=True)


def numeric_distances(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(Euclidean, Manhattan) distance."""
    return float(distance.euclidean(x, y)), float(distance.cityblock(x, y))


def binary_similarities(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(Jaccard, cosine) similarity of two binary vectors; two empty vectors count as identical."""
    x, y = np.asarray(x).astype(bool), np.asarray(y).astype(bool)
    union = np.count_nonzero(x | y)
    jaccard = np.count_nonzero(x & y) / union if union else 1.0
    if not x.any() and not y.any():
        cosine = 1.0
    elif not x.any() or not y.any():
        cosine = 0.0
    else:
        cosine = 1.0 - distance.cosine(x.astype(float), y.astype(float))
    return float(jaccard), float(cosine)


def levenshtein_pair(a: str, b: str) -> tuple[int, float]:
    """(edit distance, normalised similarity in [0, 1])."""
    return int(Levenshtein.distance(a, b)), float(Levenshtein.normalized_similarity(a, b))


def jaro_winkler_pair(a: str, b: str) -> float:
    return float(JaroWinkler.normalized_similarity(a, b))


def token_set_jaccard(a: str, b: str) -> float:
    """Jaccard similarity of the lower-cased word sets."""
    x, y = set(a.lower().split()), set(b.lower().split())
    if not x and not y:
        return 1.0
    return float(len(x & y) / len(x | y))


def simple_imputation_library(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean-imputed, median-imputed) copies of X."""
    X = np.asarray(X, float)
    mean_imp = SimpleImputer(strategy="mean", keep_empty_features=True).fit_transform(X)
    return mean_imp, _median_imputer().fit_transform(X)


def knn_imputation_library(X: np.ndarray, k: int) -> np.ndarray:
    return KNNImputer(n_neighbors=k, keep_empty_features=True).fit_transform(np.asarray(X, float))


def univariate_outlier_helpers(x: np.ndarray) -> dict:
    """z-scores, modified (median/MAD) z-scores and Tukey IQR fences for a 1-D array."""
    x = np.asarray(x, float)
    observed = np.isfinite(x)
    z = np.full_like(x, np.nan)
    modified = np.full_like(x, np.nan)
    lower = upper = np.nan

    if observed.any():
        v = x[observed]
        z[observed] = (v - v.mean()) / v.std() if v.std() > 0 else 0.0
        modified[observed] = _modified_z(v)
        q1, q3 = np.quantile(v, [0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

    return {"z": z, "modified_z": modified, "iqr_lower": float(lower), "iqr_upper": float(upper)}


def _mahalanobis(X: np.ndarray) -> np.ndarray:
    diff = X - X.mean(axis=0)
    inv = np.linalg.pinv(np.atleast_2d(np.cov(X, rowvar=False)))
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, inv, diff), 0.0))


def multivariate_outlier_scores(X: np.ndarray, n_neighbors: int) -> dict:
    """Mahalanobis distance and Local Outlier Factor (after median imputation)."""
    Xi = _median_imputer().fit_transform(np.asarray(X, float))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors).fit(Xi)
    return {"mahalanobis": _mahalanobis(Xi), "lof": -lof.negative_outlier_factor_}


def transformation_library_bundle(X: np.ndarray) -> dict:
    """Min-max, z-score, robust and Yeo-Johnson versions of the (median-imputed) data."""
    Xi = _median_imputer().fit_transform(np.asarray(X, float))
    return {
        "minmax": MinMaxScaler().fit_transform(Xi),
        "zscore": StandardScaler().fit_transform(Xi),
        "robust": RobustScaler().fit_transform(Xi),
        "yeojohnson": PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(Xi),
    }


# ===========================================================================
# Part 2: integrated database cleaning
# ===========================================================================
def build_database_profile(customers: pd.DataFrame, transactions: pd.DataFrame,
                           contacts: pd.DataFrame, params: dict) -> dict:
    """Baseline data-quality report: sizes, missing/distinct counts, exact
    duplicates, rule violations and broken foreign keys."""
    tables = {"customers": customers, "transactions": transactions, "contacts": contacts}

    def unparseable_dates(df, cols):
        bad = np.zeros(len(df), dtype=bool)
        for col in cols:
            if col in df:
                bad |= (df[col].notna() & _parse_dates(df[col]).isna()).to_numpy()
        return bad

    lo, hi = params.get("valid_age_range", [0, 120])
    age = pd.to_numeric(customers.get("age"), errors="coerce")
    bad_age = (age.notna() & ~age.between(lo, hi)).to_numpy()

    email_re = re.compile(params.get("valid_email_regex", r"^[^\s@]+@[^\s@]+\.[^\s@]+$"))
    bad_email = np.zeros(len(customers), dtype=bool)
    if "email" in customers:
        bad_email = customers["email"].map(
            lambda e: pd.notna(e) and not email_re.match(str(e).strip())).to_numpy(bool)

    bad_customer = bad_age | bad_email | unparseable_dates(customers, ["dob", "signup_date"])

    bad_tx = unparseable_dates(transactions, ["transaction_date"])
    if "amount" in transactions:
        amount = pd.to_numeric(transactions["amount"], errors="coerce")
        bad_tx |= (amount < 0).to_numpy()

    known_ids = set(customers["customer_id"].dropna().astype(str))

    def orphans(df):
        return df.index[~df["customer_id"].astype(str).isin(known_ids)].to_numpy(int)

    return {
        "table_rows": {name: int(len(df)) for name, df in tables.items()},
        "missing_counts": {name: {c: int(df[c].isna().sum()) for c in df}
                           for name, df in tables.items()},
        "distinct_counts": {name: {c: int(df[c].nunique()) for c in df}
                            for name, df in tables.items()},
        "exact_duplicate_counts": {name: int(df.duplicated().sum()) for name, df in tables.items()},
        "invalid_customer_rows": customers.index[bad_customer].to_numpy(int),
        "invalid_transaction_rows": transactions.index[bad_tx].to_numpy(int),
        "foreign_key_violations": {"transactions": orphans(transactions),
                                   "contacts": orphans(contacts)},
    }


def standardize_customer_records(frame: pd.DataFrame, city_aliases: dict[str, str]) -> pd.DataFrame:
    """Canonical forms: lower-case names and emails, 10-digit phones,
    city aliases mapped to one spelling, ISO dates (YYYY-MM-DD)."""
    df = frame.copy(deep=True)
    aliases = {str(k).strip().lower(): v for k, v in city_aliases.items()}

    for col in ("name", "email"):
        if col in df:
            df[col] = df[col].map(lambda v: _clean_text(v, lower=True))

    if "phone" in df:
        def phone(v):
            if pd.isna(v):
                return np.nan
            digits = re.sub(r"\D", "", unicodedata.normalize("NFKC", str(v)))
            return digits[-10:] if digits else np.nan       # drop country codes
        df["phone"] = df["phone"].map(phone)

    if "city" in df:
        def city(v):
            if pd.isna(v):
                return np.nan
            text = _clean_text(v)
            return aliases.get(text.lower(), text)
        df["city"] = df["city"].map(city)

    for col in ("dob", "signup_date"):
        if col in df:
            parsed = _parse_dates(df[col])
            df[col] = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), np.nan)
    return df


def generate_candidate_pairs(customers_std: pd.DataFrame) -> np.ndarray:
    """Blocking: only compare rows sharing (city, birth year) or the last four
    phone digits, instead of all N(N-1)/2 pairs."""
    df = customers_std.reset_index(drop=True)
    pairs: set[tuple[int, int]] = set()

    year = _parse_dates(df.get("dob")).dt.year
    block = pd.DataFrame({"city": df.get("city"), "year": year}).dropna()
    for _, group in block.groupby(["city", "year"]):
        pairs.update(combinations(sorted(group.index), 2))

    if "phone" in df:
        digits = df["phone"].dropna().astype(str).str.replace(r"\D", "", regex=True)
        digits = digits[digits.str.len() >= 4]
        for _, group in digits.groupby(digits.str[-4:]):
            pairs.update(combinations(sorted(group.index), 2))

    return np.array(sorted(pairs), dtype=int) if pairs else np.empty((0, 2), dtype=int)


def compare_candidate_pairs(customers_std: pd.DataFrame, pairs: np.ndarray) -> pd.DataFrame:
    """Field-level similarity for each candidate pair: Jaro-Winkler on names,
    normalised Levenshtein on emails, exact agreement on phone, city and date of birth."""
    rows = []
    for i, j in np.asarray(pairs, dtype=int):
        a, b = customers_std.iloc[i], customers_std.iloc[j]

        def sim(field, metric):
            if pd.isna(a.get(field)) or pd.isna(b.get(field)):
                return np.nan
            return float(metric.normalized_similarity(str(a[field]), str(b[field])))

        rows.append({
            "i": int(i), "j": int(j),
            "name_sim": sim("name", JaroWinkler),
            "email_sim": sim("email", Levenshtein),
            "phone_agree": _exact_agree(a.get("phone"), b.get("phone")),
            "city_agree": _exact_agree(a.get("city"), b.get("city")),
            "dob_agree": _exact_agree(a.get("dob"), b.get("dob")),
        })
    return pd.DataFrame(rows, columns=["i", "j", "name_sim", "email_sim",
                                       "phone_agree", "city_agree", "dob_agree"])


def classify_candidate_pairs(comparisons: pd.DataFrame, weights: dict[str, float],
                             lower_threshold: float, upper_threshold: float) -> pd.DataFrame:
    """Weighted average of the available similarities (missing fields are
    skipped and their weight removed), then match / review / nonmatch."""
    fields = ["name_sim", "email_sim", "phone_agree", "city_agree", "dob_agree"]
    scores, decisions = [], []
    for _, row in comparisons.iterrows():
        used = [f for f in fields if f in weights and pd.notna(row.get(f))]
        total_weight = sum(weights[f] for f in used)
        score = (sum(weights[f] * row[f] for f in used) / total_weight
                 if total_weight > 0 else np.nan)
        scores.append(score)
        if not np.isfinite(score):
            decisions.append("review")
        elif score >= upper_threshold:
            decisions.append("match")
        elif score < lower_threshold:
            decisions.append("nonmatch")
        else:
            decisions.append("review")
    return pd.DataFrame({"i": comparisons["i"].astype(int).to_numpy(),
                         "j": comparisons["j"].astype(int).to_numpy(),
                         "score": np.asarray(scores, float), "decision": decisions})


def resolve_customer_entities(customers_std: pd.DataFrame,
                              pair_decisions: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Merge matched pairs with union-find (matching is transitive), then
    build one golden record per entity: median for numbers, most frequent
    value for text (ties -> longest, then alphabetical)."""
    df = customers_std.reset_index(drop=True)
    n = len(df)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]      # path halving
            x = parent[x]
        return x

    for _, r in pair_decisions[pair_decisions["decision"] == "match"].iterrows():
        ra, rb = find(int(r["i"])), find(int(r["j"]))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    components = sorted(groups.values(), key=min)

    def golden_text(s):
        values = s.dropna().astype(str)
        if values.empty:
            return np.nan
        counts = values.value_counts()
        best = [v for v, c in counts.items() if c == counts.max()]
        return sorted(best, key=lambda v: (-len(v), v))[0]

    labels = np.empty(n, dtype=int)
    records = []
    for label, members in enumerate(components):
        labels[members] = label
        sub = df.iloc[members]
        record = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(sub[col]):
                record[col] = float(sub[col].median()) if sub[col].notna().any() else np.nan
            else:
                record[col] = golden_text(sub[col])
        record["cluster_size"] = len(members)
        record["source_row_ids"] = list(members)
        records.append(record)
    return labels, pd.DataFrame(records)


def missingness_diagnostics(frame: pd.DataFrame, target_column: str,
                            conditioning_columns: list[str]) -> pd.DataFrame:
    """Is the target missing at random? For numeric columns: mean when the
    target is missing minus mean when present. For categorical columns: the
    range of the target's missing rate across categories."""
    missing = frame[target_column].isna()
    rows = []
    for col in conditioning_columns:
        s = frame[col]
        numeric = pd.to_numeric(s, errors="coerce")
        if s.notna().sum() > 0 and numeric.notna().sum() == s.notna().sum():
            a, b = numeric[missing].mean(), numeric[~missing].mean()
            rows.append((col, "mean_difference", float(a - b) if pd.notna(a) and pd.notna(b) else np.nan))
        else:
            tmp = pd.DataFrame({"cat": s, "missing": missing}).dropna(subset=["cat"])
            rates = tmp.groupby("cat")["missing"].mean()
            rows.append((col, "target_missing_rate_range",
                         float(rates.max() - rates.min()) if len(rates) else np.nan))
    out = pd.DataFrame(rows, columns=["conditioning_column", "statistic", "value"])
    return out.sort_values("conditioning_column").reset_index(drop=True)


def evaluate_imputation_methods(X_complete_subset: np.ndarray, evaluation_mask: np.ndarray,
                                k: int, random_state: int) -> pd.DataFrame:
    """Hide known values, impute them with KNN, iterative (MICE-style) and
    median imputation, and report RMSE per column and overall."""
    X = np.asarray(X_complete_subset, float)
    mask = np.asarray(evaluation_mask, bool)
    if X.shape != mask.shape:
        raise ValueError("evaluation_mask must have the same shape as the data")
    X_hidden = X.copy()
    X_hidden[mask] = np.nan

    methods = {
        "KNN": KNNImputer(n_neighbors=k, keep_empty_features=True),
        "ITERATIVE": IterativeImputer(random_state=random_state, max_iter=10),
        "MEDIAN": _median_imputer(),
    }
    rows = []
    for name, imputer in methods.items():
        X_filled = imputer.fit_transform(X_hidden)
        for j in range(X.shape[1]):
            m = mask[:, j]
            rmse = float(np.sqrt(np.mean((X_filled[m, j] - X[m, j]) ** 2))) if m.any() else np.nan
            rows.append((name, str(j), rmse))
        overall = float(np.sqrt(np.mean((X_filled[mask] - X[mask]) ** 2))) if mask.any() else np.nan
        rows.append((name, "OVERALL", overall))
    out = pd.DataFrame(rows, columns=["method", "column", "rmse"])
    return out.sort_values(["method", "column"]).reset_index(drop=True)


def build_imputation_audit(original: pd.DataFrame, imputed: pd.DataFrame,
                           columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add a `<col>_was_missing` indicator per column and log every filled cell."""
    augmented = imputed.copy(deep=True)
    log = []
    for col in columns:
        was_missing = original[col].isna()
        augmented[f"{col}_was_missing"] = was_missing.to_numpy(bool)
        for idx in original.index[was_missing]:
            log.append({"row_index": int(idx), "column": col,
                        "old_value": original.at[idx, col], "new_value": imputed.at[idx, col]})
    audit = pd.DataFrame(log, columns=["row_index", "column", "old_value", "new_value"])
    if len(audit):
        audit = audit.sort_values(["row_index", "column"]).reset_index(drop=True)
    return augmented, audit


def detect_database_outliers(customers_numeric: pd.DataFrame, transaction_amounts: pd.Series,
                             contamination: float, n_neighbors: int) -> dict:
    """Univariate flags (modified z > 3.5, Tukey fences) per column, plus
    multivariate scores: robust Mahalanobis distance (Minimum Covariance
    Determinant) and Local Outlier Factor."""
    X = customers_numeric.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    Xi = _median_imputer().fit_transform(X)

    tx = pd.to_numeric(transaction_amounts, errors="coerce").to_numpy(float)
    observed = np.isfinite(tx)
    tx_mad = np.zeros(len(tx), dtype=bool)
    tx_iqr = np.zeros(len(tx), dtype=bool)
    if observed.any():
        tx_mad[observed] = np.abs(_modified_z(tx[observed])) > MAD_CUTOFF
        tx_iqr[observed] = _iqr_flags(tx[observed])

    varying = Xi[:, Xi.std(axis=0) > 0]            # constant columns break the covariance
    if varying.shape[1] == 0:
        varying = np.zeros((len(Xi), 1))
    try:
        mahalanobis = np.sqrt(np.maximum(MinCovDet().fit(varying).mahalanobis(varying), 0.0))
    except (ValueError, np.linalg.LinAlgError):
        mahalanobis = _mahalanobis(varying)

    k = max(2, min(int(n_neighbors), len(varying) - 1))
    lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination).fit(varying)

    return {
        "customer_mad_flags": np.abs(_modified_z(Xi)) > MAD_CUTOFF,
        "customer_iqr_flags": _iqr_flags(Xi),
        "transaction_mad_flags": tx_mad,
        "transaction_iqr_flags": tx_iqr,
        "mahalanobis_scores": mahalanobis,
        "lof_scores": -lof.negative_outlier_factor_,
    }


def build_model_ready_matrices(frame: pd.DataFrame, numeric_columns: list[str],
                               categorical_columns: list[str], train_indices: np.ndarray,
                               test_indices: np.ndarray) -> dict:
    """Leakage-free feature matrices: every statistic (medians, modes, scaler,
    one-hot vocabulary) is learned on the training rows only. Adds two
    engineered features: the row mean and the product of the first two numeric columns."""
    train = frame.iloc[np.asarray(train_indices, int)]
    test = frame.iloc[np.asarray(test_indices, int)]

    imputer = _median_imputer()
    num_train = imputer.fit_transform(train[numeric_columns].apply(pd.to_numeric, errors="coerce"))
    num_test = imputer.transform(test[numeric_columns].apply(pd.to_numeric, errors="coerce"))

    def engineer(M):
        product = M[:, [0]] * M[:, [1]] if M.shape[1] >= 2 else M[:, [0]] ** 2
        return np.hstack([M, M.mean(axis=1, keepdims=True), product])

    scaler = StandardScaler()
    num_train = scaler.fit_transform(engineer(num_train))
    num_test = scaler.transform(engineer(num_test))

    cat_train, cat_test = train[categorical_columns].copy(), test[categorical_columns].copy()
    for col in categorical_columns:
        mode = cat_train[col].dropna().mode()
        fill = str(mode.iloc[0]) if len(mode) else "__MISSING__"
        cat_train[col] = cat_train[col].astype(object).where(cat_train[col].notna(), fill).astype(str)
        cat_test[col] = cat_test[col].astype(object).where(cat_test[col].notna(), fill).astype(str)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train = np.hstack([num_train, encoder.fit_transform(cat_train)])
    X_test = np.hstack([num_test, encoder.transform(cat_test)])

    names = (list(numeric_columns) + ["constructed__row_mean", "constructed__interaction_0_1"]
             + list(encoder.get_feature_names_out(categorical_columns)))
    return {
        "X_train": X_train,
        "X_test": X_test,
        "feature_names": names,
        "train_medians": dict(zip(numeric_columns, map(float, imputer.statistics_))),
        "train_scaler_center": scaler.mean_.astype(float),
    }


def summarize_cleaning_audit(baseline_profile: dict, candidate_pairs: np.ndarray,
                             pair_decisions: pd.DataFrame, golden_records: pd.DataFrame,
                             imputation_audit: pd.DataFrame, outlier_results: dict,
                             model_matrix_info: dict) -> dict:
    """One-line numbers describing what the pipeline did."""
    def rows_flagged(a, b):
        a, b = np.asarray(a, bool), np.asarray(b, bool)
        if a.size == 0 and b.size == 0:
            return 0
        a = a.any(axis=1) if a.ndim == 2 else a
        b = b.any(axis=1) if b.ndim == 2 else b
        return int(np.logical_or(a, b).sum())

    decisions = pair_decisions["decision"] if len(pair_decisions) else pd.Series(dtype=str)
    return {
        "baseline_rows": int(sum(baseline_profile.get("table_rows", {}).values())),
        "candidate_pair_count": int(len(candidate_pairs)),
        "match_pair_count": int((decisions == "match").sum()),
        "review_pair_count": int((decisions == "review").sum()),
        "golden_entity_count": int(len(golden_records)),
        "imputed_cell_count": int(len(imputation_audit)),
        "flagged_outlier_count": (
            rows_flagged(outlier_results.get("customer_mad_flags", []),
                         outlier_results.get("customer_iqr_flags", []))
            + rows_flagged(outlier_results.get("transaction_mad_flags", []),
                           outlier_results.get("transaction_iqr_flags", []))),
        "model_feature_count": int(len(model_matrix_info.get("feature_names", []))),
    }
