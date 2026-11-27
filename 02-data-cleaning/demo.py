"""Run the full cleaning pipeline on a generated messy customer database."""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cleaning import (build_database_profile, build_imputation_audit, build_model_ready_matrices,
                      classify_candidate_pairs, compare_candidate_pairs, detect_database_outliers,
                      evaluate_imputation_methods, generate_candidate_pairs,
                      missingness_diagnostics, resolve_customer_entities,
                      standardize_customer_records, summarize_cleaning_audit)
from messy_data import CITY_ALIASES, make_messy_database

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 140)

customers, transactions, contacts = make_messy_database(seed=0)

# 1. Profile the raw data
profile = build_database_profile(customers, transactions, contacts,
                                 {"valid_age_range": [0, 120]})
print("Raw rows:", profile["table_rows"])
print("Exact duplicate rows:", profile["exact_duplicate_counts"])
print("Customers breaking a rule (age, email, date):", len(profile["invalid_customer_rows"]))
print("Transactions breaking a rule (negative amount, bad date):",
      len(profile["invalid_transaction_rows"]))
print("Orphaned foreign keys:", {k: len(v) for k, v in profile["foreign_key_violations"].items()})

# 2. Standardise, then find duplicate people
customers = customers.drop_duplicates().reset_index(drop=True)
std = standardize_customer_records(customers, CITY_ALIASES)
print("\nBefore and after standardisation:")
print(pd.concat([customers[["name", "phone", "city", "dob"]].head(4).add_suffix(" (raw)"),
                 std[["name", "phone", "city", "dob"]].head(4)], axis=1).to_string(index=False))

pairs = generate_candidate_pairs(std)
n = len(std)
print(f"\nBlocking: {len(pairs)} candidate pairs instead of {n * (n - 1) // 2} possible pairs")
weights = {"name_sim": 3, "email_sim": 2, "phone_agree": 3, "city_agree": 1, "dob_agree": 2}
decisions = classify_candidate_pairs(compare_candidate_pairs(std, pairs), weights, 0.60, 0.85)
print("Pair decisions:", decisions["decision"].value_counts().to_dict())
labels, golden = resolve_customer_entities(std, decisions)
print(f"Entity resolution: {n} rows -> {len(golden)} distinct customers")

# 3. Missing values: is income missing at random?
diag = missingness_diagnostics(golden, "income", ["age", "visits", "segment", "city"])
print("\nMissingness diagnostics for income:")
print(diag.to_string(index=False))

numeric = golden[["age", "visits", "income"]].astype(float)
numeric["income"] = np.log(numeric["income"])                          # income is right-skewed
numeric = numeric[numeric["age"].between(0, 120)]                         # drop impossible ages
complete = numeric.dropna().to_numpy()
complete = (complete - complete.mean(axis=0)) / complete.std(axis=0)   # RMSE in standard deviations
mask = np.random.default_rng(1).random(complete.shape) < 0.15
rmse = evaluate_imputation_methods(complete, mask, k=5, random_state=0)
print("\nImputation RMSE on deliberately hidden values (in standard deviations):")
print(rmse[rmse["column"] == "OVERALL"].to_string(index=False))

imputed = golden.copy()
for col in ["visits", "income"]:
    imputed[col] = imputed[col].fillna(imputed[col].median())
imputed["segment"] = imputed["segment"].fillna(imputed["segment"].mode()[0])
imputed, audit = build_imputation_audit(golden, imputed, ["visits", "income", "segment"])

# 4. Outliers and model-ready features
outliers = detect_database_outliers(imputed[["age", "visits", "income"]],
                                    transactions["amount"], contamination=0.05, n_neighbors=10)
print("\nCustomers flagged by the MAD rule, per column (age, visits, income):",
      outliers["customer_mad_flags"].sum(axis=0))
print("Transactions flagged by the MAD rule:", int(outliers["transaction_mad_flags"].sum()))

order = np.random.default_rng(2).permutation(len(imputed))
cut = int(0.8 * len(order))
matrices = build_model_ready_matrices(imputed, ["age", "visits", "income"], ["segment", "city"],
                                      order[:cut], order[cut:])
print(f"\nModel matrices: train {matrices['X_train'].shape}, test {matrices['X_test'].shape}")

summary = summarize_cleaning_audit(profile, pairs, decisions, golden, audit, outliers, matrices)
print("\nAudit summary:")
for key, value in summary.items():
    print(f"  {key:<22} {value}")

# Figure
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(decisions["score"], bins=20, color="#4c72b0")
axes[0].axvline(0.60, color="0.4", ls="--")
axes[0].axvline(0.85, color="#c44e52", ls="--")
axes[0].set_title("Duplicate-match scores (review band between lines)")
axes[0].set_xlabel("weighted similarity")

overall = rmse[rmse["column"] == "OVERALL"]
axes[1].bar(overall["method"], overall["rmse"], color=["#55a868", "#c44e52", "#8172b2"])
axes[1].set_title("Imputation error on hidden values")
axes[1].set_ylabel("RMSE")

inc = imputed["income"].to_numpy()
flag = outliers["customer_mad_flags"][:, 2]
axes[2].scatter(np.arange(len(inc)), inc, s=10, c=np.where(flag, "#c44e52", "#4c72b0"))
axes[2].set_yscale("log")
axes[2].set_title("Income outliers (red: |modified z| > 3.5)")
axes[2].set_xlabel("customer")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/data_cleaning.png", dpi=130)
print("\nSaved figures/data_cleaning.png")
