"""Generate a small, deliberately messy customer database.

Three linked tables (customers, transactions, contacts) with the problems
real data has: duplicate people typed differently, inconsistent city names,
phone numbers in several formats, mixed date formats, impossible ages,
invalid emails, missing values, negative amounts and orphaned foreign keys.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIRST = ["aarav", "diya", "kabir", "meera", "rohan", "ananya", "ishaan", "sara",
         "vivaan", "tara", "arjun", "nisha", "dev", "priya", "kunal", "riya"]
LAST = ["sharma", "verma", "iyer", "reddy", "gupta", "nair", "singh", "das"]
CITIES = {"Delhi": ["Delhi", "New Delhi", "delhi ", "NEW DELHI"],
          "Mumbai": ["Mumbai", "Bombay", "mumbai"],
          "Bengaluru": ["Bengaluru", "Bangalore", "bangalore"],
          "Chennai": ["Chennai", "Madras"]}
CITY_ALIASES = {alias.strip(): canon for canon, aliases in CITIES.items() for alias in aliases}


def _messy_phone(digits: str, rng) -> str:
    style = rng.integers(4)
    if style == 0:
        return digits
    if style == 1:
        return f"+91 {digits[:5]} {digits[5:]}"
    if style == 2:
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    return f"91-{digits}"


def _messy_date(ts: pd.Timestamp, rng) -> str:
    return ts.strftime(["%Y-%m-%d", "%d %b %Y", "%Y/%m/%d"][rng.integers(3)])


def make_messy_database(n_people: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    people = []
    for _ in range(n_people):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        city = rng.choice(list(CITIES))
        dob = pd.Timestamp("1960-01-01") + pd.Timedelta(days=int(rng.integers(0, 15000)))
        people.append({
            "name": f"{first} {last}", "email": f"{first}.{last}{rng.integers(10, 99)}@mail.com",
            "phone": "9" + "".join(map(str, rng.integers(0, 10, 9))), "city": city, "dob": dob,
            "age": 2026 - dob.year,
            "income": float(rng.lognormal(11.5 + 0.03 * (2026 - dob.year), 0.25)),
            "visits": int(rng.poisson(2 + (2026 - dob.year) / 8)), "segment": rng.choice(["retail", "premium", "student"]),
        })

    rows = []
    for p in people:
        copies = 1 + (rng.random() < 0.25) + (rng.random() < 0.08)     # some people appear 2-3 times
        for c in range(copies):
            name = p["name"].title() if c else p["name"]
            if c and rng.random() < 0.5:                                  # typo in a duplicate
                k = rng.integers(1, len(name) - 1)
                name = name[:k] + name[k + 1:]
            rows.append({
                "name": f"  {name}  " if rng.random() < 0.2 else name,
                "email": p["email"].upper() if c else p["email"],
                "phone": _messy_phone(p["phone"], rng),
                "city": rng.choice(CITIES[p["city"]]),
                "dob": _messy_date(p["dob"], rng),
                "signup_date": _messy_date(pd.Timestamp("2018-01-01")
                                           + pd.Timedelta(days=int(rng.integers(0, 2900))), rng),
                "age": p["age"], "income": p["income"] * rng.uniform(0.95, 1.05),
                "visits": p["visits"], "segment": p["segment"],
            })
    customers = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Inject quality problems
    n = len(customers)
    customers.loc[rng.choice(n, 4, replace=False), "age"] = [-3, 150, 212, 0]
    customers.loc[rng.choice(n, 3, replace=False), "email"] = ["no-at-sign.com", "a@b", "x y@z.com"]
    customers.loc[rng.choice(n, 2, replace=False), "dob"] = ["31/31/1990", "not a date"]
    customers.loc[rng.choice(n, 3, replace=False), "income"] *= 25                 # outliers
    low_income = customers["income"] < customers["income"].quantile(0.4)
    customers.loc[low_income & (rng.random(n) < 0.35), "income"] = np.nan          # not missing at random
    customers.loc[rng.random(n) < 0.08, "visits"] = np.nan
    customers.loc[rng.random(n) < 0.05, "segment"] = np.nan
    customers.insert(0, "customer_id", [f"C{i:04d}" for i in range(n)])
    customers = pd.concat([customers, customers.iloc[[0, 1]]], ignore_index=True)  # exact duplicates

    ids = customers["customer_id"].tolist()
    transactions = pd.DataFrame({
        "transaction_id": range(1, 401),
        "customer_id": [rng.choice(ids) if rng.random() > 0.03 else "C9999" for _ in range(400)],
        "amount": np.round(rng.lognormal(7, 1, 400), 2),
        "transaction_date": [_messy_date(pd.Timestamp("2025-01-01")
                                         + pd.Timedelta(days=int(d)), rng)
                             for d in rng.integers(0, 600, 400)],
    })
    transactions.loc[rng.choice(400, 3, replace=False), "amount"] *= -1
    transactions.loc[rng.choice(400, 4, replace=False), "amount"] *= 40
    transactions.loc[rng.choice(400, 2, replace=False), "transaction_date"] = "2025-13-45"

    contacts = pd.DataFrame({
        "contact_id": range(1, 101),
        "customer_id": [rng.choice(ids) if rng.random() > 0.05 else "C8888" for _ in range(100)],
        "channel": rng.choice(["email", "sms", "call"], 100),
    })
    return customers, transactions, contacts
