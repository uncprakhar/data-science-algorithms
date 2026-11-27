"""Cross-check SQL answers with pandas, and the cleaning pipeline on generated data."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

import cleaning
import logistics_queries as q
from messy_data import CITY_ALIASES, make_messy_database
from seed_database import build


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db") / "test.db")
    build(path, seed=11)
    return path


def table(db, name):
    with sqlite3.connect(db) as conn:
        return pd.read_sql_query(f"SELECT * FROM {name}", conn)


def test_aggregation_matches_pandas(db):
    ours = q.aggregate_carrier_performance(db, 1).set_index("carrier_name")
    s = table(db, "shipments").groupby("carrier_name")["total_freight_cost_usd"]
    assert np.allclose(ours.loc[s.sum().index, "aggregate_volume_usd"], s.sum())
    assert (ours.loc[s.count().index, "total_runs"] == s.count()).all()


def test_variance_matches_pandas(db):
    m = table(db, "shipment_manifests").merge(table(db, "inventory_items"), on="item_id")
    mass = (m["manifest_quantity"] * m["unit_weight_kg"]).groupby(m["shipment_id"]).sum()
    assert q.calculate_manifest_deviation_variance(db) == pytest.approx(mass.var(ddof=0))


def test_hierarchy_queries_are_consistent(db):
    depth = q.calculate_hierarchy_depth_matrix(db).set_index("employee_id")["depth"]
    for emp in [5, 40, 90]:
        assert len(q.trace_management_hierarchy_chain(db, emp)) == depth[emp]
    everyone_below_root = q.extract_downstream_subordinates(db, 1)
    assert len(everyone_below_root) == len(depth) - 1


def test_paths_never_repeat_a_node(db):
    for path in q.generate_multi_leg_connections(db, 1, 7)["path_string"]:
        nodes = path.split("->")
        assert len(nodes) == len(set(nodes))


def test_cleaning_pipeline_finds_duplicates():
    customers, transactions, contacts = make_messy_database(seed=3)
    profile = cleaning.build_database_profile(customers, transactions, contacts,
                                              {"valid_age_range": [0, 120]})
    assert profile["exact_duplicate_counts"]["customers"] == 2
    std = cleaning.standardize_customer_records(customers.drop_duplicates(), CITY_ALIASES)
    assert std["phone"].dropna().str.fullmatch(r"\d{10}").all()
    assert set(std["city"].dropna()) <= set(CITY_ALIASES.values())
    pairs = cleaning.generate_candidate_pairs(std)
    weights = {"name_sim": 3, "email_sim": 2, "phone_agree": 3, "city_agree": 1, "dob_agree": 2}
    decisions = cleaning.classify_candidate_pairs(
        cleaning.compare_candidate_pairs(std, pairs), weights, 0.6, 0.85)
    labels, golden = cleaning.resolve_customer_entities(std, decisions)
    assert len(golden) < len(std)
    assert labels.max() + 1 == len(golden)


def test_model_matrices_do_not_leak_test_statistics():
    customers, _, _ = make_messy_database(seed=4)
    idx = np.arange(len(customers))
    out = cleaning.build_model_ready_matrices(customers, ["income", "visits"], ["segment"],
                                              idx[:100], idx[100:])
    assert np.allclose(out["X_train"][:, :4].mean(axis=0), 0, atol=1e-9)
    assert out["train_medians"]["income"] == pytest.approx(customers["income"][:100].median())
