"""Build the synthetic database and run a tour of the queries."""
import os
import sqlite3

import pandas as pd

import logistics_queries as q
from seed_database import build

pd.set_option("display.width", 120)
DB = q.DB_PATH
if not os.path.exists(DB):
    build(DB)

with sqlite3.connect(DB) as conn:
    sku = conn.execute("SELECT sku FROM inventory_items WHERE item_id = "
                       "(SELECT MIN(item_id) FROM node_inventory)").fetchone()[0]
    assembly_sku = conn.execute("SELECT sku FROM inventory_items WHERE item_id = 1").fetchone()[0]
    deepest = conn.execute("SELECT MAX(employee_id) FROM organizational_hierarchy").fetchone()[0]


def show(title, result, rows=5):
    print(f"\n=== {title}")
    if isinstance(result, pd.DataFrame):
        print(f"({len(result)} rows)")
        print(result.head(rows).to_string(index=False))
    else:
        print(result)


show("Longest delayed shipments", q.identify_highest_transit_delays(DB, "Delayed"))
show("Carriers with at least 50 runs", q.aggregate_carrier_performance(DB, 50))
show("Items never shipped (anti-join)", q.isolate_unreferenced_inventory_items(DB))
show("Employees paid above their node's average", q.locate_outlier_salaries_by_hub(DB))
show("Top 3 salaries per node (window function)", q.slice_top_salaries_per_node(DB), rows=6)
show("Duplicate SKUs (data-quality check)", q.isolate_duplicate_skus(DB))
show("Hubs with the costliest slow shipments", q.evaluate_high_density_cost_centers(DB))
show("Variance of shipment mass (kg^2)", round(q.calculate_manifest_deviation_variance(DB), 1))

show(f"Reporting chain from employee {deepest} up to the top (recursive)",
     q.trace_management_hierarchy_chain(DB, deepest))
show("Organisation depth per employee", q.calculate_hierarchy_depth_matrix(DB))
show("All routes from node 1 to node 5 in at most 4 legs",
     q.generate_multi_leg_connections(DB, 1, 5), rows=8)
show("Shortest distance node 1 -> node 9 (km)", q.find_shortest_distance_route(DB, 1, 9))
show("Cheapest paths node 1 -> node 6", q.trace_accumulated_transit_costs(DB, 1, 6))
show("Is node 9 reachable from node 1 if node 2 is closed?",
     q.evaluate_hub_reachability_matrix(DB, 1, 9, 2))
show(f"Bill-of-materials mass of assembly {assembly_sku} (kg)",
     round(q.compute_bom_packaging_mass(DB, assembly_sku), 2))
show(f"Units of {sku} within two hops of where it is stocked",
     q.evaluate_transitive_asset_flows(DB, sku))
