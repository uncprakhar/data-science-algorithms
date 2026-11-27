"""SQL analytics on a logistics network database (SQLite).

Every answer is computed by a raw SQL query fired from Python through
sqlite3 / pandas: filtering, joins, aggregation, correlated subqueries,
set operations, NULL handling, string building, window functions, and
recursive common table expressions for graph and hierarchy traversal.

Run `python seed_database.py` first to create `logistics_network.db`.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any

import pandas as pd

DB_PATH = "logistics_network.db"


# ---------------------------------------------------------------------------
# Execution helpers
# ---------------------------------------------------------------------------
def _read_sql(db_path: str, query: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def _read_sql_with_regex(db_path: str, query: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    """SQLite has no built-in REGEXP, so register Python's re.search as one."""
    conn = sqlite3.connect(db_path)
    conn.create_function("REGEXP", 2,
                         lambda pattern, value: int(value is not None and re.search(pattern, value) is not None))
    try:
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def _scalar(db_path: str, query: str, params: tuple[Any, ...] = ()) -> Any:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(query, params).fetchone()
    return None if row is None else row[0]


# ===========================================================================
# Part 1: SQL foundations
# ===========================================================================
def build_operational_audit_schema(db_path: str | None = None) -> str:
    """DDL for an audit-log table: surrogate key, timestamp default, NOT NULL
    columns and a uniqueness constraint against duplicate events.
    Creates the table when a database path is given."""
    query = """
    CREATE TABLE IF NOT EXISTS operational_audit_logs (
        audit_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        event_time   TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP,
        actor_id     INTEGER NOT NULL,
        action_code  TEXT    NOT NULL,
        entity_name  TEXT    NOT NULL,
        entity_key   TEXT    NOT NULL,
        payload_json TEXT,
        UNIQUE (actor_id, action_code, entity_name, entity_key)
    );
    """
    if db_path:
        with sqlite3.connect(db_path) as conn:
            conn.execute(query)
    return query


def extract_bounded_capacity_nodes(db_path: str, min_cap: float, max_cap: float) -> pd.DataFrame:
    query = """
    SELECT node_id, node_name, capacity_cubic_meters
    FROM nodes
    WHERE capacity_cubic_meters BETWEEN ? AND ?
    ORDER BY capacity_cubic_meters DESC, node_id;
    """
    return _read_sql(db_path, query, (min_cap, max_cap))


def identify_highest_transit_delays(db_path: str, status_flag: str) -> pd.DataFrame:
    """Shipments with a given status, longest transit time first."""
    query = """
    SELECT shipment_id, carrier_name, departure_timestamp, arrival_timestamp,
           (julianday(arrival_timestamp) - julianday(departure_timestamp)) * 24 AS transit_hours
    FROM shipments
    WHERE shipment_status = ? AND arrival_timestamp IS NOT NULL
    ORDER BY transit_hours DESC, shipment_id;
    """
    return _read_sql(db_path, query, (status_flag,))


def append_freight_risk_profiles(db_path: str, baseline_limit: float) -> pd.DataFrame:
    query = """
    SELECT route_id, base_cost_usd,
           CASE WHEN base_cost_usd > ? THEN 'High-Cost-Tier'
                ELSE 'Standard-Cost-Tier'
           END AS risk_tier
    FROM routes
    ORDER BY route_id;
    """
    return _read_sql(db_path, query, (baseline_limit,))


def verify_candidate_presence(db_path: str, sku_id: str, node_id: int) -> bool:
    """Is the item with this SKU stocked at this node?"""
    query = """
    SELECT COUNT(*)
    FROM node_inventory AS ni
    JOIN inventory_items AS ii ON ii.item_id = ni.item_id
    WHERE ii.sku = ? AND ni.node_id = ?;
    """
    return int(_scalar(db_path, query, (sku_id, node_id)) or 0) > 0


def calculate_shipment_manifest_mass(db_path: str, shipment_id: int) -> float:
    query = """
    SELECT COALESCE(SUM(sm.manifest_quantity * ii.unit_weight_kg), 0.0)
    FROM shipment_manifests AS sm
    JOIN inventory_items AS ii ON ii.item_id = sm.item_id
    WHERE sm.shipment_id = ?;
    """
    return float(_scalar(db_path, query, (shipment_id,)) or 0.0)


def isolate_unreferenced_inventory_items(db_path: str) -> pd.DataFrame:
    """Anti-join: catalogue items that never appear on any shipment."""
    query = """
    SELECT ii.item_id, ii.sku, ii.product_name
    FROM inventory_items AS ii
    LEFT JOIN shipment_manifests AS sm ON sm.item_id = ii.item_id
    WHERE sm.item_id IS NULL
    ORDER BY ii.item_id;
    """
    return _read_sql(db_path, query)


def filter_sku_by_regex_pattern(db_path: str, exact_regex: str) -> list[str]:
    query = """
    SELECT sku
    FROM inventory_items
    WHERE sku REGEXP ?
    ORDER BY sku;
    """
    return _read_sql_with_regex(db_path, query, (exact_regex,))["sku"].tolist()


def sequence_carrier_allocations(db_path: str) -> pd.DataFrame:
    """Most expensive shipments first; ties ordered by a custom status ranking."""
    query = """
    SELECT carrier_name, shipment_status, total_freight_cost_usd,
           CASE shipment_status
                WHEN 'Delivered'  THEN 0
                WHEN 'Delayed'    THEN 1
                WHEN 'In-Transit' THEN 2
                ELSE 3
           END AS delay_rank
    FROM shipments
    ORDER BY total_freight_cost_usd DESC, delay_rank, carrier_name;
    """
    return _read_sql(db_path, query)


def identify_high_density_warehouses(db_path: str, asset_threshold: int) -> list[int]:
    """Correlated subquery: nodes holding more than `asset_threshold` units in total."""
    query = """
    SELECT n.node_id
    FROM nodes AS n
    WHERE (SELECT COALESCE(SUM(ni.quantity), 0)
           FROM node_inventory AS ni
           WHERE ni.node_id = n.node_id) > ?
    ORDER BY n.node_id;
    """
    return [int(x) for x in _read_sql(db_path, query, (asset_threshold,))["node_id"]]


def filter_routes_by_source_inclusion(db_path: str, valid_source_types: list[str]) -> pd.DataFrame:
    placeholders = ", ".join("?" for _ in valid_source_types)
    query = f"""
    SELECT r.route_id, r.source_node_id, n.node_type, r.transport_mode
    FROM routes AS r
    JOIN nodes AS n ON n.node_id = r.source_node_id
    WHERE n.node_type IN ({placeholders})
    ORDER BY r.route_id;
    """
    return _read_sql(db_path, query, tuple(valid_source_types))


def aggregate_carrier_performance(db_path: str, minimum_runs: int) -> pd.DataFrame:
    query = """
    SELECT carrier_name,
           COUNT(*)                   AS total_runs,
           SUM(total_freight_cost_usd) AS aggregate_volume_usd,
           AVG(total_freight_cost_usd) AS mean_run_cost_usd
    FROM shipments
    GROUP BY carrier_name
    HAVING COUNT(*) >= ?
    ORDER BY aggregate_volume_usd DESC;
    """
    return _read_sql(db_path, query, (minimum_runs,))


def locate_outlier_salaries_by_hub(db_path: str) -> pd.DataFrame:
    """Employees paid above the average of their own node, with the gap."""
    query = """
    WITH node_avg AS (
        SELECT assigned_node_id, AVG(salary_usd) AS avg_salary
        FROM organizational_hierarchy
        GROUP BY assigned_node_id
    )
    SELECT e.employee_id, e.employee_name, e.assigned_node_id, e.salary_usd,
           e.salary_usd - a.avg_salary AS deviation_from_node_mean
    FROM organizational_hierarchy AS e
    JOIN node_avg AS a ON a.assigned_node_id = e.assigned_node_id
    WHERE e.salary_usd > a.avg_salary
    ORDER BY deviation_from_node_mean DESC;
    """
    return _read_sql(db_path, query)


def extract_active_item_ids(db_path: str) -> pd.DataFrame:
    """UNION: items that are either stocked somewhere or have been shipped."""
    query = """
    SELECT item_id FROM node_inventory
    UNION
    SELECT item_id FROM shipment_manifests
    ORDER BY item_id;
    """
    return _read_sql(db_path, query)


def compute_cartesian_density_space(db_path: str) -> int:
    """Size of the CROSS JOIN, counted in SQL without materialising it."""
    return int(_scalar(db_path, "SELECT COUNT(*) FROM nodes CROSS JOIN inventory_items;") or 0)


def isolate_overlapping_schedule_runs(db_path: str, start_bound: str, end_bound: str) -> pd.DataFrame:
    """INTERSECT: shipments that depart after the start bound and arrive before
    the end bound (an unknown arrival never qualifies)."""
    query = """
    SELECT shipment_id FROM shipments WHERE departure_timestamp >= ?
    INTERSECT
    SELECT shipment_id FROM shipments
    WHERE COALESCE(arrival_timestamp, '9999-12-31 23:59:59') <= ?
    ORDER BY shipment_id;
    """
    return _read_sql(db_path, query, (start_bound, end_bound))


def calculate_manifest_deviation_variance(db_path: str) -> float:
    """Population variance of total shipment mass, computed entirely in SQL."""
    query = """
    WITH per_shipment AS (
        SELECT sm.shipment_id, SUM(sm.manifest_quantity * ii.unit_weight_kg) AS mass
        FROM shipment_manifests AS sm
        JOIN inventory_items AS ii ON ii.item_id = sm.item_id
        GROUP BY sm.shipment_id
    )
    SELECT AVG(mass * mass) - AVG(mass) * AVG(mass)
    FROM per_shipment;
    """
    return float(_scalar(db_path, query) or 0.0)


def identify_high_inventory_nodes(db_path: str) -> pd.DataFrame:
    """Nodes whose total stock is above the average total stock per node."""
    query = """
    WITH totals AS (
        SELECT node_id, SUM(quantity) AS total_quantity
        FROM node_inventory
        GROUP BY node_id
    )
    SELECT node_id, total_quantity
    FROM totals
    WHERE total_quantity > (SELECT AVG(total_quantity) FROM totals)
    ORDER BY total_quantity DESC;
    """
    return _read_sql(db_path, query)


def remap_missing_timestamps(db_path: str) -> pd.DataFrame:
    """COALESCE replaces a missing arrival with a far-future sentinel."""
    query = """
    SELECT shipment_id, departure_timestamp,
           COALESCE(arrival_timestamp, '2099-12-31 23:59:59') AS resolved_arrival_timestamp
    FROM shipments
    ORDER BY shipment_id;
    """
    return _read_sql(db_path, query)


def build_standardized_barcodes(db_path: str) -> pd.DataFrame:
    """String building: REGION-TYPE-0042 style codes."""
    query = """
    SELECT node_id,
           UPPER(region || '-' || node_type || '-' || printf('%04d', node_id)) AS tracking_barcode
    FROM nodes
    ORDER BY node_id;
    """
    return _read_sql(db_path, query)


def project_metric_conversions(db_path: str) -> pd.DataFrame:
    query = """
    SELECT route_id, distance_km, distance_km * 0.621371 AS distance_miles
    FROM routes
    ORDER BY route_id;
    """
    return _read_sql(db_path, query)


def isolate_duplicate_skus(db_path: str) -> pd.DataFrame:
    query = """
    SELECT sku, COUNT(*) AS duplicate_count
    FROM inventory_items
    GROUP BY sku
    HAVING COUNT(*) > 1
    ORDER BY duplicate_count DESC, sku;
    """
    return _read_sql(db_path, query)


def slice_top_salaries_per_node(db_path: str) -> pd.DataFrame:
    """Window function: the three highest-paid employees at every node."""
    query = """
    SELECT employee_id, employee_name, assigned_node_id, salary_usd, salary_rank
    FROM (
        SELECT employee_id, employee_name, assigned_node_id, salary_usd,
               ROW_NUMBER() OVER (PARTITION BY assigned_node_id
                                  ORDER BY salary_usd DESC, employee_id) AS salary_rank
        FROM organizational_hierarchy
        WHERE assigned_node_id IS NOT NULL
    )
    WHERE salary_rank <= 3
    ORDER BY assigned_node_id, salary_rank;
    """
    return _read_sql(db_path, query)


def cross_reference_route_intersections(db_path: str) -> pd.DataFrame:
    """Self-join: an inbound route that ends where an outbound route starts."""
    query = """
    SELECT r1.route_id AS inbound_route_id,
           r2.route_id AS outbound_route_id,
           r1.dest_node_id AS intersection_node_id
    FROM routes AS r1
    JOIN routes AS r2 ON r1.dest_node_id = r2.source_node_id
    WHERE r1.route_id < r2.route_id
    ORDER BY intersection_node_id, inbound_route_id, outbound_route_id;
    """
    return _read_sql(db_path, query)


def evaluate_high_density_cost_centers(db_path: str) -> pd.DataFrame:
    """Source hubs ranked by the freight cost of their slower-than-average shipments."""
    query = """
    WITH shipment_times AS (
        SELECT n.node_id, n.node_name, s.total_freight_cost_usd,
               (julianday(COALESCE(s.arrival_timestamp, s.departure_timestamp))
                - julianday(s.departure_timestamp)) * 24 AS transit_hours
        FROM shipments AS s
        JOIN routes AS r ON r.route_id = s.route_id
        JOIN nodes  AS n ON n.node_id  = r.source_node_id
    )
    SELECT node_id, node_name,
           COUNT(*)                    AS shipment_count,
           SUM(total_freight_cost_usd) AS aggregate_hub_freight_usd,
           AVG(total_freight_cost_usd) AS mean_freight_usd
    FROM shipment_times
    WHERE transit_hours > (SELECT AVG(transit_hours) FROM shipment_times)
    GROUP BY node_id, node_name
    ORDER BY aggregate_hub_freight_usd DESC;
    """
    return _read_sql(db_path, query)


# ===========================================================================
# Part 2: recursive queries (hierarchies and graphs)
# ===========================================================================
# Paths are tracked as ',1,4,7,' strings so `instr(path, ',7,')` can reject
# revisiting a node; the commas stop node 1 from matching inside node 12.

def trace_management_hierarchy_chain(db_path: str, start_employee_id: int) -> list[int]:
    """Walk up the reporting chain from an employee to the top."""
    query = """
    WITH RECURSIVE chain(employee_id, manager_employee_id, depth) AS (
        SELECT employee_id, manager_employee_id, 1
        FROM organizational_hierarchy
        WHERE employee_id = ?
        UNION ALL
        SELECT e.employee_id, e.manager_employee_id, c.depth + 1
        FROM organizational_hierarchy AS e
        JOIN chain AS c ON e.employee_id = c.manager_employee_id
        WHERE c.depth < 50
    )
    SELECT employee_id FROM chain ORDER BY depth;
    """
    return [int(x) for x in _read_sql(db_path, query, (start_employee_id,))["employee_id"]]


def extract_downstream_subordinates(db_path: str, manager_id: int) -> list[int]:
    """Everyone who reports to this manager, directly or indirectly."""
    query = """
    WITH RECURSIVE subordinates(employee_id, depth) AS (
        SELECT employee_id, 1
        FROM organizational_hierarchy
        WHERE manager_employee_id = ?
        UNION ALL
        SELECT e.employee_id, s.depth + 1
        FROM organizational_hierarchy AS e
        JOIN subordinates AS s ON e.manager_employee_id = s.employee_id
        WHERE s.depth < 50
    )
    SELECT employee_id FROM subordinates ORDER BY employee_id;
    """
    return [int(x) for x in _read_sql(db_path, query, (manager_id,))["employee_id"]]


def generate_multi_leg_connections(db_path: str, origin_id: int, terminal_id: int) -> pd.DataFrame:
    """All simple paths of up to 4 legs from origin to terminal."""
    query = """
    WITH RECURSIVE paths(current_node, path, depth) AS (
        SELECT ?, ',' || ? || ',', 0
        UNION ALL
        SELECT r.dest_node_id, p.path || r.dest_node_id || ',', p.depth + 1
        FROM paths AS p
        JOIN routes AS r ON r.source_node_id = p.current_node
        WHERE p.depth < 4
          AND instr(p.path, ',' || r.dest_node_id || ',') = 0
    )
    SELECT replace(trim(path, ','), ',', '->') AS path_string, depth
    FROM paths
    WHERE current_node = ? AND depth > 0
    ORDER BY depth, path_string;
    """
    return _read_sql(db_path, query, (origin_id, origin_id, terminal_id))


def find_shortest_distance_route(db_path: str, origin_id: int, terminal_id: int) -> float:
    """Shortest total distance over simple paths of up to 5 legs."""
    query = """
    WITH RECURSIVE paths(current_node, total_km, path, depth) AS (
        SELECT ?, 0.0, ',' || ? || ',', 0
        UNION ALL
        SELECT r.dest_node_id, p.total_km + r.distance_km,
               p.path || r.dest_node_id || ',', p.depth + 1
        FROM paths AS p
        JOIN routes AS r ON r.source_node_id = p.current_node
        WHERE p.depth < 5
          AND instr(p.path, ',' || r.dest_node_id || ',') = 0
    )
    SELECT MIN(total_km) FROM paths WHERE current_node = ? AND depth > 0;
    """
    return float(_scalar(db_path, query, (origin_id, origin_id, terminal_id)) or 0.0)


def scan_network_cyclic_dependencies(db_path: str) -> list[int]:
    """Nodes at which a walk of up to 6 legs first returns to a node it already visited."""
    query = """
    WITH RECURSIVE walk(current_node, path, cycle_node, depth) AS (
        SELECT dest_node_id,
               ',' || source_node_id || ',' || dest_node_id || ',',
               CASE WHEN source_node_id = dest_node_id THEN dest_node_id END,
               1
        FROM routes
        UNION ALL
        SELECT r.dest_node_id,
               w.path || r.dest_node_id || ',',
               CASE WHEN instr(w.path, ',' || r.dest_node_id || ',') > 0 THEN r.dest_node_id END,
               w.depth + 1
        FROM walk AS w
        JOIN routes AS r ON r.source_node_id = w.current_node
        WHERE w.depth < 6 AND w.cycle_node IS NULL
    )
    SELECT DISTINCT cycle_node FROM walk WHERE cycle_node IS NOT NULL ORDER BY cycle_node;
    """
    return [int(x) for x in _read_sql(db_path, query)["cycle_node"]]


def evaluate_transitive_asset_flows(db_path: str, item_sku: str) -> int:
    """Units of an item held at nodes within two route hops of any node stocking it."""
    query = """
    WITH RECURSIVE item AS (
        SELECT item_id FROM inventory_items WHERE sku = ? LIMIT 1
    ),
    reachable(node_id, depth) AS (
        SELECT ni.node_id, 0
        FROM node_inventory AS ni JOIN item ON ni.item_id = item.item_id
        UNION
        SELECT r.dest_node_id, rc.depth + 1
        FROM reachable AS rc
        JOIN routes AS r ON r.source_node_id = rc.node_id
        WHERE rc.depth < 2
    )
    SELECT COALESCE(SUM(ni.quantity), 0)
    FROM node_inventory AS ni JOIN item ON ni.item_id = item.item_id
    WHERE ni.node_id IN (SELECT node_id FROM reachable);
    """
    return int(_scalar(db_path, query, (item_sku,)) or 0)


def compute_bom_packaging_mass(db_path: str, master_sku: str) -> float:
    """Bill of materials explosion: total mass of an item and all its
    sub-components, multiplying quantities down every level."""
    query = """
    WITH RECURSIVE bom(item_id, multiplier) AS (
        SELECT item_id, 1 FROM inventory_items WHERE sku = ?
        UNION ALL
        SELECT bc.component_item_id, b.multiplier * bc.component_quantity
        FROM bom AS b
        JOIN bom_components AS bc ON bc.master_item_id = b.item_id
    )
    SELECT COALESCE(SUM(b.multiplier * ii.unit_weight_kg), 0.0)
    FROM bom AS b JOIN inventory_items AS ii ON ii.item_id = b.item_id;
    """
    return float(_scalar(db_path, query, (master_sku,)) or 0.0)


def evaluate_hub_reachability_matrix(db_path: str, source_node_id: int, target_node_id: int,
                                     blocked_node_id: int) -> bool:
    """Can the target be reached (within 6 legs) if one hub is shut down?"""
    query = """
    WITH RECURSIVE reach(node_id, path, depth) AS (
        SELECT ?, ',' || ? || ',', 0
        WHERE ? <> ?
        UNION ALL
        SELECT r.dest_node_id, rc.path || r.dest_node_id || ',', rc.depth + 1
        FROM reach AS rc
        JOIN routes AS r ON r.source_node_id = rc.node_id
        WHERE rc.depth < 6
          AND r.dest_node_id <> ?
          AND instr(rc.path, ',' || r.dest_node_id || ',') = 0
    )
    SELECT COUNT(*) FROM reach WHERE node_id = ?;
    """
    params = (source_node_id, source_node_id, source_node_id, blocked_node_id,
              blocked_node_id, target_node_id)
    return int(_scalar(db_path, query, params) or 0) > 0


def trace_accumulated_transit_costs(db_path: str, start_node: int, end_node: int) -> pd.DataFrame:
    """Every simple path (up to 5 legs) from start to end with its total cost, cheapest first."""
    query = """
    WITH RECURSIVE paths(current_node, total_cost, path, depth) AS (
        SELECT ?, 0.0, ',' || ? || ',', 0
        UNION ALL
        SELECT r.dest_node_id, p.total_cost + r.base_cost_usd,
               p.path || r.dest_node_id || ',', p.depth + 1
        FROM paths AS p
        JOIN routes AS r ON r.source_node_id = p.current_node
        WHERE p.depth < 5
          AND instr(p.path, ',' || r.dest_node_id || ',') = 0
    )
    SELECT replace(trim(path, ','), ',', '->') AS path_string, total_cost, depth
    FROM paths
    WHERE current_node = ? AND depth > 0
    ORDER BY total_cost;
    """
    return _read_sql(db_path, query, (start_node, start_node, end_node))


def calculate_hierarchy_depth_matrix(db_path: str) -> pd.DataFrame:
    """Depth of every employee below the top of the organisation (top = 1)."""
    query = """
    WITH RECURSIVE levels(employee_id, employee_name, depth) AS (
        SELECT employee_id, employee_name, 1
        FROM organizational_hierarchy
        WHERE manager_employee_id IS NULL
        UNION ALL
        SELECT e.employee_id, e.employee_name, l.depth + 1
        FROM organizational_hierarchy AS e
        JOIN levels AS l ON e.manager_employee_id = l.employee_id
    )
    SELECT employee_id, employee_name, depth FROM levels ORDER BY employee_id;
    """
    return _read_sql(db_path, query)
