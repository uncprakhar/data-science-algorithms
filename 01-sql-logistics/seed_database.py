"""Create `logistics_network.db`, a synthetic logistics network for the queries.

    python seed_database.py            # default seed 7
    python seed_database.py --seed 3   # a different random network

The data is random but realistic in shape: hubs, ports and warehouses across
regions, directed routes (with cycles), shipments with some missing arrival
times, an employee hierarchy and a bill of materials.
"""
from __future__ import annotations

import argparse
import os
import random
import sqlite3
from datetime import datetime, timedelta

SCHEMA = """
CREATE TABLE nodes (
    node_id INTEGER PRIMARY KEY,
    node_name TEXT NOT NULL,
    city TEXT NOT NULL,
    region TEXT NOT NULL,
    node_type TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    capacity_cubic_meters REAL NOT NULL
);
CREATE TABLE routes (
    route_id INTEGER PRIMARY KEY,
    source_node_id INTEGER NOT NULL REFERENCES nodes(node_id),
    dest_node_id INTEGER NOT NULL REFERENCES nodes(node_id),
    transport_mode TEXT NOT NULL,
    distance_km REAL NOT NULL,
    base_cost_usd REAL NOT NULL,
    seasonal_quarter TEXT NOT NULL,
    route_active INTEGER NOT NULL
);
CREATE TABLE inventory_items (
    item_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_weight_kg REAL NOT NULL,
    unit_volume_m3 REAL NOT NULL,
    is_hazardous INTEGER NOT NULL
);
CREATE TABLE node_inventory (
    node_id INTEGER NOT NULL REFERENCES nodes(node_id),
    item_id INTEGER NOT NULL REFERENCES inventory_items(item_id),
    quantity INTEGER NOT NULL,
    PRIMARY KEY (node_id, item_id)
);
CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    route_id INTEGER NOT NULL REFERENCES routes(route_id),
    carrier_name TEXT NOT NULL,
    departure_timestamp TEXT NOT NULL,
    arrival_timestamp TEXT,
    shipment_status TEXT NOT NULL,
    total_freight_cost_usd REAL NOT NULL
);
CREATE TABLE shipment_manifests (
    shipment_id INTEGER NOT NULL REFERENCES shipments(shipment_id),
    item_id INTEGER NOT NULL REFERENCES inventory_items(item_id),
    manifest_quantity INTEGER NOT NULL,
    PRIMARY KEY (shipment_id, item_id)
);
CREATE TABLE organizational_hierarchy (
    employee_id INTEGER PRIMARY KEY,
    employee_name TEXT NOT NULL,
    manager_employee_id INTEGER REFERENCES organizational_hierarchy(employee_id),
    assigned_node_id INTEGER REFERENCES nodes(node_id),
    role_title TEXT NOT NULL,
    salary_usd REAL NOT NULL
);
CREATE TABLE bom_components (
    master_item_id INTEGER NOT NULL REFERENCES inventory_items(item_id),
    component_item_id INTEGER NOT NULL REFERENCES inventory_items(item_id),
    component_quantity INTEGER NOT NULL,
    PRIMARY KEY (master_item_id, component_item_id)
);
"""

CITIES = {
    "North": ["Delhi", "Chandigarh", "Lucknow"],
    "West": ["Mumbai", "Pune", "Ahmedabad"],
    "South": ["Chennai", "Bengaluru", "Hyderabad"],
    "East": ["Kolkata", "Bhubaneswar", "Guwahati"],
}
NODE_TYPES = ["Hub", "Warehouse", "Port", "RailYard"]
MODES = ["Road", "Rail", "Sea", "Air"]
CARRIERS = ["BlueDart Freight", "Gati Express", "Delhivery Cargo", "Safexpress", "TCI Logistics"]
STATUSES = ["Delivered", "Delayed", "In-Transit", "Cancelled"]
CATEGORIES = ["Electronics", "Pharma", "Textiles", "Auto Parts", "FMCG"]
ROLES = ["Director", "Regional Manager", "Site Manager", "Supervisor", "Associate"]


def build(path: str, seed: int = 7, n_nodes: int = 25, n_items: int = 60,
          n_routes: int = 70, n_shipments: int = 300, n_employees: int = 120) -> None:
    rng = random.Random(seed)
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    # Nodes
    nodes = []
    for node_id in range(1, n_nodes + 1):
        region = rng.choice(list(CITIES))
        city = rng.choice(CITIES[region])
        node_type = rng.choice(NODE_TYPES)
        nodes.append((node_id, f"{city} {node_type} {node_id}", city, region, node_type,
                      round(rng.uniform(8, 30), 4), round(rng.uniform(70, 95), 4),
                      round(rng.uniform(5_000, 200_000), 1)))
    conn.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)", nodes)

    # Routes: a ring guarantees connectivity and cycles; the rest are random
    edges = {(i, i % n_nodes + 1) for i in range(1, n_nodes + 1)}
    while len(edges) < n_routes:
        a, b = rng.sample(range(1, n_nodes + 1), 2)
        edges.add((a, b))
    routes = []
    for route_id, (a, b) in enumerate(sorted(edges), start=1):
        km = round(rng.uniform(50, 2_500), 1)
        routes.append((route_id, a, b, rng.choice(MODES), km, round(km * rng.uniform(0.8, 3.5), 2),
                       f"Q{rng.randint(1, 4)}", int(rng.random() > 0.1)))
    conn.executemany("INSERT INTO routes VALUES (?,?,?,?,?,?,?,?)", routes)

    # Items (a few deliberately duplicated SKUs for the data-quality query)
    items = []
    for item_id in range(1, n_items + 1):
        category = rng.choice(CATEGORIES)
        sku = f"{category[:3].upper()}-{rng.randint(1000, 9999)}"
        if item_id > n_items - 4:
            sku = items[item_id - 30][1]
        items.append((item_id, sku, f"{category} item {item_id}", category,
                      round(rng.uniform(0.2, 40), 3), round(rng.uniform(0.001, 0.5), 4),
                      int(rng.random() < 0.1)))
    conn.executemany("INSERT INTO inventory_items VALUES (?,?,?,?,?,?,?)", items)

    # Stock levels
    stock = {(rng.randint(1, n_nodes), rng.randint(1, n_items)) for _ in range(250)}
    conn.executemany("INSERT INTO node_inventory VALUES (?,?,?)",
                     [(n, i, rng.randint(1, 900)) for n, i in sorted(stock)])

    # Shipments and their manifests (the last 8 items are never shipped)
    start = datetime(2026, 1, 1)
    shipments, manifests = [], set()
    for shipment_id in range(1, n_shipments + 1):
        route_id = rng.randint(1, len(routes))
        depart = start + timedelta(hours=rng.randint(0, 24 * 300))
        status = rng.choices(STATUSES, weights=[6, 2, 1, 1])[0]
        arrive = None
        if status in ("Delivered", "Delayed"):
            hours = rng.uniform(4, 96) * (2.5 if status == "Delayed" else 1)
            arrive = (depart + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        shipments.append((shipment_id, route_id, rng.choice(CARRIERS),
                          depart.strftime("%Y-%m-%d %H:%M:%S"), arrive, status,
                          round(rng.uniform(200, 25_000), 2)))
        for item_id in rng.sample(range(1, n_items - 7), rng.randint(1, 4)):
            manifests.add((shipment_id, item_id))
    conn.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?)", shipments)
    conn.executemany("INSERT INTO shipment_manifests VALUES (?,?,?)",
                     [(s, i, rng.randint(1, 60)) for s, i in sorted(manifests)])

    # Employees: employee 1 is the root; each later employee reports to an earlier one
    employees = [(1, "Employee 1", None, 1, ROLES[0], 250_000.0)]
    level = {1: 0}
    for emp_id in range(2, n_employees + 1):
        manager = rng.randint(max(1, emp_id - 15), emp_id - 1)
        level[emp_id] = min(level[manager] + 1, len(ROLES) - 1)
        salary = round(rng.uniform(30_000, 60_000) * (len(ROLES) - level[emp_id]), 2)
        employees.append((emp_id, f"Employee {emp_id}", manager, rng.randint(1, n_nodes),
                          ROLES[level[emp_id]], salary))
    conn.executemany("INSERT INTO organizational_hierarchy VALUES (?,?,?,?,?,?)", employees)

    # Bill of materials: items 1-10 are assemblies built from higher-numbered items
    bom = set()
    for master in range(1, 11):
        for component in rng.sample(range(master + 1, min(master + 20, n_items)), 3):
            bom.add((master, component))
    conn.executemany("INSERT INTO bom_components VALUES (?,?,?)",
                     [(m, c, rng.randint(1, 5)) for m, c in sorted(bom)])

    conn.commit()
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--path", default="logistics_network.db")
    args = parser.parse_args()
    build(args.path, args.seed)
    print(f"Created {args.path}")
