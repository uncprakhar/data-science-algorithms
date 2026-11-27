# SQL Analytics on a Logistics Network

34 analytical queries in raw SQL (SQLite) over a logistics database of hubs,
routes, shipments, inventory, employees and a bill of materials. Python only
sends the query and receives the result; all the logic is in SQL.

```bash
python seed_database.py   # builds logistics_network.db (synthetic, reproducible)
python demo.py            # runs a tour of the queries
```

## Schema

`nodes` (hubs, ports, warehouses), `routes` (directed edges with distance and
cost), `inventory_items`, `node_inventory`, `shipments`, `shipment_manifests`,
`organizational_hierarchy` (manager pointers) and `bom_components` (assemblies
built from components).

## Query highlights (`logistics_queries.py`)

| SQL feature | Example |
|---|---|
| Joins and anti-joins | items that have never been shipped (`LEFT JOIN … IS NULL`) |
| Aggregation | carrier volume and average cost with `GROUP BY … HAVING` |
| Correlated subqueries / CTEs | employees paid above their own site's average |
| Set operations | `UNION` of active items, `INTERSECT` of schedule windows |
| Window functions | top 3 salaries per site with `ROW_NUMBER() OVER (PARTITION BY …)` |
| String building | barcodes like `NORTH-HUB-0007` with `printf` and `||` |
| Recursive CTEs | reporting chain to the CEO, all subordinates, organisation depth |
| Graph search in SQL | all simple paths up to 4 legs, shortest path, cheapest paths, cycle detection, reachability when a hub is closed |
| Bill of materials | total mass of an assembly, multiplying quantities down every level |

Paths are tracked as delimited strings such as `,1,4,7,`, so a check like
`instr(path, ',7,')` rejects revisiting a node without node 1 matching
inside node 12.

## Sample output

```
=== All routes from node 1 to node 5 in at most 4 legs
   path_string  depth
       1->3->5      2
    1->2->3->5      3
    1->3->4->5      3
 1->2->3->4->5      4
1->25->8->4->5      4

=== Reporting chain from employee 120 up to the top (recursive)
[120, 115, 111, 108, 95, 80, 74, 59, 54, 43, 36, 26, 24, 22, 10, 4, 3, 1]
```

The test suite cross-checks the aggregation, variance and hierarchy queries
against pandas.
