# SQL on a logistics database

34 queries in plain SQLite, called from Python. Python only runs the query;
the logic is in the SQL.

```
python seed_database.py   # makes logistics_network.db with random data
python demo.py            # runs some of the queries
```

Tables: `nodes` (hubs, ports, warehouses), `routes` (directed, with distance
and cost), `inventory_items`, `node_inventory`, `shipments`,
`shipment_manifests`, `organizational_hierarchy` (each employee has a manager)
and `bom_components` (items made of other items).

What the queries cover:

- joins, and an anti-join for items that were never shipped
- GROUP BY / HAVING for carrier totals
- correlated subqueries (employees paid above their site's average)
- UNION and INTERSECT
- ROW_NUMBER() for the top 3 salaries per site
- recursive CTEs: chain of managers up to the top, everyone under a manager,
  depth of each employee, all paths up to 4 legs, shortest path, cheapest
  paths, cycle detection, reachability with one hub closed, and total weight
  of an item including all its sub-components

Paths are stored as strings like `,1,4,7,` so `instr(path, ',7,')` can check
whether a node was already visited (with the commas, node 1 doesn't match
inside 12).

```
=== All routes from node 1 to node 5 in at most 4 legs
   path_string  depth
       1->3->5      2
    1->2->3->5      3
    1->3->4->5      3
 1->2->3->4->5      4
1->25->8->4->5      4
```
