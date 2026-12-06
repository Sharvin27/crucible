"""SQL analyst environment.

Each episode procedurally generates a fresh e-commerce SQLite database (customers, products, orders,
order_items) and a business question. The agent does NOT see the schema up front: it must explore with
tools, write SQL, and report the answer. Reward = execution-verified exact match against a gold query.

Difficulty 1: single-table aggregates.  2: joins.  3: joins + grouping/ranking/anti-joins.
"""

from __future__ import annotations

import random
import sqlite3
from typing import Any, Dict, List, Tuple

from crucible.envs.base import ToolEnv, ToolSpec, register
from crucible.rewards.verifiers import match_answer

CITIES = ["Austin", "Boston", "Chicago", "Denver", "Miami", "Seattle", "Portland", "Atlanta", "Phoenix"]
CATEGORIES = ["electronics", "books", "toys", "garden", "sports", "beauty"]
STATUSES = ["shipped", "delivered", "cancelled", "returned", "pending"]
FIRST = ["Ava", "Liam", "Mia", "Noah", "Zoe", "Ethan", "Ivy", "Lucas", "Nora", "Omar", "Priya", "Ravi", "Sara",
         "Tariq", "Uma", "Victor", "Wen", "Yara", "Kenji", "Lena"]
LAST = ["Smith", "Garcia", "Chen", "Patel", "Kim", "Nguyen", "Lopez", "Brown", "Singh", "Muller", "Rossi", "Khan"]
ADJ = ["Ultra", "Smart", "Eco", "Pro", "Mini", "Classic", "Turbo", "Zen", "Nova", "Prime"]
NOUN = {
    "electronics": ["Headphones", "Charger", "Speaker", "Monitor", "Keyboard"],
    "books": ["Novel", "Cookbook", "Atlas", "Journal", "Guide"],
    "toys": ["Robot", "Puzzle", "Kite", "Blocks", "Drone"],
    "garden": ["Shovel", "Planter", "Hose", "Rake", "Sprinkler"],
    "sports": ["Racket", "Ball", "Helmet", "Gloves", "Mat"],
    "beauty": ["Serum", "Lotion", "Brush", "Mask", "Balm"],
}

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, signup_year INTEGER);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                     order_date TEXT, status TEXT);
CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(id),
                          product_id INTEGER REFERENCES products(id), quantity INTEGER, unit_price REAL);
"""


def build_database(rng: random.Random) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.executescript(SCHEMA)
    n_cust, n_prod, n_orders = rng.randint(25, 45), rng.randint(15, 30), rng.randint(80, 160)
    names = set()
    customers = []
    for i in range(1, n_cust + 1):
        while True:
            nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if nm not in names:
                names.add(nm)
                break
        customers.append((i, nm, rng.choice(CITIES), rng.randint(2019, 2024)))
    products, pnames = [], set()
    for i in range(1, n_prod + 1):
        cat = rng.choice(CATEGORIES)
        while True:
            nm = f"{rng.choice(ADJ)} {rng.choice(NOUN[cat])}"
            if nm not in pnames:
                pnames.add(nm)
                break
        products.append((i, nm, cat, round(rng.uniform(4, 400), 2)))
    # Leave some customers without orders (for anti-join questions).
    active = rng.sample([c[0] for c in customers], k=int(n_cust * 0.8))
    orders, items, item_id = [], [], 1
    for oid in range(1, n_orders + 1):
        year, month, day = rng.randint(2022, 2024), rng.randint(1, 12), rng.randint(1, 28)
        orders.append((oid, rng.choice(active), f"{year}-{month:02d}-{day:02d}",
                       rng.choices(STATUSES, weights=[5, 6, 1, 1, 1])[0]))
        for _ in range(rng.randint(1, 4)):
            p = rng.choice(products)
            items.append((item_id, oid, p[0], rng.randint(1, 5), p[3]))
            item_id += 1
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
    conn.commit()
    return conn


# Each template: difficulty -> builder(rng, conn) -> (question, gold_sql, answer_kind)
def _q_count_orders_status(rng, conn):
    s = rng.choice(STATUSES[:3])
    return (f"How many orders have status '{s}'?",
            f"SELECT COUNT(*) FROM orders WHERE status = '{s}'", "number")


def _q_customers_city(rng, conn):
    c = rng.choice(CITIES)
    return (f"How many customers live in {c}?", f"SELECT COUNT(*) FROM customers WHERE city = '{c}'", "number")


def _q_most_expensive_cat(rng, conn):
    cat = rng.choice(CATEGORIES)
    return (f"What is the name of the most expensive product in the '{cat}' category? "
            "If there are no such products answer NONE.",
            f"SELECT name FROM products WHERE category = '{cat}' ORDER BY price DESC LIMIT 1", "text")


def _q_orders_city_year(rng, conn):
    c, y = rng.choice(CITIES), rng.randint(2022, 2024)
    return (f"How many orders were placed in {y} by customers who live in {c}?",
            f"SELECT COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.id "
            f"WHERE c.city = '{c}' AND substr(o.order_date, 1, 4) = '{y}'", "number")


def _q_revenue_category(rng, conn):
    cat = rng.choice(CATEGORIES)
    return (f"What is the total revenue (sum of quantity * unit_price) from '{cat}' products across all orders "
            "that were not cancelled? Round to 2 decimals.",
            f"SELECT ROUND(COALESCE(SUM(oi.quantity * oi.unit_price), 0), 2) FROM order_items oi "
            f"JOIN products p ON oi.product_id = p.id JOIN orders o ON oi.order_id = o.id "
            f"WHERE p.category = '{cat}' AND o.status != 'cancelled'", "number")


def _q_distinct_buyers(rng, conn):
    name = rng.choice([r[0] for r in conn.execute("SELECT name FROM products")])
    return (f"How many distinct customers have bought the product '{name}'?",
            f"SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
            f"JOIN products p ON p.id = oi.product_id WHERE p.name = '{name}'", "number")


def _q_top_spender(rng, conn):
    return ("Which customer (full name) has the highest total spend (sum of quantity * unit_price) on "
            "delivered orders?",
            "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id JOIN order_items oi "
            "ON oi.order_id = o.id WHERE o.status = 'delivered' GROUP BY c.id "
            "ORDER BY SUM(oi.quantity * oi.unit_price) DESC LIMIT 1", "text")


def _q_busiest_month(rng, conn):
    y = rng.randint(2022, 2024)
    return (f"In {y}, which month number (1-12) had the most orders? If tied, give the smallest month.",
            f"SELECT CAST(substr(order_date, 6, 2) AS INTEGER) AS m FROM orders "
            f"WHERE substr(order_date, 1, 4) = '{y}' GROUP BY m ORDER BY COUNT(*) DESC, m ASC LIMIT 1", "number")


def _q_no_orders(rng, conn):
    return ("How many customers have never placed an order?",
            "SELECT COUNT(*) FROM customers WHERE id NOT IN (SELECT customer_id FROM orders)", "number")


def _q_top_cities(rng, conn):
    return ("List the top 3 cities by number of distinct customers who placed at least one order, "
            "most first (ties broken alphabetically), comma-separated.",
            "SELECT c.city FROM customers c WHERE c.id IN (SELECT customer_id FROM orders) GROUP BY c.city "
            "ORDER BY COUNT(*) DESC, c.city ASC LIMIT 3", "list")


def _q_best_seller_cat(rng, conn):
    cat = rng.choice(CATEGORIES)
    return (f"Which '{cat}' product sold the most units in total (ties: alphabetical by name)? "
            "Answer NONE if none were sold.",
            f"SELECT p.name FROM products p JOIN order_items oi ON oi.product_id = p.id "
            f"WHERE p.category = '{cat}' GROUP BY p.id ORDER BY SUM(oi.quantity) DESC, p.name ASC LIMIT 1", "text")


TEMPLATES = {
    1: [_q_count_orders_status, _q_customers_city, _q_most_expensive_cat],
    2: [_q_orders_city_year, _q_revenue_category, _q_distinct_buyers],
    3: [_q_top_spender, _q_busiest_month, _q_no_orders, _q_top_cities, _q_best_seller_cat],
}


@register("sql")
class SQLEnv(ToolEnv):
    max_turns = 10
    instructions = (
        "You are a data analyst with read-only access to a SQLite database. The schema is unknown: explore it "
        "with tools, write SQL, verify your result, then answer. Answers must be the bare value "
        "(a number, a name, or a comma-separated list), nothing else."
    )
    row_limit = 20

    def __init__(self, max_turns=None):
        super().__init__(max_turns)
        self.conn: sqlite3.Connection | None = None
        self.gold: Any = None
        self.kind = "number"
        self.gold_sql = ""

    def _generate_task(self, seed: int, difficulty: int) -> str:
        rng = random.Random(seed)
        if self.conn is not None:
            self.conn.close()
        self.conn = build_database(rng)
        level = max(1, min(3, difficulty))
        question, self.gold_sql, self.kind = rng.choice(TEMPLATES[level])(rng, self.conn)
        rows = self.conn.execute(self.gold_sql).fetchall()
        if self.kind == "list":
            self.gold = [r[0] for r in rows]
        else:
            self.gold = rows[0][0] if rows and rows[0][0] is not None else "NONE"
        return question

    def tools(self) -> List[ToolSpec]:
        return [
            ToolSpec("list_tables", "List all tables in the database."),
            ToolSpec("describe_table", "Show the columns and types of a table.", {"table": {"type": "string"}}),
            ToolSpec("run_sql", f"Run a read-only SELECT query (max {self.row_limit} rows returned).",
                     {"query": {"type": "string"}}),
        ]

    def call_tool(self, name: str, args: Dict[str, Any]) -> str:
        assert self.conn is not None
        if name == "list_tables":
            rows = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            return ", ".join(r[0] for r in rows)
        if name == "describe_table":
            table = str(args.get("table", ""))
            if not table.isidentifier():
                return "Error: invalid table name"
            cols = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
            if not cols:
                return f"Error: no such table {table!r}"
            return "\n".join(f"{c[1]} {c[2]}" for c in cols)
        if name == "run_sql":
            q = str(args.get("query", "")).strip().rstrip(";")
            if not q.lower().startswith(("select", "with")) or ";" in q:
                return "Error: only a single read-only SELECT/WITH statement is allowed"
            cur = self.conn.execute(q)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(self.row_limit + 1)
            more = len(rows) > self.row_limit
            lines = [" | ".join(cols)] + [" | ".join(str(v) for v in r) for r in rows[: self.row_limit]]
            if more:
                lines.append(f"... (truncated to {self.row_limit} rows)")
            return "\n".join(lines) if rows else " | ".join(cols) + "\n(0 rows)"
        raise ValueError(name)

    def grade(self, answer: str) -> Tuple[float, Dict[str, Any]]:
        ok = match_answer(answer, self.gold, self.kind)
        used_sql = any(c["name"] == "run_sql" for c in self.tool_calls)
        return (1.0 if ok else 0.0), {"success": ok, "gold": self.gold, "used_sql": used_sql}

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
