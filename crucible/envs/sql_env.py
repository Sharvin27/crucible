"""SQL analyst environment.

Each episode procedurally generates a fresh e-commerce SQLite database (customers, products, orders,
order_items) and a business question. The agent does NOT see the schema up front: it must explore with
tools, write SQL, and report the answer. Reward = execution-verified exact match against a gold query.

Difficulty 1: single-table aggregates.  2: joins.  3: joins + grouping/ranking/anti-joins.
4: 3-4 table joins with HAVING, ratios, date ranges, anti-joins.  5: window functions, nested aggregates, running totals.
"""

from __future__ import annotations

import random
import re
import sqlite3
from typing import Any, Callable, Dict, List, Tuple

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

# Question types used only by the test split, so a held-out score needs new SQL and not a remembered query.
def _t_cheap_products(rng, conn):
    x = rng.choice([25, 50, 100, 150, 200])
    return (f"How many products cost less than {x}?", f"SELECT COUNT(*) FROM products WHERE price < {x}", "number")


def _t_signups_after(rng, conn):
    y = rng.randint(2019, 2022)
    return (f"How many customers signed up after {y}?",
            f"SELECT COUNT(*) FROM customers WHERE signup_year > {y}", "number")


def _t_avg_price(rng, conn):
    cat = rng.choice(CATEGORIES)
    return (f"What is the average price of products in the '{cat}' category, rounded to 2 decimals? "
            "If there are no such products answer 0.",
            f"SELECT ROUND(COALESCE(AVG(price), 0), 2) FROM products WHERE category = '{cat}'", "number")


def _t_units_city(rng, conn):
    c = rng.choice(CITIES)
    return (f"How many units (sum of quantity) were ordered in total by customers who live in {c}? "
            "If there are none answer 0.",
            f"SELECT COALESCE(SUM(oi.quantity), 0) FROM order_items oi JOIN orders o ON oi.order_id = o.id "
            f"JOIN customers c ON o.customer_id = c.id WHERE c.city = '{c}'", "number")


def _t_orders_with_category(rng, conn):
    cat = rng.choice(CATEGORIES)
    return (f"How many different orders contain at least one '{cat}' product?",
            f"SELECT COUNT(DISTINCT oi.order_id) FROM order_items oi JOIN products p ON oi.product_id = p.id "
            f"WHERE p.category = '{cat}'", "number")


def _t_status_value(rng, conn):
    s, y = rng.choice(STATUSES[:3]), rng.randint(2022, 2024)
    return (f"What is the total value (sum of quantity * unit_price) of orders placed in {y} with status '{s}'? "
            "Round to 2 decimals; if there are none answer 0.",
            f"SELECT ROUND(COALESCE(SUM(oi.quantity * oi.unit_price), 0), 2) FROM order_items oi "
            f"JOIN orders o ON oi.order_id = o.id WHERE o.status = '{s}' AND substr(o.order_date, 1, 4) = '{y}'",
            "number")


def _t_never_sold(rng, conn):
    return ("How many products do not appear in any order?",
            "SELECT COUNT(*) FROM products WHERE id NOT IN (SELECT product_id FROM order_items)", "number")


def _t_repeat_customers(rng, conn):
    k = rng.randint(3, 6)
    return (f"How many customers placed at least {k} orders?",
            f"SELECT COUNT(*) FROM (SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) >= {k})",
            "number")


def _t_largest_order(rng, conn):
    return ("What is the id of the order with the highest total value (sum of quantity * unit_price)? "
            "If tied, give the smallest id.",
            "SELECT order_id FROM order_items GROUP BY order_id "
            "ORDER BY SUM(quantity * unit_price) DESC, order_id ASC LIMIT 1", "number")


TEST_TEMPLATES = {
    1: [_t_cheap_products, _t_signups_after, _t_avg_price],
    2: [_t_units_city, _t_orders_with_category, _t_status_value],
    3: [_t_never_sold, _t_repeat_customers, _t_largest_order],
}


# ---- difficulty 4 and 5 -----------------------------------------------------------------------------------------------
# These builders return a fourth value: queries with a common mistake (no DISTINCT, wrong denominator, a filter left
# out). A question is only asked when none of them gives the right answer, so a bad habit is never rewarded by luck.
VALUE = "SUM(oi.quantity * oi.unit_price)"
MONEY = "sum of quantity * unit_price"
YEAR = "substr(o.order_date, 1, 4)"
SALES = "orders o JOIN order_items oi ON oi.order_id = o.id"
FULL = f"{SALES} JOIN products p ON p.id = oi.product_id JOIN customers c ON c.id = o.customer_id"
PER_CUSTOMER = "PARTITION BY o.customer_id ORDER BY o.order_date, o.id"
DAYS_SINCE_LAST = f"julianday(o.order_date) - julianday(LAG(o.order_date) OVER ({PER_CUSTOMER}))"
SCOPES = [
    ("Ignore cancelled orders.", "o.status != 'cancelled'"),
    ("Ignore cancelled and returned orders.", "o.status NOT IN ('cancelled', 'returned')"),
    ("Use only orders with status 'shipped' or 'delivered'.", "o.status IN ('shipped', 'delivered')"),
]


def _q4_big_spenders(rng, conn):
    x, y = 100 * rng.randint(5, 30), rng.randint(2022, 2024)
    done = " AND o.status IN ('shipped', 'delivered')"

    def sql(key, extra=done):
        return (f"SELECT COUNT(*) FROM (SELECT {key} FROM {SALES} WHERE {YEAR} = '{y}'{extra} "
                f"GROUP BY {key} HAVING {VALUE} > {x})")

    return (f"How many customers spent more than {x} in total ({MONEY}) on orders placed in {y} that have status "
            "'shipped' or 'delivered'?", sql("o.customer_id"), "number", [sql("o.id"), sql("o.customer_id", "")])


def _q4_units_between(rng, conn):
    cat, (a, b), y = rng.choice(CATEGORIES), rng.sample(CITIES, 2), rng.randint(2022, 2023)
    lo = f"{y}-{rng.randint(1, 9):02d}-{rng.randint(2, 28):02d}"
    hi = f"{y + 1}-{rng.randint(1, 12):02d}-{rng.randint(1, 27):02d}"
    rest = (f"FROM {FULL} WHERE p.category = '{cat}' AND c.city IN ('{a}', '{b}') "
            f"AND o.order_date BETWEEN '{lo}' AND '{hi}'")
    return (f"How many units (sum of quantity) of '{cat}' products were ordered from {lo} to {hi} (both days included) "
            f"by customers who live in {a} or {b}?",
            f"SELECT SUM(oi.quantity) {rest}", "number", [f"SELECT COUNT(*) {rest}"])


def _q4_mixed_orders(rng, conn):
    k, y = rng.randint(2, 4), rng.randint(2022, 2024)

    def sql(count):
        return (f"SELECT COUNT(*) FROM (SELECT o.id FROM {SALES} JOIN products p ON p.id = oi.product_id "
                f"WHERE {YEAR} = '{y}' GROUP BY o.id HAVING {count} >= {k})")

    return (f"How many orders placed in {y} contain products from at least {k} different categories?",
            sql("COUNT(DISTINCT p.category)"), "number", [sql("COUNT(*)"), sql("COUNT(DISTINCT p.id)")])


def _q4_category_never_bought(rng, conn):
    cat = rng.choice(CATEGORIES)
    buyers = f"SELECT o.customer_id FROM {FULL} WHERE p.category = '{cat}'"
    return (f"How many customers have placed at least one order but never ordered any '{cat}' product?",
            f"SELECT COUNT(DISTINCT customer_id) FROM orders WHERE customer_id NOT IN ({buyers})", "number",
            [f"SELECT COUNT(*) FROM customers WHERE id NOT IN ({buyers})",
             f"SELECT COUNT(DISTINCT o.customer_id) FROM {FULL} WHERE p.category != '{cat}'"])


def _q4_order_value(rng, conn):
    c, (note, keep) = rng.choice(CITIES), rng.choice(SCOPES)
    rest = f"FROM {SALES} JOIN customers c ON c.id = o.customer_id WHERE c.city = '{c}' AND {keep}"
    return (f"{note} What is the average value of the orders placed by customers who live in {c}? The value of an order "
            f"is the {MONEY} over all its items. Round to 2 decimals.",
            f"SELECT ROUND(AVG(v), 2) FROM (SELECT {VALUE} AS v {rest} GROUP BY o.id)", "number",
            [f"SELECT ROUND(AVG(oi.quantity * oi.unit_price), 2) {rest}",
             f"SELECT ROUND(AVG(v), 2) FROM (SELECT {VALUE} AS v {rest} GROUP BY o.customer_id)"])


def _q4_category_share(rng, conn):
    cat, y = rng.choice(CATEGORIES), rng.randint(2022, 2024)

    def sql(amount, where):
        return (f"SELECT ROUND(100.0 * SUM(CASE WHEN p.category = '{cat}' THEN {amount} ELSE 0 END) / SUM({amount}), 2) "
                f"FROM {FULL}{where}")

    money, in_year = "oi.quantity * oi.unit_price", f" WHERE {YEAR} = '{y}'"
    return (f"What percentage of the total revenue ({MONEY}, all orders) of {y} came from '{cat}' products? "
            "Round to 2 decimals.", sql(money, in_year), "number", [sql("oi.quantity", in_year), sql(money, "")])


def _q4_top_products(rng, conn):
    y, (note, keep) = rng.randint(2022, 2024), rng.choice(SCOPES)

    def sql(key):
        return (f"SELECT p.name FROM {FULL} WHERE {YEAR} = '{y}' AND {keep} GROUP BY p.id "
                f"ORDER BY {key} DESC, p.name LIMIT 3")

    return (f"{note} List the names of the 3 products with the highest revenue ({MONEY}) in {y}, highest first (ties: "
            "alphabetical), comma-separated.", sql(VALUE), "list", [sql("SUM(oi.quantity)")])


def _q4_widest_choice(rng, conn):
    note, keep = rng.choice(SCOPES)

    def sql(count):
        return f"SELECT c.name FROM {FULL} WHERE {keep} GROUP BY c.id ORDER BY {count} DESC, c.name LIMIT 1"

    return (f"{note} Which customer (full name) has bought the most different products? If tied, give the name that "
            "comes first alphabetically.", sql("COUNT(DISTINCT oi.product_id)"), "text", [sql("COUNT(*)")])


def _q4_popular_products(rng, conn):
    k, (note, keep) = rng.randint(4, 12), rng.choice(SCOPES)

    def sql(count):
        return (f"SELECT COUNT(*) FROM (SELECT oi.product_id FROM {SALES} WHERE {keep} "
                f"GROUP BY oi.product_id HAVING {count} >= {k})")

    return (f"{note} How many products were bought by at least {k} different customers?",
            sql("COUNT(DISTINCT o.customer_id)"), "number", [sql("COUNT(*)"), sql("COUNT(DISTINCT o.id)")])


def _q4_status_rate(rng, conn):
    cat, s = rng.choice(CATEGORIES), rng.choice(STATUSES[:2])

    def sql(d):
        return (f"SELECT ROUND(100.0 * COUNT({d}CASE WHEN o.status = '{s}' THEN o.id END) / COUNT({d}o.id), 2) "
                f"FROM {FULL} WHERE p.category = '{cat}'")

    return (f"Of all orders that contain at least one '{cat}' product, what percentage has status '{s}'? "
            "Round to 2 decimals.", sql("DISTINCT "), "number", [sql("")])


def _q4_unit_difference(rng, conn):
    (a, b), y = rng.sample(CATEGORIES, 2), rng.randint(2022, 2024)

    def sql(amount):
        return (f"SELECT SUM(CASE WHEN p.category = '{a}' THEN {amount} ELSE -{amount} END) FROM {FULL} "
                f"WHERE p.category IN ('{a}', '{b}') AND {YEAR} = '{y}'")

    return (f"Take the number of units (sum of quantity) of '{a}' products ordered in {y} and subtract the number of "
            f"units of '{b}' products ordered in {y}. What is the result? It can be negative.",
            sql("oi.quantity"), "number", [sql("1")])


def _q4_every_year(rng, conn):
    note, keep = rng.choice(SCOPES)

    def sql(cond):
        return (f"SELECT COUNT(*) FROM (SELECT o.customer_id FROM orders o WHERE {keep} "
                f"GROUP BY o.customer_id HAVING {cond})")

    return (f"{note} How many customers placed at least one order in each of the years 2022, 2023 and 2024?",
            sql(f"COUNT(DISTINCT {YEAR}) = 3"), "number", [sql("COUNT(*) >= 3")])


def _q5_best_per_category(rng, conn):
    note, keep = rng.choice(SCOPES)

    def sql(rank, where=keep):
        return (f"WITH s AS (SELECT p.name, p.category, p.price, SUM(oi.quantity) AS units, {VALUE} AS value FROM {FULL} "
                f"WHERE {where} GROUP BY p.id), r AS (SELECT price, ROW_NUMBER() OVER (PARTITION BY category "
                f"ORDER BY {rank} DESC, name) AS n FROM s) SELECT ROUND(SUM(price), 2) FROM r WHERE n = 1")

    return (f"{note} For every category, find the product that sold the most units (ties: alphabetically first name). "
            "What do the prices of these products, one per category, add up to?",
            sql("units"), "number", [sql("value"), sql("price")])


def _q5_nth_orders(rng, conn):
    (note, keep), (n, word) = rng.choice(SCOPES), rng.choice([(2, "second"), (3, "third")])

    def sql(order="o.order_date, o.id", where=keep):
        return (f"WITH r AS (SELECT o.id, ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY {order}) AS n "
                f"FROM orders o WHERE {where}) SELECT ROUND({VALUE}, 2) FROM r JOIN order_items oi ON oi.order_id = r.id "
                f"WHERE r.n = {n}")

    return (f"{note} Sort the orders of each customer by order_date, then by id. What is the total value ({MONEY}) of "
            f"all orders that are the {word} order of their customer? Round to 2 decimals.",
            sql(), "number", [sql("o.id"), sql(where="1")])


def _q5_monthly_jump(rng, conn):
    y, (note, keep) = rng.randint(2022, 2024), rng.choice(SCOPES)

    def sql(where):
        return ("WITH RECURSIVE m(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM m WHERE n < 12), "
                f"s AS (SELECT CAST(substr(o.order_date, 6, 2) AS INTEGER) AS n, {VALUE} AS v FROM {SALES} "
                f"WHERE {YEAR} = '{y}' AND {where} GROUP BY 1), "
                "r AS (SELECT COALESCE(s.v, 0) - LAG(COALESCE(s.v, 0)) OVER (ORDER BY m.n) AS d "
                "FROM m LEFT JOIN s ON s.n = m.n) SELECT ROUND(MAX(d), 2) FROM r")

    return (f"{note} Compute the revenue ({MONEY}) of each calendar month of {y}; a month without orders has revenue 0. "
            f"What is the largest increase from one month to the next within {y}? Round to 2 decimals.",
            sql(keep), "number", [sql("1")])


def _q5_above_average(rng, conn):
    note, keep = rng.choice(SCOPES)
    spend = f"WITH s AS (SELECT {VALUE} AS v FROM {SALES} WHERE {keep} GROUP BY o.customer_id) "
    above = "SELECT ROUND(SUM(v), 2) FROM s WHERE v > (SELECT SUM(v) FROM s) / "
    return (f"{note} Compute the total spend ({MONEY}) of every customer who has at least one such order. Add up only the "
            "totals that are higher than the average of all these totals. What is the sum? Round to 2 decimals.",
            spend + above + "(SELECT COUNT(*) FROM s)", "number", [spend + above + "(SELECT COUNT(*) FROM customers)"])


def _q5_running_total(rng, conn):
    s, y = rng.choice(STATUSES[:2]), rng.randint(2022, 2024)
    where = f"{YEAR} = '{y}' AND o.status = '{s}'"
    total = conn.execute(f"SELECT COALESCE({VALUE}, 0) FROM {SALES} WHERE {where}").fetchone()[0]
    x = 100 * max(1, int(total * rng.randint(30, 80) / 10_000))

    def sql(cond):
        return (f"SELECT order_date FROM (SELECT o.order_date, SUM({VALUE}) OVER (ORDER BY o.order_date) AS t FROM {SALES} "
                f"WHERE {cond} GROUP BY o.order_date) WHERE t >= {x} ORDER BY order_date LIMIT 1")

    return (f"Go through the orders of {y} with status '{s}' by date and add up their value ({MONEY}). On which date does "
            f"the running total first reach {x}? Answer as YYYY-MM-DD.",
            sql(where), "text", [sql(f"{YEAR} = '{y}'")])


def _q5_longest_gap(rng, conn):
    note, keep = rng.choice(SCOPES)
    return (f"{note} What is the longest time in days between two consecutive orders of the same customer?",
            f"SELECT CAST(MAX(d) AS INTEGER) FROM (SELECT {DAYS_SINCE_LAST} AS d FROM orders o WHERE {keep})", "number",
            [f"SELECT MAX(julianday(b) - julianday(a)) FROM (SELECT MIN(o.order_date) AS a, MAX(o.order_date) AS b "
             f"FROM orders o WHERE {keep} GROUP BY o.customer_id)"])


def _q5_products_for_share(rng, conn):
    pct, (note, keep) = rng.choice([50, 60, 70, 80, 90]), rng.choice(SCOPES)

    def sql(where):
        return (f"WITH s AS (SELECT {VALUE} AS v FROM {SALES} WHERE {where} GROUP BY oi.product_id), "
                "r AS (SELECT SUM(v) OVER (ORDER BY v DESC ROWS UNBOUNDED PRECEDING) AS t FROM s) "
                f"SELECT COUNT(*) + 1 FROM r WHERE t < {pct} * (SELECT SUM(v) FROM s) / 100")

    return (f"{note} Sort the products by revenue ({MONEY}), highest first. How many products from the top of this list "
            f"are needed to reach at least {pct}% of the total revenue?", sql(keep), "number", [sql("1")])


def _q5_category_growth(rng, conn):
    y, (note, keep) = rng.randint(2022, 2023), rng.choice(SCOPES)

    def sql(group, where=keep):
        return (f"SELECT ROUND(MAX(d), 2) FROM (SELECT SUM(CASE WHEN {YEAR} = '{y}' THEN -1 ELSE 1 END * oi.quantity * "
                f"oi.unit_price) AS d FROM {FULL} WHERE {YEAR} IN ('{y}', '{y + 1}') AND {where}{group}) WHERE d > 0")

    by_category = " GROUP BY p.category"
    return (f"{note} For each category, compare the revenue ({MONEY}) of {y + 1} with that of {y}. By how much did the "
            "revenue of the category with the largest increase go up? Round to 2 decimals.",
            sql(by_category), "number", [sql(""), sql(by_category, "1")])


def _q5_median_order(rng, conn):
    s, y = rng.choice(STATUSES[:2]), rng.randint(2022, 2024)
    values = f"SELECT {VALUE} AS v FROM {SALES} WHERE o.status = '{s}' AND {YEAR} = '{y}' GROUP BY o.id"
    return (f"What is the median value ({MONEY}) of the orders placed in {y} with status '{s}'? With an even number of "
            "orders, take the mean of the two middle values. Round to 2 decimals.",
            "SELECT ROUND(AVG(v), 2) FROM (SELECT v, ROW_NUMBER() OVER (ORDER BY v) AS n, COUNT(*) OVER () AS c "
            f"FROM ({values})) WHERE n IN ((c + 1) / 2, (c + 2) / 2)", "number",
            [f"SELECT ROUND(AVG(v), 2) FROM ({values})"])


def _q5_first_order(rng, conn):
    cat, (note, keep) = rng.choice(CATEGORIES), rng.choice(SCOPES)

    def sql(count, where):
        return (f"WITH f AS (SELECT o.id, ROW_NUMBER() OVER ({PER_CUSTOMER}) AS n FROM orders o WHERE {where}) "
                f"SELECT COUNT({count}) FROM f JOIN order_items oi ON oi.order_id = f.id "
                f"JOIN products p ON p.id = oi.product_id WHERE f.n = 1 AND p.category = '{cat}'")

    return (f"{note} For how many customers did the first order (earliest order_date; ties: lowest id) contain at least "
            f"one '{cat}' product?", sql("DISTINCT f.id", keep), "number", [sql("*", keep), sql("DISTINCT f.id", "1")])


def _q5_retention(rng, conn):
    (a, b), (note, keep) = rng.choice([(2022, 2023), (2022, 2024), (2023, 2024)]), rng.choice(SCOPES)

    def sql(first, where, group="1"):
        return (f"WITH f AS (SELECT o.customer_id AS id, {first} AS y FROM orders o WHERE {where} GROUP BY {group}) "
                "SELECT ROUND(100.0 * SUM(id IN (SELECT o.customer_id FROM orders o "
                f"WHERE {YEAR} = '{b}' AND {where})) / COUNT(*), 2) FROM f WHERE y = '{a}'")

    return (f"{note} Take the customers whose first order was placed in {a}. What percentage of them also placed an order "
            f"in {b}? Round to 2 decimals.", sql(f"MIN({YEAR})", keep), "number",
            [sql(f"MIN({YEAR})", "1")] + ([sql(YEAR, keep, "1, 2")] if a > 2022 else []))  # 2022 is the first year


def _q5_bought_together(rng, conn):
    top = conn.execute(f"SELECT p.name FROM {FULL} GROUP BY p.id ORDER BY COUNT(DISTINCT o.id) DESC, p.name LIMIT 8")
    name = rng.choice([r[0] for r in top])
    ranked = "GROUP BY q.id ORDER BY COUNT(DISTINCT b.order_id) DESC, q.name LIMIT 1"
    return (f"Which other product appears most often in the same order as '{name}'? Count each order once; if tied, give "
            "the name that comes first alphabetically.",
            "SELECT q.name FROM products p JOIN order_items a ON a.product_id = p.id JOIN order_items b "
            "ON b.order_id = a.order_id AND b.product_id != p.id JOIN products q ON q.id = b.product_id "
            f"WHERE p.name = '{name}' {ranked}", "text",
            [f"SELECT q.name FROM order_items b JOIN products q ON q.id = b.product_id WHERE q.name != '{name}' {ranked}"])


TEMPLATES.update({
    4: [_q4_big_spenders, _q4_units_between, _q4_mixed_orders, _q4_category_never_bought, _q4_order_value,
        _q4_category_share, _q4_top_products, _q4_widest_choice, _q4_popular_products, _q4_status_rate,
        _q4_unit_difference, _q4_every_year],
    5: [_q5_best_per_category, _q5_nth_orders, _q5_monthly_jump, _q5_above_average, _q5_running_total, _q5_longest_gap,
        _q5_products_for_share, _q5_category_growth, _q5_median_order, _q5_first_order, _q5_retention,
        _q5_bought_together],
})


# Test-only question types for difficulty 4 and 5.
def _t4_single_category_orders(rng, conn):
    cat, (note, keep) = rng.choice(CATEGORIES), rng.choice(SCOPES)

    def sql(cond):
        return (f"SELECT COUNT(*) FROM (SELECT o.id FROM {SALES} JOIN products p ON p.id = oi.product_id WHERE {keep} "
                f"GROUP BY o.id HAVING {cond})")

    return (f"{note} How many orders consist only of '{cat}' products?", sql(f"SUM(p.category != '{cat}') = 0"), "number",
            [sql(f"SUM(p.category = '{cat}') > 0")])


def _t4_lost_customers(rng, conn):
    y, (note, keep) = rng.randint(2022, 2023), rng.choice(SCOPES)

    def sql(count):
        return (f"SELECT COUNT({count}) FROM orders o WHERE {keep} AND {YEAR} = '{y}' AND o.customer_id NOT IN "
                f"(SELECT o.customer_id FROM orders o WHERE {keep} AND {YEAR} = '{y + 1}')")

    return (f"{note} How many customers placed an order in {y} but none in {y + 1}?", sql("DISTINCT o.customer_id"),
            "number", [sql("*")])


def _t4_orders_per_customer(rng, conn):
    c = rng.choice(CITIES)

    def sql(join):
        return (f"SELECT ROUND(1.0 * COUNT(o.id) / COUNT(DISTINCT c.id), 2) FROM customers c {join} orders o "
                f"ON o.customer_id = c.id WHERE c.city = '{c}'")

    return (f"What is the average number of orders per customer for the customers who live in {c}? Customers without any "
            "order count as 0. Round to 2 decimals.", sql("LEFT JOIN"), "number", [sql("JOIN")])


def _t4_above_category_average(rng, conn):
    sql = "SELECT COUNT(*) FROM products p WHERE p.price > (SELECT AVG(q.price) FROM products q{})"
    return ("How many products cost more than the average price of the products in their own category?",
            sql.format(" WHERE q.category = p.category"), "number", [sql.format("")])


def _t4_weekend_orders(rng, conn):
    y = rng.randint(2020, 2023)

    def sql(days, since):
        return ("SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
                f"WHERE strftime('%w', o.order_date) IN {days}{since}")

    since = f" AND c.signup_year >= {y}"
    return (f"How many orders were placed on a Saturday or Sunday by customers who signed up in {y} or later?",
            sql("('0', '6')", since), "number", [sql("('5', '6')", since), sql("('0', '6')", "")])


def _t4_both_categories(rng, conn):
    a, b = rng.sample(CATEGORIES, 2)

    def sql(count):
        return (f"SELECT COUNT(*) FROM (SELECT oi.order_id FROM order_items oi JOIN products p ON p.id = oi.product_id "
                f"WHERE p.category IN ('{a}', '{b}') GROUP BY oi.order_id HAVING {count})")

    return (f"How many orders contain at least one '{a}' product and also at least one '{b}' product?",
            sql("COUNT(DISTINCT p.category) = 2"), "number", [sql("COUNT(*) >= 2"), sql("COUNT(*) >= 1")])


def _t4_signup_year_orders(rng, conn):
    note, keep = rng.choice(SCOPES)

    def sql(op, where=keep):
        return (f"SELECT ROUND({VALUE}, 2) FROM {SALES} JOIN customers c ON c.id = o.customer_id "
                f"WHERE CAST({YEAR} AS INTEGER) {op} c.signup_year AND {where}")

    return (f"{note} What is the total value ({MONEY}) of the orders that were placed in the same calendar year in which "
            "their customer signed up? Round to 2 decimals.", sql("="), "number", [sql(">="), sql("=", "1")])


def _t4_never_sold_in_city(rng, conn):
    c = rng.choice(CITIES)

    def sql(cond):
        return (f"SELECT name FROM products WHERE id {cond} ORDER BY price DESC, name LIMIT 1")

    sold = f"SELECT oi.product_id FROM {FULL} WHERE c.city"
    return (f"What is the name of the most expensive product that no customer living in {c} has ever ordered? "
            "If tied, give the name that comes first alphabetically.",
            sql(f"NOT IN ({sold} = '{c}')"), "text", [sql(f"IN ({sold} != '{c}')")])


def _t5_last_order_status(rng, conn):
    s, y = rng.choice(STATUSES[:2]), rng.randint(2020, 2022)

    def sql(order):
        return (f"SELECT COUNT(*) FROM (SELECT o.status, ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY {order}) "
                f"AS n FROM orders o JOIN customers c ON c.id = o.customer_id WHERE c.signup_year >= {y}) "
                f"WHERE n = 1 AND status = '{s}'")

    return (f"For how many of the customers who signed up in {y} or later does the most recent order (latest order_date; "
            f"ties: highest id) have status '{s}'?",
            sql("o.order_date DESC, o.id DESC"), "number", [sql("o.id DESC"), sql("o.order_date, o.id")])


def _t5_quick_reorders(rng, conn):
    days, (note, keep) = rng.choice([30, 45, 60, 90, 120]), rng.choice(SCOPES)

    def sql(gap, where=keep):
        return f"SELECT COUNT(*) FROM (SELECT {gap} AS d FROM orders o WHERE {where}) WHERE d <= {days}"

    return (f"{note} How many orders were placed at most {days} days after the previous order of the same customer?",
            sql(DAYS_SINCE_LAST), "number",
            [sql(DAYS_SINCE_LAST.replace("PARTITION BY o.customer_id ", "")), sql(DAYS_SINCE_LAST, "1")])


def _t5_top_customers_share(rng, conn):
    k, (note, keep) = rng.choice([3, 4, 5, 10]), rng.choice(SCOPES)

    def sql(key, where=keep):
        return (f"WITH s AS (SELECT {VALUE} AS v FROM {SALES} WHERE {where} GROUP BY {key}) SELECT ROUND(100.0 * "
                f"(SELECT SUM(v) FROM (SELECT v FROM s ORDER BY v DESC LIMIT {k})) / (SELECT SUM(v) FROM s), 2)")

    return (f"{note} What percentage of the total revenue ({MONEY}) comes from the {k} customers with the highest total "
            "spend? Round to 2 decimals.", sql("o.customer_id"), "number", [sql("o.id"), sql("o.customer_id", "1")])


def _t5_best_three_months(rng, conn):
    y, (note, keep) = rng.randint(2022, 2024), rng.choice(SCOPES)

    def sql(step):
        return (f"WITH RECURSIVE m(n) AS (SELECT 1 UNION ALL SELECT n + {step} FROM m WHERE n + {step} <= 10) SELECT MAX(("
                f"SELECT COUNT(*) FROM orders o WHERE {keep} AND {YEAR} = '{y}' AND CAST(substr(o.order_date, 6, 2) AS "
                "INTEGER) BETWEEN m.n AND m.n + 2)) FROM m")

    return (f"{note} What is the highest number of orders placed in any 3 consecutive calendar months within {y} "
            "(January to March, February to April, and so on)?", sql(1), "number", [sql(3)])


def _t5_favourite_category(rng, conn):
    cat, (note, keep) = rng.choice(CATEGORIES), rng.choice(SCOPES)

    def sql(key, n):
        return (f"SELECT COUNT(*) FROM (SELECT p.category, ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY {key} "
                f"DESC, p.category) AS n FROM {FULL} WHERE {keep} GROUP BY o.customer_id, p.category) "
                f"WHERE category = '{cat}'{n}")

    return (f"{note} For every customer, find the category on which that customer spent the most money ({MONEY}; ties: "
            f"alphabetically first category). For how many customers is it '{cat}'?",
            sql(VALUE, " AND n = 1"), "number", [sql("SUM(oi.quantity)", " AND n = 1"), sql(VALUE, "")])


def _t5_longest_streak(rng, conn):
    k, (note, keep) = rng.randint(2, 4), rng.choice(SCOPES)
    months = (f"WITH m AS (SELECT {YEAR} * 12 + substr(o.order_date, 6, 2) AS i FROM orders o WHERE {keep} "
              f"GROUP BY i HAVING COUNT(*) >= {k}) ")
    return (f"{note} Look at the calendar months from January 2022 to December 2024. What is the longest run of "
            f"consecutive months in which at least {k} orders were placed in every month?",
            months + "SELECT MAX(c) FROM (SELECT COUNT(*) AS c FROM (SELECT i - ROW_NUMBER() OVER (ORDER BY i) AS g FROM m) "
            "GROUP BY g)", "number", [months + "SELECT COUNT(*) FROM m"])


def _t5_city_dominance(rng, conn):
    note, keep = rng.choice(SCOPES)

    def sql(size):
        return (f"WITH s AS (SELECT c.city, {VALUE} AS v FROM {SALES} JOIN customers c ON c.id = o.customer_id WHERE {keep} "
                "GROUP BY c.id) SELECT ROUND(MAX(share), 2) FROM (SELECT 100.0 * MAX(v) / SUM(v) AS share FROM s "
                f"GROUP BY city HAVING COUNT(*) >= {size})")

    return (f"{note} Look only at cities in which at least 3 customers have placed such an order. What is the highest "
            f"percentage of a city's revenue ({MONEY}) that comes from a single customer? Round to 2 decimals.",
            sql(3), "number", [sql(1)])


def _t5_growing_customers(rng, conn):
    note, keep = rng.choice(SCOPES)
    spend = ", ".join(f"SUM(CASE WHEN {YEAR} = '{y}' THEN oi.quantity * oi.unit_price ELSE 0 END) AS y{y}"
                      for y in (2022, 2023, 2024))

    def sql(cond):
        return (f"SELECT ROUND(SUM(y2024), 2) FROM (SELECT {spend} FROM {SALES} WHERE {keep} GROUP BY o.customer_id) "
                f"WHERE {cond}")

    return (f"{note} Take the customers who spent more ({MONEY}) in 2023 than in 2022 and also more in 2024 than in 2023; "
            "a year without orders counts as 0. How much did these customers spend in 2024 in total? Round to 2 decimals.",
            sql("y2023 > y2022 AND y2024 > y2023"), "number", [sql("y2024 > y2022"), sql("y2023 > y2022")])


def _t5_price_gap(rng, conn):
    def sql(rank):
        return ("SELECT ROUND(MAX(price - below), 2) FROM (SELECT price, LEAD(price) OVER w AS below, ROW_NUMBER() OVER w "
                f"AS n FROM products WINDOW w AS (PARTITION BY category ORDER BY price DESC)){rank}")

    return ("For each category with at least two products, compute how much more the most expensive product costs than the "
            "second most expensive one. What is the largest of these differences? Round to 2 decimals.",
            sql(" WHERE n = 1"), "number", [sql("")])


def _t5_yearly_champions(rng, conn):
    note, keep = rng.choice(SCOPES)

    def sql(key):
        return (f"SELECT name FROM (SELECT c.name, {YEAR} AS y, ROW_NUMBER() OVER (PARTITION BY {YEAR} ORDER BY {key} DESC, "
                f"c.name) AS n FROM {SALES} JOIN customers c ON c.id = o.customer_id WHERE {keep} GROUP BY y, c.id) "
                "WHERE n = 1 ORDER BY y")

    return (f"{note} Which customer spent the most money ({MONEY}) in each year? Give the full names for 2022, 2023 and "
            "2024 in this order, comma-separated. If tied, use the name that comes first alphabetically.",
            sql(VALUE), "list", [sql("COUNT(DISTINCT o.id)")])


TEST_TEMPLATES.update({
    4: [_t4_single_category_orders, _t4_lost_customers, _t4_orders_per_customer, _t4_above_category_average,
        _t4_weekend_orders, _t4_both_categories, _t4_signup_year_orders, _t4_never_sold_in_city],
    5: [_t5_last_order_status, _t5_quick_reorders, _t5_top_customers_share, _t5_best_three_months,
        _t5_favourite_category, _t5_longest_streak, _t5_city_dominance, _t5_growing_customers, _t5_price_gap,
        _t5_yearly_champions],
})


def run_gold(conn: sqlite3.Connection, sql: str, kind: str) -> Any:
    rows = conn.execute(sql).fetchall()
    if kind == "list":
        return [r[0] for r in rows]
    return rows[0][0] if rows and rows[0][0] is not None else "NONE"


def same_answer(answer: Any, gold: Any, kind: str) -> bool:
    return match_answer(", ".join(map(str, answer)) if kind == "list" else str(answer), gold, kind)


def hard_question(rng: random.Random, conn: sqlite3.Connection,
                  builders: List[Callable]) -> Tuple[str, str, str, List[str], str]:
    """Redraw until the answer is not trivial and no common mistake reaches it. Returns (question, gold SQL, answer kind,
    wrong queries, question type)."""
    while True:
        build = rng.choice(builders)
        for _ in range(8):
            question, sql, kind, wrong = build(rng, conn)
            gold = run_gold(conn, sql, kind)
            if gold not in (0, "NONE", []) and not any(same_answer(run_gold(conn, w, kind), gold, kind) for w in wrong):
                return question, sql, kind, wrong, build.__name__.lstrip("_")


# ---- habits: wrong methods that a policy can pick up ------------------------------------------------------------------
_STATUS = re.compile(r"(?:\b\w+\.)?status (?:(?:!=|=) '\w+'|(?:NOT )?IN \([^)]*\))")
_CATEGORY = re.compile(r"((?:\b\w+\.)?)category = '(\w+)'")


def habit_queries(question: str, gold_sql: str) -> Dict[str, str]:
    """What a policy with a wrong habit would run instead of ``gold_sql``. Habits that make no difference to this question
    are left out. Every entry was seen in, or is one step from, a mistake of a trained model (docs/HABITS.md)."""
    no_distinct = gold_sql.replace("DISTINCT ", "")
    out = {
        "uses DISTINCT only when the question says 'distinct'": gold_sql if "distinct" in question.lower() else no_distinct,
        "never uses DISTINCT": no_distinct,
        "searches for a category in the product name": _CATEGORY.sub(r"\1name LIKE '%\2%'", gold_sql),
        "counts rows instead of adding up amounts": re.sub(r"\bSUM\((?!CASE)", "COUNT(", gold_sql),
        "forgets the filter on order status": _STATUS.sub("1", gold_sql),
    }
    return {label: sql for label, sql in out.items() if sql != gold_sql}


def habit_answers(conn: sqlite3.Connection, question: str, gold_sql: str, kind: str) -> Dict[str, Any]:
    out = {}
    for label, sql in habit_queries(question, gold_sql).items():
        try:
            out[label] = run_gold(conn, sql, kind)
        except sqlite3.Error:
            out[label] = "NONE"  # the habit does not even give a valid query here
    return out


@register("sql")
class SQLEnv(ToolEnv):
    max_turns = 10
    instructions = (
        "You are a data analyst with read-only access to a SQLite database. The schema is unknown: explore it "
        "with tools, write SQL, verify your result, then answer. Answers must be the bare value "
        "(a number, a name, or a comma-separated list), nothing else."
    )
    row_limit = 20
    train_templates = TEMPLATES
    step_limit = 500  # x 100k SQLite VM steps per query (about a second)

    def __init__(self, max_turns=None):
        super().__init__(max_turns)
        self.conn: sqlite3.Connection | None = None
        self.gold: Any = None
        self.kind = "number"
        self.gold_sql = ""
        self.wrong_sql: List[str] = []  # difficulty 4-5: common mistakes, all known to miss the gold answer
        self.question_type = ""  # difficulty 4-5: builder name, reported in the info dict

    def _generate_task(self, seed: int, difficulty: int) -> str:
        rng = random.Random(seed)
        if self.conn is not None:
            self.conn.close()
        self.conn = build_database(rng)
        level = max(1, min(5, difficulty))
        templates = TEST_TEMPLATES if self.split == "test" else self.train_templates
        self.wrong_sql, self.question_type = [], ""
        if level > 3:
            question, self.gold_sql, self.kind, self.wrong_sql, self.question_type = self._draw_hard(rng, templates[level])
        else:
            question, self.gold_sql, self.kind = self._draw(rng, templates[level])
        self.gold = run_gold(self.conn, self.gold_sql, self.kind)
        self.conn.execute("PRAGMA query_only = ON")  # WITH ... DELETE gets past the check for SELECT/WITH
        return question

    def _draw(self, rng: random.Random, builders: List[Callable]) -> Tuple[str, str, str]:
        return rng.choice(builders)(rng, self.conn)

    def _draw_hard(self, rng: random.Random, builders: List[Callable]) -> Tuple[str, str, str, List[str], str]:
        return hard_question(rng, self.conn, builders)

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
            steps = iter(range(self.step_limit))  # a runaway recursive query must not hang the rollout
            self.conn.set_progress_handler(lambda: next(steps, None) is None, 100_000)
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
        info = {"success": ok, "gold": self.gold, "used_sql": used_sql}
        if self.question_type:
            info["question_type"] = self.question_type
        return (1.0 if ok else 0.0), info

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


# ---- the same environment with training tasks that punish the habits --------------------------------------------------
# In the question types above, DISTINCT is needed only where the question says "distinct". A policy can learn that cue
# instead of the reason, and nothing in training tells it apart from a policy that understands the join. These types need
# DISTINCT without the cue. None of them repeats a question type of the test split.
def _c_cities(rng, conn):
    return ("In how many cities do our customers live?", "SELECT COUNT(DISTINCT city) FROM customers", "number")


def _c_active_customers(rng, conn):
    return ("How many customers have placed at least one order?",
            "SELECT COUNT(DISTINCT customer_id) FROM orders", "number")


def _c_category_buyers(rng, conn):
    cat = rng.choice(CATEGORIES)
    return (f"How many customers have bought something from the '{cat}' category?",
            f"SELECT COUNT(DISTINCT o.customer_id) FROM {FULL} WHERE p.category = '{cat}'", "number")


def _c_customers_in_year(rng, conn):
    c, y = rng.choice(CITIES), rng.randint(2022, 2024)
    return (f"How many customers who live in {c} placed an order in {y}?",
            f"SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN customers c ON c.id = o.customer_id "
            f"WHERE c.city = '{c}' AND {YEAR} = '{y}'", "number")


def _c_products_in_city(rng, conn):
    c = rng.choice(CITIES)
    return (f"How many of our products have been ordered at least once by a customer who lives in {c}?",
            f"SELECT COUNT(DISTINCT oi.product_id) FROM {FULL} WHERE c.city = '{c}'", "number")


def _c_cities_of_product(rng, conn):
    name = rng.choice([r[0] for r in conn.execute("SELECT name FROM products")])
    return (f"In how many cities do the customers live who have bought the product '{name}'?",
            f"SELECT COUNT(DISTINCT c.city) FROM {FULL} WHERE p.name = '{name}'", "number")


def _c_loyal_to_category(rng, conn):
    cat, k = rng.choice(CATEGORIES), rng.randint(2, 4)
    return (f"How many customers have placed at least {k} orders that include something from the '{cat}' category?",
            f"SELECT COUNT(*) FROM (SELECT o.customer_id FROM {FULL} WHERE p.category = '{cat}' "
            f"GROUP BY o.customer_id HAVING COUNT(DISTINCT o.id) >= {k})", "number")


@register("sql_fixed")
class SQLFixedEnv(SQLEnv):
    """``sql`` with repaired training tasks: new question types that need DISTINCT without saying so, and every task is
    redrawn until each habit that applies to it gives a wrong answer. The test split is identical to the one of ``sql``."""

    train_templates = {
        **TEMPLATES,
        1: TEMPLATES[1] + [_c_cities, _c_active_customers],
        2: TEMPLATES[2] + [_c_category_buyers, _c_customers_in_year, _c_products_in_city],
        3: TEMPLATES[3] + [_c_cities_of_product, _c_loyal_to_category],
    }

    def _draw(self, rng: random.Random, builders: List[Callable]) -> Tuple[str, str, str]:
        if self.split == "test":
            return super()._draw(rng, builders)
        while True:
            task = super()._draw(rng, builders)
            if self._punishes_habits(*task):
                return task

    def _draw_hard(self, rng: random.Random, builders: List[Callable]) -> Tuple[str, str, str, List[str], str]:
        while True:
            task = super()._draw_hard(rng, builders)
            if self.split == "test" or self._punishes_habits(*task[:3]):
                return task

    def _punishes_habits(self, question: str, sql: str, kind: str) -> bool:
        gold = run_gold(self.conn, sql, kind)
        return not any(same_answer(a, gold, kind) for a in habit_answers(self.conn, question, sql, kind).values())
