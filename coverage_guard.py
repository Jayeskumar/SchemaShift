"""Catch partial aggregates during a migration. Run locally with Python 3.11+."""
import sqlite3
import unittest

# The fixture's contract explicitly equates amount and gross_cents, both in cents.
# A similar name alone would not establish that contract.
ORDERS = [(6000, 6000, 0), (None, 4200, 1300), (5800, 5800, 0), (1500, 1500, 1500)]
TOOLS = {
    "gross": ("amount", "gross_cents"),
    "net": ("amount - refund", "gross_cents - refund"),
}


def fixture(rows):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sales (amount INTEGER, gross_cents INTEGER, refund INTEGER)")
    db.executemany("INSERT INTO sales VALUES (?,?,?)", rows)
    db.execute("PRAGMA query_only = ON")
    return db


def check(db, tool):
    """Wrap the agent's fixed gross/net action during the dual-column migration."""
    original, replacement = TOOLS[tool]
    # One SQLite statement keeps counts, totals and consistency checks in one snapshot.
    n, covered, raw, alternate, safe, conflicts, invalid = db.execute(f"""
        SELECT COUNT(*), COUNT({original}), SUM({original}),
               COUNT({replacement}), SUM({replacement}),
               COUNT(*) FILTER (WHERE amount IS NOT NULL AND gross_cents IS NOT NULL
                                 AND amount != gross_cents),
               COUNT(*) FILTER (WHERE typeof(amount) NOT IN ('integer', 'null')
                                  OR typeof(gross_cents) NOT IN ('integer', 'null')
                                  OR (? = 'net' AND typeof(refund) NOT IN ('integer', 'null')))
        FROM sales
    """, (tool,)).fetchone()
    outcome, result = "stop", None
    if n and not conflicts and not invalid:
        if n == covered:
            outcome, result = "original", raw
        elif n == alternate:
            outcome, result = "recovered", safe
    return dict(tool=tool, rows=n, covered=covered, raw=raw, alternate=alternate,
                disagreements=conflicts, invalid=invalid, decision=outcome, answer=result)


def examples():
    full = [(g, g, r) for _, g, r in ORDERS]
    return {
        "complete": full,
        "partial": ORDERS,
        "conflict": [(6100, 6000, 0)] + ORDERS[1:],
        "unknown_refund": [ORDERS[0], (None, 4200, None)] + ORDERS[2:],
    }


def observe(rows, tool="net"):
    db = fixture(rows)
    try:
        return check(db, tool)
    finally:
        db.close()


class CoverageTest(unittest.TestCase):
    def test_partial_net(self):
        x = observe(ORDERS)
        self.assertEqual((x["raw"], x["answer"], x["decision"]), (11800, 14700, "recovered"))

    def test_partial_gross(self):
        self.assertEqual(observe(ORDERS, "gross")["answer"], 17500)

    def test_complete(self):
        self.assertEqual(observe(examples()["complete"])["decision"], "original")

    def test_zero_is_a_value(self):
        self.assertEqual(observe([(0, None, 0)])["answer"], 0)

    def test_no_data(self):
        self.assertIsNone(observe([])["answer"])

    def test_incomplete_both(self):
        self.assertIsNone(observe([(None, 500, 0), (600, None, 0)])["answer"])

    def test_conflict(self):
        self.assertIsNone(observe(examples()["conflict"])["answer"])

    def test_missing_refund(self):
        self.assertIsNone(observe(examples()["unknown_refund"])["answer"])

    def test_gross_does_not_depend_on_refund(self):
        self.assertEqual(observe(examples()["unknown_refund"], "gross")["answer"], 17500)

    def test_invalid_money(self):
        self.assertIsNone(observe([("unknown", 500, 0)])["answer"])

    def test_fixed_actions_only(self):
        with self.assertRaises(KeyError):
            observe(ORDERS, "other")


if __name__ == "__main__":
    for label, data in examples().items():
        print(label, observe(data))
    unittest.main()
