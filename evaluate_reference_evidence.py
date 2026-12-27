"""Day 8: verify historical reference calculations and documentary evidence.

Run from the existing project virtual environment:
    python evaluate_reference_evidence.py

Uses the existing read-only SQL engine, seller export functions and lexical
retrieval. No Ollama inference, MCP server, dataset modification, or new
dependency is required. Expected values are independently established Day 2–7
reference checkpoints; they are test expectations, NOT production answers.
A failure can indicate a data/version change or a calculation/definition issue.
"""

import sys
import time
import unittest
from decimal import Decimal

from knowledge_retrieval import load_knowledge, retrieve_passages
from seller_analytics import get_seller_metrics
from seller_tools import get_top_sellers
from sql_query_engine import execute_sql_query


ORDER_SUMMARY_SQL = """
SELECT COUNT(DISTINCT order_id) AS total_orders,
       COUNT(DISTINCT CASE WHEN order_status = 'delivered'
                           THEN order_id END) AS delivered_orders
FROM olist_orders
"""

ORDER_STATUS_SQL = """
SELECT order_status, COUNT(DISTINCT order_id) AS order_count
FROM olist_orders
GROUP BY order_status
ORDER BY order_count DESC, order_status ASC
LIMIT 3
"""

STATE_RANK_SQL = """
SELECT c.customer_state, COUNT(DISTINCT o.order_id) AS order_count
FROM olist_orders AS o
JOIN olist_customers AS c ON o.customer_id = c.customer_id
WHERE o.order_status = 'delivered' AND c.customer_state IS NOT NULL
GROUP BY c.customer_state
ORDER BY order_count DESC, c.customer_state ASC
LIMIT 5
"""

CALENDAR_LATENESS_SQL = """
SELECT COUNT(*) AS eligible_order_count,
       COUNT(CASE WHEN DATE(order_delivered_customer_date)
                       > DATE(order_estimated_delivery_date) THEN 1 END)
           AS late_order_count,
       ROUND(100.0 * COUNT(CASE WHEN DATE(order_delivered_customer_date)
                                    > DATE(order_estimated_delivery_date)
                               THEN 1 END) / COUNT(*), 2)
           AS late_delivery_percentage
FROM olist_orders
WHERE order_status = 'delivered'
  AND DATE(order_delivered_customer_date) IS NOT NULL
  AND DATE(order_estimated_delivery_date) IS NOT NULL
"""

# The historical payment values were observed as TEXT in SQLite. This is
# a cross-check of recorded customer payments, not a profit/revenue measure.
PAYMENT_SQL = """
SELECT COUNT(*) AS payment_records,
       ROUND(SUM(CAST(payment_value AS REAL)), 2) AS recorded_payment_brl
FROM olist_order_payments
"""

EXPECTED_SELLERS = {
    "total_sellers": 3095,
    "assessable_sellers": 627,
    "risk_counts": {
        "HIGH_RISK": 77,
        "MODERATE_RISK": 118,
        "LOW_RISK": 432,
        "INSUFFICIENT_DATA": 2468,
    },
}
EXPECTED_PAYMENT = Decimal("16008872.12")
KPI_FILENAME = "BI2_KPI_Dictionary.csv"


def decimal_value(value):
    """Parse the known BRL/percent/count display format in the KPI dictionary."""
    return Decimal(str(value).replace("R$", "").replace(",", "")
                   .replace("%", "").strip())


def document_fields(passage):
    fields = {}
    for line in passage["text"].splitlines():
        name, separator, value = line.partition(": ")
        if separator:
            fields[name] = value.strip()
    return fields


def reference_rows(sql):
    """Use only the existing restricted execution layer; never open a write DB."""
    response = execute_sql_query(sql, max_rows=20)
    if response["truncated"]:
        raise AssertionError("Unexpected truncation in reference calculation.")
    return response["rows"]


class DatabaseReferenceTests(unittest.TestCase):
    def test_historical_order_population(self):
        rows = reference_rows(ORDER_SUMMARY_SQL)
        self.assertEqual(rows, [{"total_orders": 99441, "delivered_orders": 96478}])

    def test_three_largest_order_status_groups(self):
        rows = reference_rows(ORDER_STATUS_SQL)
        self.assertEqual(
            [(r["order_status"], r["order_count"]) for r in rows],
            [("delivered", 96478), ("shipped", 1107), ("canceled", 625)],
        )

    def test_top_five_delivered_customer_states(self):
        rows = reference_rows(STATE_RANK_SQL)
        self.assertEqual(
            [(r["customer_state"], r["order_count"]) for r in rows],
            [("SP", 40501), ("RJ", 12350), ("MG", 11354),
             ("RS", 5345), ("PR", 4923)],
        )

    def test_calendar_date_late_delivery_definition(self):
        rows = reference_rows(CALENDAR_LATENESS_SQL)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["eligible_order_count"], 96470)
        self.assertEqual(rows[0]["late_order_count"], 6534)
        self.assertEqual(decimal_value(rows[0]["late_delivery_percentage"]),
                         Decimal("6.77"))

    def test_recorded_payment_raw_sql_cross_check(self):
        rows = reference_rows(PAYMENT_SQL)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["payment_records"], 103886)
        self.assertEqual(decimal_value(rows[0]["recorded_payment_brl"]),
                         EXPECTED_PAYMENT)


class SellerReferenceTests(unittest.TestCase):
    def test_seller_risk_distribution_and_populations(self):
        metrics = get_seller_metrics()
        self.assertEqual(metrics, EXPECTED_SELLERS)
        counts = metrics["risk_counts"]
        self.assertEqual(sum(counts.values()), metrics["total_sellers"])
        self.assertEqual(metrics["total_sellers"] - counts["INSUFFICIENT_DATA"],
                         metrics["assessable_sellers"])

    def test_ranked_seller_association_counts(self):
        # Do not log or publish seller identifiers.
        for risk_class, counts in (
            ("HIGH_RISK", [389, 380, 300, 246, 218]),
            ("MODERATE_RISK", [1772, 1399, 1132]),
        ):
            with self.subTest(risk_class=risk_class):
                records = get_top_sellers(risk_class=risk_class, limit=len(counts))
                self.assertEqual([r["eligible_order_count"] for r in records], counts)
                self.assertTrue(all(r["risk_class"] == risk_class for r in records))
                ids = [r["seller_id"] for r in records]
                self.assertTrue(all(isinstance(x, str) and x for x in ids))
                self.assertEqual(len(set(ids)), len(counts))


class DocumentaryReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passages = load_knowledge(report=False)
        cls.kpis = {
            p["location"]: p for p in cls.passages if p["source"] == KPI_FILENAME
        }

    def get_fields(self, record, title):
        location = f"Data record {record}"
        self.assertIn(location, self.kpis)
        fields = document_fields(self.kpis[location])
        self.assertEqual(fields["Measure"], title)
        return fields

    def test_document_coverage(self):
        self.assertEqual(len(self.passages), 49)
        self.assertEqual(len(self.kpis), 41)
        self.assertEqual(
            sum(p["source"] == "README_setup.txt" for p in self.passages), 8)
        self.assertEqual(
            set(self.kpis), {f"Data record {i}" for i in range(1, 42)})

    def test_distinct_seller_share_denominators(self):
        all_share = self.get_fields(16, "High-Risk Share of All Sellers (%)")
        eligible_share = self.get_fields(21, "High-Risk Share of Eligible Sellers (%)")
        total = self.get_fields(14, "Total Sellers")
        assessable = self.get_fields(20, "Eligible Sellers")
        self.assertEqual(all_share["Denominator"], "Total Sellers")
        self.assertEqual(eligible_share["Denominator"], "Eligible Sellers")
        self.assertEqual(decimal_value(total["Verified baseline (unfiltered)"]),
                         Decimal(3095))
        self.assertEqual(decimal_value(assessable["Verified baseline (unfiltered)"]),
                         Decimal(627))
        for fields, denominator in ((all_share, 3095), (eligible_share, 627)):
            expected = (Decimal(77) * 100 / Decimal(denominator)).quantize(
                Decimal("0.0001"))
            self.assertEqual(decimal_value(fields["Verified baseline (unfiltered)"]),
                             expected)

    def test_documented_risk_rules(self):
        high = self.get_fields(15, "High-Risk Sellers")
        moderate = self.get_fields(22, "Moderate-Risk Sellers")
        eligible = self.get_fields(20, "Eligible Sellers")
        self.assertRegex(high["Eligible population"], r"at least\s+30\b")
        self.assertRegex(high["Eligible population"], r"at least\s+12\s*%")
        self.assertRegex(moderate["Eligible population"], r"8\s*%\s+to\s+under\s+12\s*%")
        self.assertRegex(eligible["Eligible population"], r"at least\s+30\b")
        self.assertEqual(decimal_value(high["Verified baseline (unfiltered)"]), Decimal(77))
        self.assertEqual(decimal_value(moderate["Verified baseline (unfiltered)"]),
                         Decimal(118))

    def test_recorded_payment_document_definition(self):
        payment = self.get_fields(17, "Total Recorded Payment Value (R$)")
        self.assertEqual(decimal_value(payment["Verified baseline (unfiltered)"]),
                         EXPECTED_PAYMENT)
        self.assertIn("not revenue or margin", payment["Limitations"].lower())

    def test_focused_keyword_evidence_is_in_top_three(self):
        cases = [
            ("High-Risk Share of All Sellers denominator", 16),
            ("High-Risk Share of Eligible Sellers denominator", 21),
            ("Total Recorded Payment Value", 17),
        ]
        for query, record in cases:
            with self.subTest(query=query):
                ranked = retrieve_passages(query, limit=3, passages=self.passages)
                self.assertLessEqual(len(ranked), 3)
                found = {(p["source"], p["location"]) for p in ranked}
                self.assertIn((KPI_FILENAME, f"Data record {record}"), found)


def main():
    print("=" * 60)
    print("OLIST REFERENCE EVIDENCE EVALUATION")
    print("Version 0.1 - Actual Read-Only Data and Documents")
    print("No LLM inference or embedding generation.")
    print("=" * 60)
    start = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    outcome = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    # subTest failures can exceed failed methods: report counts separately
    # rather than compute a misleading pass count from subtest outcomes.
    print("=" * 60)
    print(f"Test methods run: {outcome.testsRun}")
    print(f"Failure events: {len(outcome.failures)}")
    print(f"Error events: {len(outcome.errors)}")
    print(f"Skipped tests: {len(outcome.skipped)}")
    print(f"Elapsed: {time.monotonic() - start:.3f} seconds")
    print("RESULT:", "PASS" if outcome.wasSuccessful() and not outcome.skipped else "FAIL")
    print("Interpretation: reference evidence checks, not live LLM accuracy.")
    return 0 if outcome.wasSuccessful() and not outcome.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
