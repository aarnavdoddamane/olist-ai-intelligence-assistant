"""Deterministic UI bridge lifecycle checks. No live model or business data."""
import asyncio
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import streamlit_app as app
import streamlit_mcp_bridge as bridge


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.opened = 0
        self.closed = 0
        self.discovered = 0
        self.collected = 0
        self.answer_calls = 0
        self.last_history = None
        self.block_entered = threading.Event()
        self.block_release = threading.Event()
        self.workers = []
        test = self

        class FakeClient:
            def __init__(self, parameters):
                self.task = None

            async def __aenter__(self):
                self.task = asyncio.current_task()
                test.opened += 1
                return self

            async def __aexit__(self, *exc):
                if asyncio.current_task() is not self.task:
                    raise AssertionError("MCP exit ran on a different task.")
                test.closed += 1

            async def call_tool(self, name, args):
                if asyncio.current_task() is not self.task:
                    raise AssertionError("MCP call ran on a different task.")
                result = {
                    "get_order_summary": {
                        "total_orders": 100, "delivered_orders": 90
                    },
                    "get_seller_summary": {
                        "total_sellers": 10, "assessable_sellers": 6,
                        "risk_counts": {
                            "HIGH_RISK": 1, "MODERATE_RISK": 2,
                            "LOW_RISK": 3, "INSUFFICIENT_DATA": 4,
                        },
                    },
                }[name]
                return SimpleNamespace(
                    is_error=False, structured_content=result
                )

        async def discover(client):
            self.assertIs(asyncio.current_task(), client.task)
            self.discovered += 1
            return [], {
                "get_order_summary": {}, "get_seller_summary": {},
                "query_database": {}, "search_knowledge": {},
                "get_top_sellers": {},
            }

        async def collect(client, question, history, tools, schemas):
            self.assertIs(asyncio.current_task(), client.task)
            self.collected += 1
            self.last_history = history
            if question == "failure":
                raise RuntimeError("Simulated dispatched failure")
            if question == "blocked":
                self.block_entered.set()
                await asyncio.to_thread(self.block_release.wait, 5)
            return (
                {"E1": {
                    "tool": "query_database",
                    "result": {"rows": [{"count": 42}], "sql": "SELECT 42"},
                }},
                [],
                {"query_database"},
            )

        async def answer(question, history, evidence, failures, required):
            self.answer_calls += 1
            return "Historical result: 42 [E1]"

        self.patches = patch.multiple(
            bridge, Client=FakeClient, discover_tools=discover,
            collect_evidence=collect, generate_answer=answer,
        )
        self.patches.start()
        self.addCleanup(self.patches.stop)

    def tearDown(self):
        self.block_release.set()
        for worker in self.workers:
            worker.close()
            self.assertTrue(worker.wait_closed(5))

    def worker(self, idle_seconds=5):
        instance = bridge.MCPWorkspaceSession(idle_seconds)
        self.workers.append(instance)
        return instance

    def test_dashboard_and_two_questions_reuse_one_connection(self):
        worker = self.worker()
        first = worker.request("dashboard")
        second = worker.request("question", question="count")
        third = worker.request("question", question="count")
        self.assertEqual(first["total_orders"], 100)
        self.assertFalse(first["mcp_connection_reused"])
        self.assertTrue(second["mcp_connection_reused"])
        self.assertEqual(third["mcp_request_number"], 3)
        self.assertEqual(self.opened, 1)
        self.assertEqual(self.discovered, 1)
        self.assertEqual(self.collected, 2)
        self.assertEqual(self.answer_calls, 2)
        self.assertIn("[E1]", third["answer"])
        self.assertEqual(third["evidence"]["E1"]["result"]["rows"], [{"count": 42}])
        worker.close()
        self.assertTrue(worker.wait_closed())
        self.assertEqual(self.closed, 1)

    def test_browser_workers_are_isolated(self):
        a, b = self.worker(), self.worker()
        a.request("dashboard")
        result = b.request("dashboard")
        self.assertFalse(result["mcp_connection_reused"])
        self.assertEqual(self.opened, 2)

    def test_history_is_bounded_and_only_text_is_forwarded(self):
        worker = self.worker()
        history = [
            {"question": str(i), "answer": f"a{i}", "evidence": "omit"}
            for i in range(5)
        ]
        worker.request("question", question="count", history=history)
        expected = [
            {"question": turn["question"], "answer": turn["answer"]}
            for turn in history[-bridge.MAX_HISTORY_TURNS:]
        ]
        self.assertEqual(self.last_history, expected)

    def test_invalid_operation_and_question_rejected_before_connection(self):
        worker = self.worker()
        for operation, question in [
            ("delete", ""), ("question", ""), ("question", "x" * 501)
        ]:
            with self.assertRaises(ValueError):
                worker.request(operation, question=question)
        self.assertEqual(self.opened, 0)

    def test_idle_session_expires_and_cannot_accept_new_jobs(self):
        worker = self.worker(idle_seconds=0.1)
        worker.request("dashboard")
        self.assertTrue(worker.wait_closed(5))
        self.assertFalse(worker.accepting)
        self.assertEqual(self.closed, 1)
        with self.assertRaises(bridge.SessionUnavailable):
            worker.request("dashboard")

    def test_explicit_disconnect_closes_transport(self):
        worker = self.worker()
        worker.request("dashboard")
        worker.close()
        self.assertTrue(worker.wait_closed())
        with self.assertRaises(bridge.SessionUnavailable):
            worker.request("dashboard")
        self.assertEqual(self.closed, 1)

    def test_dispatch_failure_is_not_replayed(self):
        worker = self.worker()
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            worker.request("question", question="failure")
        self.assertEqual(self.collected, 1)
        self.assertFalse(worker.accepting)
        self.assertTrue(worker.wait_closed())

    def test_discovery_failure_resolves_waiting_caller(self):
        async def fail_discover(client):
            raise RuntimeError("Simulated discovery failure")
        with patch.object(bridge, "discover_tools", fail_discover):
            worker = self.worker()
            with self.assertRaisesRegex(RuntimeError, "connection failed"):
                worker.request("dashboard")
        self.assertTrue(worker.wait_closed())
        self.assertEqual(self.closed, 1)

    def test_concurrent_request_rejected_without_replay(self):
        worker = self.worker()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker.request, "question", question="blocked")
            self.assertTrue(self.block_entered.wait(5))
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                worker.request("dashboard")
            self.block_release.set()
            result = future.result(timeout=5)
        self.assertEqual(result["mcp_request_number"], 1)
        self.assertEqual(self.collected, 1)

    def test_currency_format_does_not_change_raw_code(self):
        answer = 'Total (R$): R$ 1.00. `R$`\n```sql\nSELECT "R$"\n```'
        formatted = app.display_markdown(answer)
        self.assertEqual(
            formatted,
            'Total (R\\$): R\\$ 1.00. `R$`\n```sql\nSELECT "R$"\n```',
        )

    def test_dashboard_validation_still_checks_reconciliation(self):
        with self.assertRaises(ValueError):
            bridge.validate_dashboard(
                {"total_orders": 1, "delivered_orders": 2},
                {"total_sellers": 0, "assessable_sellers": 0,
                 "risk_counts": {key: 0 for key in bridge.RISK_CLASSES}},
            )


    def test_population_chart_uses_the_selected_denominator(self):
        risks = {
            "HIGH_RISK": 1, "MODERATE_RISK": 2,
            "LOW_RISK": 3, "INSUFFICIENT_DATA": 4,
        }
        chart, all_rows = app.risk_chart(risks, 10)
        chart.to_dict()  # Altair schema validation in the installed environment.
        eligible_chart, eligible_rows = app.risk_chart(risks, 10, True)
        eligible_chart.to_dict()
        self.assertEqual(len(all_rows), 4)
        self.assertEqual(len(eligible_rows), 3)
        self.assertEqual(sum(row["Sellers"] for row in all_rows), 10)
        self.assertEqual(sum(row["Sellers"] for row in eligible_rows), 6)
        self.assertAlmostEqual(all_rows[0]["Share"], 1 / 10)
        self.assertAlmostEqual(eligible_rows[0]["Share"], 1 / 6)

    def test_sql_chart_refuses_partial_or_ambiguous_results(self):
        data = {
            "columns": ["customer_state", "order_count"],
            "rows": [
                {"customer_state": "SP", "order_count": 40},
                {"customer_state": "RJ", "order_count": 12},
            ],
            "truncated": False,
        }
        chart = app.sql_count_chart(data)
        self.assertIsNotNone(chart)
        chart.to_dict()
        self.assertIsNone(app.sql_count_chart({**data, "truncated": True}))
        self.assertIsNone(app.sql_count_chart({**data, "rows": data["rows"][:1]}))
        self.assertIsNone(app.sql_count_chart({**data, "rows": [data["rows"][0]] * 2}))
        self.assertIsNone(app.sql_count_chart({**data, "columns": ["customer_state", "customer_state"]}))
        self.assertIsNone(app.sql_count_chart({**data, "columns": ["customer_state", "payment_value"]}))
        self.assertIsNone(app.sql_count_chart({**data, "rows": [
            data["rows"][0], {"customer_state": "RJ", "order_count": -1},
        ]}))

    def test_example_prompts_respect_agent_question_budget(self):
        prompts = [value for _, value in app.EXAMPLE_QUESTIONS]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(all(0 < len(value) <= bridge.MAX_QUESTION_LENGTH for value in prompts))


if __name__ == "__main__":
    print("OLIST STREAMLIT MCP BRIDGE EVALUATION")
    print("Simulated transport and model calls; no live data retrieval.")
    # Simulated failure cases deliberately log errors. Keep test output concise.
    with patch.object(bridge.LOGGER, "exception"):
        unittest.main(verbosity=2)
