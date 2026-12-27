"""Day 8: deterministic regression tests for the V0.9.2 MCP agent.

Run: python evaluate_mcp_agent.py
No Ollama calls, live MCP connections, reference-data reads, or file writes
are needed for these tests. Mocked responses exercise real host/server
functions; passing is not evidence that the LLM answers unseen questions
correctly. Live data and model evaluation are a separate stage.
"""

import copy
import io
import sys
import time
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import ask_olist_agent_mcp_advanced as agent
import olist_mcp_server_advanced as server
from text_to_sql import CalendarDateQueryRejected, validate_calendar_date_contract


MIXED = (
    "Using the SQLite database, which three customer states have the highest "
    "number of distinct delivered orders? Also explain the denominator of "
    "the high-risk share of all sellers according to the KPI dictionary. "
    "Cite both sources."
)
FOCUS = "Which three customer states have the highest number of distinct delivered orders?"
LATE = (
    "Among orders marked as delivered with valid actual and estimated delivery "
    "dates, how many were delivered after the estimated calendar date? Show the "
    "eligible order count, late order count and late delivery percentage rounded "
    "to two decimal places. Compare calendar dates, not timestamps."
)
STATUS_SQL = (
    "SELECT COUNT(DISTINCT order_id) AS order_count FROM olist_orders "
    "WHERE order_status = 'delivered'"
)
BAD_SCOPE_SQL = (
    STATUS_SQL + " AND order_delivered_customer_date IS NOT NULL"
    " AND order_estimated_delivery_date IS NOT NULL"
)
CALENDAR_SQL = """
SELECT COUNT(*) AS eligible_order_count,
       COUNT(CASE WHEN DATE(order_delivered_customer_date)
                       > DATE(order_estimated_delivery_date) THEN 1 END)
           AS late_order_count,
       ROUND(100.0 * COUNT(CASE WHEN DATE(order_delivered_customer_date)
                                  > DATE(order_estimated_delivery_date) THEN 1 END)
              / NULLIF(COUNT(*), 0), 2) AS late_delivery_percentage
FROM olist_orders
WHERE order_status = 'delivered'
  AND DATE(order_delivered_customer_date) IS NOT NULL
  AND DATE(order_estimated_delivery_date) IS NOT NULL
"""
BAD_CALENDAR_SQL = CALENDAR_SQL.replace("DATE(order_delivered_customer_date)",
                                       "order_delivered_customer_date")

# Deliberately fictional numeric result: validates behavior, not Olist metrics.
SQL_FIXTURE = {
    "sql": STATUS_SQL,
    "columns": ["order_count"],
    "rows": [{"order_count": 123}],
    "returned_rows": 1,
    "truncated": False,
    "execution_seconds": 0.01,
}
PASSAGE_FIXTURE = {
    "source": "fixture_document.csv",
    "location": "Data record 1",
    "title": "Share of all entities",
    "text": "Denominator: Total entities",
}
KNOWLEDGE_FIXTURE = {
    "retrieval_method": "fixture",
    "returned_passages": 1,
    "passages": [PASSAGE_FIXTURE],
}
REQUIRED_MIXED = {"query_database", "search_knowledge"}


def plan(sql):
    return {"status": "query", "sql": sql, "reason": "Simulated SQL plan"}, 0.01


def tool_call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def fake_parse(call, schemas):
    """Deliberately simple fixture parser; the real parser is not under test here."""
    function = call["function"]
    return function["name"], copy.deepcopy(function["arguments"])


def result(data, error=False):
    return SimpleNamespace(structured_content=copy.deepcopy(data), is_error=error)


def fake_client(*responses):
    return SimpleNamespace(call_tool=AsyncMock(side_effect=responses))


def fake_discovery(include_extra=False, omit=None):
    """Simulated server schemas, not a claim about actual SDK schema generation."""
    properties = {
        "get_order_summary": {},
        "get_seller_summary": {},
        "get_top_sellers": {"risk_class": {"type": "string"}, "limit": {"type": "integer"}},
        "search_knowledge": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "original_question": {"type": "string"},
        },
        "query_database": {
            "question": {"type": "string"},
            "original_question": {"type": "string"},
        },
    }
    if include_extra:
        properties["unapproved_example"] = {}
    return [
        SimpleNamespace(
            name=name,
            description="Fixture tool",
            input_schema={"type": "object", "properties": copy.deepcopy(props),
                          "required": list(props)},
        )
        for name, props in properties.items()
        if name != omit
    ]


def combined_evidence():
    return {
        "E1": {"tool": "query_database", "arguments": {},
               "result": copy.deepcopy(SQL_FIXTURE)},
        "E2": {"tool": "search_knowledge", "arguments": {},
               "result": copy.deepcopy(KNOWLEDGE_FIXTURE)},
    }


class RoutingTests(unittest.TestCase):
    def test_historical_compound_routing(self):
        self.assertEqual(agent.scoped_required_tools(MIXED), REQUIRED_MIXED)

    def test_new_compound_paraphrase_routing(self):
        question = (
            "Which customer regions have the most distinct delivered orders? "
            "Also describe the denominator of the high-risk share of all sellers."
        )
        self.assertEqual(agent.scoped_required_tools(question), REQUIRED_MIXED)

    def test_seller_ranking_and_rules(self):
        q = ("Show the top two moderate-risk sellers by eligible order count and "
             "explain the documented business rules for classifying them.")
        self.assertEqual(agent.scoped_required_tools(q),
                         {"get_top_sellers", "search_knowledge"})

    def test_sql_only_and_document_only(self):
        self.assertEqual(agent.scoped_required_tools(
            "How many distinct orders are recorded in SQLite?"), {"query_database"})
        self.assertEqual(agent.scoped_required_tools(
            "What is the denominator of the high-risk share of all sellers?"),
            {"search_knowledge"})

    def test_focus_mixed_and_preserve_explicit_calendar_question(self):
        self.assertEqual(agent.preserve_sql_question(MIXED, FOCUS), FOCUS)
        self.assertEqual(agent.preserve_sql_question(LATE, "Count late deliveries."),
                         LATE)

    def test_history_is_bounded_and_old_citations_removed(self):
        history = [{"question": str(i), "answer": "Prior answer [E1]"}
                   for i in range(5)]
        context = agent.history_context(history)
        self.assertEqual([x["question"] for x in context], ["3", "4"])
        self.assertTrue(all("[E1]" not in x["answer"] for x in context))


class SQLScopeTests(unittest.TestCase):
    def test_reject_unrequested_date_fields(self):
        self.assertTrue(server.status_count_scope(FOCUS))
        self.assertTrue(server.has_unrequested_timestamp_reference(FOCUS, BAD_SCOPE_SQL))

    def test_accept_plain_status_query(self):
        self.assertFalse(server.has_unrequested_timestamp_reference(FOCUS, STATUS_SQL))

    def test_leave_explicit_date_request_to_existing_guard(self):
        self.assertFalse(server.status_count_scope(LATE))
        self.assertFalse(server.status_count_scope(
            "How many delivered orders were recorded in 2017?"))

    def test_calendar_date_contract_accepts_date_comparison(self):
        validate_calendar_date_contract(LATE, CALENDAR_SQL)

    def test_calendar_date_contract_rejects_raw_timestamp(self):
        with self.assertRaises(CalendarDateQueryRejected):
            validate_calendar_date_contract(LATE, BAD_CALENDAR_SQL)

    def test_scope_repair_only_executes_corrected_query(self):
        with patch.object(server, "schema_catalogue", {"fixture": True}), \
             patch.object(server, "generate_sql_plan",
                          side_effect=[plan(BAD_SCOPE_SQL), plan(STATUS_SQL)]) as planner, \
             patch.object(server, "execute_sql_query",
                          return_value=copy.deepcopy(SQL_FIXTURE)) as execute:
            answer = server.query_database(FOCUS, MIXED)
        self.assertEqual(answer["status"], "executed")
        self.assertEqual(answer["scope_validation_attempts"], 2)
        self.assertEqual(planner.call_count, 2)
        execute.assert_called_once_with(STATUS_SQL, max_rows=20)
        first_prompt = planner.call_args_list[0].args[0]
        second_prompt = planner.call_args_list[1].args[0]
        self.assertIn(FOCUS, first_prompt)
        self.assertNotIn("denominator", first_prompt.lower())
        self.assertIn("previous SQL was rejected", second_prompt)

    def test_repeated_bad_scope_never_executes(self):
        with patch.object(server, "schema_catalogue", {"fixture": True}), \
             patch.object(server, "generate_sql_plan",
                          return_value=plan(BAD_SCOPE_SQL)) as planner, \
             patch.object(server, "execute_sql_query") as execute:
            answer = server.query_database(FOCUS, MIXED)
        self.assertEqual(answer["status"], "scope_rejected")
        self.assertEqual(planner.call_count, 2)
        execute.assert_not_called()

    def test_unsupported_sql_plan_never_executes(self):
        unsupported = {"status": "unsupported", "sql": "",
                       "reason": "The fixture has no profit measure"}
        with patch.object(server, "schema_catalogue", {"fixture": True}), \
             patch.object(server, "generate_sql_plan",
                          return_value=(unsupported, 0.01)), \
             patch.object(server, "execute_sql_query") as execute:
            answer = server.query_database("What is annual net profit?")
        self.assertEqual(answer["status"], "unsupported")
        execute.assert_not_called()


class RetrievalTests(unittest.TestCase):
    def test_advanced_retrieval_passage_budget(self):
        ranked = [("fixture semantic", dict(PASSAGE_FIXTURE, title=f"Result {i}"))
                  for i in range(4)]
        with patch.object(server, "knowledge", [PASSAGE_FIXTURE]), \
             patch.object(server, "semantic_index", object()), \
             patch.object(server, "advanced_search", return_value=ranked):
            answer = server.search_knowledge("Fixture query", limit=2)
        self.assertEqual(answer["retrieval_method"], "advanced_semantic_and_keyword")
        self.assertEqual(answer["returned_passages"], 2)
        self.assertEqual(len(answer["passages"]), 2)

    def test_retrieval_fallback_is_explicit(self):
        with patch.object(server, "knowledge", [PASSAGE_FIXTURE]), \
             patch.object(server, "semantic_index", None), \
             patch.object(server, "build_semantic_index",
                          side_effect=RuntimeError("Simulated embedding failure")), \
             patch.object(server, "retrieve_passages",
                          return_value=[PASSAGE_FIXTURE]) as keyword:
            answer = server.search_knowledge("Fixture query", limit=1)
        self.assertEqual(answer["retrieval_method"], "keyword_fallback")
        self.assertEqual(answer["returned_passages"], 1)
        keyword.assert_called_once()


class MCPHostTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_allowlist_and_host_context(self):
        discovered = fake_discovery(include_extra=True)
        client = SimpleNamespace(list_tools=AsyncMock(
            return_value=SimpleNamespace(tools=discovered)))
        tools, schemas = await agent.discover_tools(client)
        self.assertEqual(set(schemas), agent.APPROVED_TOOLS)
        self.assertEqual(len(tools), 5)
        for name in ("search_knowledge", "query_database"):
            self.assertNotIn("original_question", schemas[name]["properties"])
            self.assertNotIn("original_question", schemas[name]["required"])
            self.assertFalse(schemas[name]["additionalProperties"])
            original = next(t for t in discovered if t.name == name)
            self.assertIn("original_question", original.input_schema["properties"])

    async def test_discovery_missing_required_tool_rejected(self):
        client = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(
            tools=fake_discovery(omit="query_database"))))
        with self.assertRaises(RuntimeError):
            await agent.discover_tools(client)

    async def test_combined_calls_finish_after_required_evidence(self):
        calls = [
            tool_call("query_database", {"question": FOCUS}),
            tool_call("search_knowledge", {"query": "Fixture denominator", "limit": 1}),
        ]
        client = fake_client(result(dict(SQL_FIXTURE, status="executed")),
                             result(KNOWLEDGE_FIXTURE))
        with patch.object(agent, "call_ollama",
                          return_value={"tool_calls": calls}) as planner, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(
                client, MIXED, [], [], {})
        self.assertEqual(required, REQUIRED_MIXED)
        self.assertEqual(failures, [])
        self.assertEqual([x["tool"] for x in evidence.values()],
                         ["query_database", "search_knowledge"])
        self.assertEqual(planner.call_count, 1)
        self.assertEqual(client.call_tool.await_count, 2)
        first_call = client.call_tool.await_args_list[0].args
        self.assertEqual(first_call[1]["question"], FOCUS)
        self.assertEqual(first_call[1]["original_question"], MIXED)

    async def test_duplicate_calls_not_reexecuted(self):
        q = "How many distinct orders are recorded in SQLite?"
        duplicate = tool_call("query_database", {"question": q})
        client = fake_client(result(dict(SQL_FIXTURE, status="executed")))
        with patch.object(agent, "call_ollama",
                          return_value={"tool_calls": [duplicate, duplicate]}), \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, _ = await agent.collect_evidence(client, q, [], [], {})
        self.assertEqual(len(evidence), 1)
        self.assertEqual(failures, [])
        self.assertEqual(client.call_tool.await_count, 1)

    async def test_rejected_plan_is_failure_not_evidence(self):
        q = "How many distinct orders are marked delivered in SQLite?"
        client = fake_client(result({"status": "scope_rejected", "reason": "Fixture rejection"}))
        with patch.object(agent, "call_ollama", return_value={"tool_calls": [
            tool_call("query_database", {"question": q})
        ]}) as planner, patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(
                client, q, [], [], {})
        self.assertEqual(evidence, {})
        self.assertEqual(required, {"query_database"})
        self.assertEqual(len(failures), 1)
        self.assertEqual(planner.call_count, 1)
        self.assertEqual(client.call_tool.await_count, 1)


class AnswerValidationTests(unittest.IsolatedAsyncioTestCase):
    async def synthesize(self, text):
        with patch.object(agent, "call_ollama", return_value={"content": text}):
            return await agent.generate_answer(MIXED, [], combined_evidence(), [],
                                               REQUIRED_MIXED)

    async def test_valid_structural_citations(self):
        text = "Fixture SQL result 123 [E1]. Denominator: total entities [E2]."
        self.assertEqual(await self.synthesize(text), text)

    async def test_fabricated_citation_rejected(self):
        answer = await self.synthesize("Fixture value 123 [E1], source [E99].")
        self.assertIn("citation validation failed", answer.lower())

    async def test_missing_required_citation_rejected(self):
        answer = await self.synthesize("Fixture value 123 [E1].")
        self.assertIn("required evidence was not cited", answer.lower())

    async def test_no_evidence_abstains_without_model(self):
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer(MIXED, [], {}, [], REQUIRED_MIXED)
        self.assertIn("sufficient evidence", answer.lower())
        model.assert_not_called()

    async def test_sql_only_fast_path_uses_exact_fixture_value(self):
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer(
                "How many distinct orders are recorded in SQLite?", [],
                {"E1": combined_evidence()["E1"]}, [], {"query_database"})
        self.assertIn("order_count: 123", answer)
        self.assertIn("[E1]", answer)
        model.assert_not_called()


def main():
    print("=" * 60)
    print("OLIST MCP AGENT EVALUATION")
    print("Version 0.1 - Deterministic Regression Tests")
    print("Target: MCP agent V0.9.2")
    print("All model and external data calls are simulated.")
    print("=" * 60)
    started = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    # Fail closed if a test accidentally tries to make an unmocked model or
    # reference-data call. Individual tests replace these with explicit fixtures.
    guarded_functions = [
        (agent, "call_ollama"), (agent, "Client"),
        (server, "generate_sql_plan"), (server, "execute_sql_query"),
        (server, "build_schema_catalogue"), (server, "load_knowledge"),
        (server, "build_semantic_index"), (server, "advanced_search"),
        (server, "retrieve_passages"),
    ]
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    with ExitStack() as stack:
        for module, name in guarded_functions:
            stack.enter_context(patch.object(
                module, name, side_effect=AssertionError(f"Unmocked call: {name}")))
        # Keep test output concise while retaining unittest exception tracebacks.
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        outcome = runner.run(suite)
    passed = (outcome.testsRun - len(outcome.failures) - len(outcome.errors)
              - len(outcome.skipped) - len(outcome.expectedFailures)
              - len(outcome.unexpectedSuccesses))
    print("=" * 60)
    print(f"Tests run: {outcome.testsRun}")
    print(f"Passed: {passed}")
    print(f"Failures: {len(outcome.failures)}")
    print(f"Errors: {len(outcome.errors)}")
    print(f"Skipped: {len(outcome.skipped)}")
    print(f"Elapsed: {time.monotonic() - started:.3f} seconds")
    print("Interpretation: structural regression checks, not live LLM accuracy.")
    return 0 if outcome.wasSuccessful() and passed == outcome.testsRun else 1


if __name__ == "__main__":
    raise SystemExit(main())
