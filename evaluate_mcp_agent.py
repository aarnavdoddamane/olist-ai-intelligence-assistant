"""Deterministic regression tests for the V0.9.4 MCP agent and V0.3.4 cache-enabled server.
V0.1 baseline tests retained; additional V0.2 reliability regressions.

Run: python evaluate_mcp_agent.py
No Ollama calls, live MCP connections or reference-data reads are needed.
Cache tests use fictional vectors and temporary file writes only. Mocked responses exercise real host/server
functions; passing is not evidence that the LLM answers unseen questions
correctly. Live data and model evaluation are a separate stage.
"""

import copy
import io
import json
import tempfile
from pathlib import Path
import sys
import time
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import ask_olist_agent_mcp_advanced as agent
import olist_mcp_server_advanced as server
import evaluate_live_agent as live
import embedding_cache as cache
import query_reformulation as rewrite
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
        ranked = [("fixture semantic", dict(PASSAGE_FIXTURE, title=f"Result {i}",
                                          location=f"Data record {i + 1}"))
                  for i in range(4)]
        with patch.object(server, "load_knowledge", return_value=[PASSAGE_FIXTURE]), \
             patch.object(server, "get_cached_index", return_value=(object(), None, "memory_hit")), \
             patch.object(server, "advanced_search", return_value=ranked):
            answer = server.search_knowledge("Fixture query", limit=2)
        self.assertEqual(answer["retrieval_method"], "advanced_semantic_and_keyword")
        self.assertEqual(answer["returned_passages"], 2)
        self.assertEqual(len(answer["passages"]), 2)

    def test_retrieval_fallback_is_explicit(self):
        with patch.object(server, "load_knowledge", return_value=[PASSAGE_FIXTURE]), \
             patch.object(server, "semantic_index", None), \
             patch.object(server, "get_cached_index", side_effect=RuntimeError("Simulated embedding failure")), \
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
        # A narrower planner-selected limit must not drop KPI dependencies.
        self.assertEqual(client.call_tool.await_args_list[1].args[1]["limit"], 3)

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



class ReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_call_sql_refusal_checks_required_tool(self):
        q = "Using SQLite, what was annual net income?"
        data = {"status": "unsupported",
                "reason": "The approved schema does not contain company revenue and expense records for profit.",
                "reason_origin": "approved_schema"}
        client = fake_client(result(data))
        with patch.object(agent, "call_ollama",
                          return_value={"content": "NOT_ENOUGH_EVIDENCE"}) as model, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(client, q, [], [], {})
        self.assertEqual(evidence, {})
        self.assertEqual(required, {"query_database"})
        client.call_tool.assert_awaited_once_with(
            "query_database", {"question": q, "original_question": q})
        self.assertEqual(model.call_count, 1)
        self.assertEqual(failures[0]["reason_origin"], "approved_schema")
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer(q, [], evidence, failures, required)
        model.assert_not_called()
        self.assertIn("expense records", answer)
        self.assertIn("No supported SQL calculation was executed", answer)

    async def test_no_call_compound_does_not_invent_sql_focus(self):
        client = fake_client()
        with patch.object(agent, "call_ollama",
                          return_value={"content": "NOT_ENOUGH_EVIDENCE"}) as planner:
            evidence, failures, required = await agent.collect_evidence(client, MIXED, [], [], {})
        self.assertEqual(evidence, {})
        self.assertEqual(failures, [])
        self.assertEqual(required, REQUIRED_MIXED)
        self.assertEqual(planner.call_count, agent.MAX_ROUNDS)
        client.call_tool.assert_not_awaited()

    async def test_grouped_valid_citations_normalized(self):
        text = "Fixture result and denominator [E1, E2]."
        with patch.object(agent, "call_ollama", return_value={"content": text}):
            answer = await agent.generate_answer(
                MIXED, [], combined_evidence(), [], REQUIRED_MIXED)
        self.assertEqual(answer, "Fixture result and denominator [E1] [E2].")

    async def test_location_format_validated_against_tool_result(self):
        text = "Fixture SQL [E1]. Denominator [E2, Data record 1]."
        with patch.object(agent, "call_ollama", return_value={"content": text}):
            answer = await agent.generate_answer(
                MIXED, [], combined_evidence(), [], REQUIRED_MIXED)
        self.assertEqual(answer, "Fixture SQL [E1]. Denominator [E2] (Data record 1).")

    async def test_false_location_rejected(self):
        text = "Fixture SQL [E1]. Denominator [E2, Data record 999]."
        with patch.object(agent, "call_ollama", return_value={"content": text}):
            answer = await agent.generate_answer(
                MIXED, [], combined_evidence(), [], REQUIRED_MIXED)
        self.assertIn(agent.FALLBACK_MARKER, answer)
        self.assertNotIn("999", answer)
        self.assertIn("order_count: 123", answer)
        self.assertIn("Denominator: Total entities", answer)

    async def test_group_with_unknown_label_rejected_not_silently_removed(self):
        text = "Unverified draft [E1, E99] plus [E2]."
        with patch.object(agent, "call_ollama", return_value={"content": text}):
            answer = await agent.generate_answer(
                MIXED, [], combined_evidence(), [], REQUIRED_MIXED)
        self.assertIn(agent.FALLBACK_MARKER, answer)
        self.assertNotIn("E99", answer)
        self.assertNotIn("Unverified draft", answer)

    async def test_all_ranking_results_need_citations(self):
        def ranking(risk):
            return {"tool": "get_top_sellers", "arguments": {},
                    "result": {"records": [{"risk_class": risk, "eligible_order_count": 123}]}}
        evidence = {"E1": ranking("HIGH_RISK"), "E2": ranking("MODERATE_RISK")}
        with patch.object(agent, "call_ollama", return_value={"content": "Both rankings [E1]"}):
            answer = await agent.generate_answer(
                "Compare high-risk and moderate-risk sellers", [], evidence, [], {"get_top_sellers"})
        self.assertIn(agent.FALLBACK_MARKER, answer)
        self.assertIn("Required evidence was not cited", answer)

    async def test_unverified_failure_reason_is_not_asserted(self):
        failures = [{"tool": "query_database", "status": "unsupported",
                     "reason": "Unverified assertion from model",
                     "reason_origin": "unverified_tool_report"}]
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer("Example", [], {}, failures, {"query_database"})
        model.assert_not_called()
        self.assertIn("sufficient evidence", answer)
        self.assertNotIn("Unverified assertion", answer)

    def test_explicit_financial_capability_rejection_no_sql_or_model(self):
        q = "Using the database, calculate net income for the last year."
        with patch.object(server, "schema_catalogue", {"fixture": True}), \
             patch.object(server, "generate_sql_plan") as planner, \
             patch.object(server, "execute_sql_query") as execute:
            answer = server.query_database(q)
        self.assertEqual(answer["status"], "unsupported")
        self.assertEqual(answer["reason_origin"], "approved_schema")
        self.assertIn("profit", answer["reason"])
        planner.assert_not_called()
        execute.assert_not_called()

    def test_payment_exclusion_is_not_profit_request(self):
        for question in (
            "What is the sum of recorded payments, not profit?",
            "Show total payments rather than company revenue.",
            "Calculate recorded payments without estimating profit.",
            "What is the total freight cost?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(server.unsupported_financial_scope(question))

    def test_financial_scope_covers_distinct_absent_measures(self):
        for question in (
            "What was annual net profit?",
            "Calculate net income.",
            "How much was the operating margin?",
            "What was the marketing budget?",
            "Show company revenue.",
        ):
            with self.subTest(question=question):
                self.assertIsNotNone(server.unsupported_financial_scope(question))

    def test_population_dependency_preserves_two_primary_results(self):
        first = dict(PASSAGE_FIXTURE, title="Screening A", location="Data record 10",
                     text="Eligible population: Entities at or above the screening threshold")
        second = dict(PASSAGE_FIXTURE, title="Screening B", location="Data record 11",
                      text="Eligible population: Eligible entities with second-band values")
        third = dict(PASSAGE_FIXTURE, title="Other measure", location="Data record 12")
        dependent = dict(PASSAGE_FIXTURE, title="Eligible Entities", location="Data record 13",
                         text="Eligible population: Entities meeting the sample minimum")
        ranked = [("fixture", p) for p in (first, second, third)]
        actual = server.add_population_dependency(ranked, [first, second, third, dependent], 3)
        self.assertEqual([p["location"] for _, p in actual],
                         ["Data record 10", "Data record 11", "Data record 13"])
        self.assertEqual(actual[-1][0], "Referenced measure (Eligible population)")
        self.assertEqual(len(server.add_population_dependency(ranked, [dependent], 2)), 2)

    def test_population_dependency_does_not_overwrite_existing_reference(self):
        ranked = [("fixture", PASSAGE_FIXTURE),
                  ("fixture", dict(PASSAGE_FIXTURE, location="Data record 2",
                                   text="Eligible population: Eligible entities with second-band values")),
                  ("Referenced measure (Denominator)", dict(PASSAGE_FIXTURE, location="Data record 3"))]
        dependent = dict(PASSAGE_FIXTURE, title="Eligible entities", location="Data record 4")
        self.assertEqual(server.add_population_dependency(ranked, [dependent], 3), ranked)

    def test_live_evaluator_does_not_pass_partial_evidence_fallback(self):
        evidence = {"E1": {"tool": "query_database",
                           "result": dict(SQL_FIXTURE, status="executed",
                                          rows=[{"order_count": 625}])}}
        answer = agent.FALLBACK_MARKER + " 625 [E1]"
        checks = live.evaluate("sql-canceled-count", evidence, [], {"query_database"}, answer)
        self.assertFalse(all(passed for _, passed in checks))



class DependencyCoverageTests(unittest.TestCase):
    def fixtures(self):
        other = dict(PASSAGE_FIXTURE, title="Active problem entities",
                     location="Data record 51",
                     text="Measure: Active problem entities\nEligible population: Problem entities only")
        ratio = dict(PASSAGE_FIXTURE, title="Problem Share of Eligible Entities (%)",
                     location="Data record 52",
                     text="Measure: Problem Share of Eligible Entities (%)\nDenominator: Eligible Entities\nVerified baseline (unfiltered): 3.2 %")
        target = dict(PASSAGE_FIXTURE, title="Eligible Entities",
                      location="Data record 53",
                      text="Measure: Eligible Entities\nEligible population: All entities meeting the sample minimum\nVerified baseline (unfiltered): 456")
        distractor = dict(PASSAGE_FIXTURE, title="Other Measure", location="Data record 54")
        return other, ratio, target, distractor

    def test_exact_ratio_and_denominator_survive_distracting_rankings(self):
        other, ratio, target, distractor = self.fixtures()
        ranked = [("semantic", p) for p in (other, distractor, ratio)]
        question = "What is the denominator of the problem share of eligible entities?"
        selected = server.select_document_evidence(
            ranked, [other, ratio, target, distractor], "active problems", question, 3)
        self.assertEqual([p["location"] for _, p in selected],
                         ["Data record 52", "Data record 53", "Data record 51"])
        self.assertEqual(selected[1][0], "Referenced measure (Denominator)")
        links = server.returned_measure_links([p for _, p in selected])
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["referenced_verified_baseline_unfiltered"], "456")
        self.assertEqual(links[0]["referenced_eligible_population"],
                         "All entities meeting the sample minimum")

    def test_two_slot_direct_call_resolves_named_ratio_dependency(self):
        other, ratio, target, distractor = self.fixtures()
        selected = server.select_document_evidence(
            [("semantic", p) for p in (other, ratio)], [other, ratio, target, distractor],
            "Problem Share of Eligible Entities", "", 2)
        self.assertEqual([p["location"] for _, p in selected],
                         ["Data record 52", "Data record 53"])

    def test_missing_dependency_is_not_fabricated(self):
        other, ratio, target, distractor = self.fixtures()
        selected = server.select_document_evidence(
            [("semantic", p) for p in (other, ratio, distractor)],
            [other, ratio, distractor], "Problem Share of Eligible Entities", "", 3)
        self.assertEqual(server.returned_measure_links([p for _, p in selected]), [])
        self.assertNotIn(target, [p for _, p in selected])

    def test_fallback_also_follows_catalogue_denominator(self):
        other, ratio, target, distractor = self.fixtures()
        with patch.object(server, "load_knowledge", return_value=[other, ratio, target, distractor]), \
             patch.object(server, "get_cached_index", return_value=(object(), None, "memory_hit")), \
             patch.object(server, "advanced_search", side_effect=RuntimeError("fixture failure")), \
             patch.object(server, "retrieve_passages", return_value=[other, ratio]):
            evidence = server.search_knowledge("Problem Share of Eligible Entities", limit=3)
        self.assertEqual(evidence["retrieval_method"], "keyword_fallback")
        self.assertEqual(evidence["returned_passages"], 3)
        self.assertEqual(evidence["requested_limit"], 3)
        self.assertEqual(evidence["measure_links"][0]["referenced_location"], "Data record 53")



class StructuredCompositionTests(unittest.IsolatedAsyncioTestCase):
    # Fictional values and different measure titles demonstrate that answers
    # are assembled from tool results, not the live benchmark's expectations.
    question = (
        "Using SQLite, how many distinct orders have the status approved? "
        "Also explain the denominator of the problem share of eligible entities "
        "according to the KPI dictionary, including the number of entities in "
        "that denominator. Cite both sources."
    )

    def evidence(self):
        _, ratio, target, _ = DependencyCoverageTests().fixtures()
        docs = [ratio, target]
        return {
            "E1": {
                "tool": "query_database",
                "result": {
                    "status": "executed",
                    "sql": "SELECT COUNT(DISTINCT x.order_id) AS result FROM olist_orders x WHERE x.order_status = 'approved';",
                    "columns": ["result"],
                    "rows": [{"result": 321}],
                    "truncated": False,
                },
            },
            "E2": {
                "tool": "search_knowledge",
                "result": {"passages": docs, "measure_links": server.returned_measure_links(docs)},
            },
        }

    async def test_complete_composition_uses_only_returned_values_and_no_model(self):
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer(
                self.question, [], self.evidence(), [], REQUIRED_MIXED)
        model.assert_not_called()
        self.assertIn("321", answer)
        self.assertIn("456", answer)
        self.assertIn("Eligible Entities", answer)
        self.assertIn("All entities meeting the sample minimum", answer)
        self.assertIn("Data record 52", answer)
        self.assertIn("Data record 53", answer)
        self.assertIn("[E1]", answer)
        self.assertIn("[E2]", answer)
        self.assertNotIn(agent.FALLBACK_MARKER, answer)

    def test_reverse_order_and_other_status(self):
        evidence = self.evidence()
        result = evidence["E1"]["result"]
        result["sql"] = "SELECT COUNT(DISTINCT order_id) FROM olist_orders WHERE order_status = 'invoiced'"
        result["rows"] = [{"result": 912}]
        q = (
            "What is the denominator of the Problem Share of Eligible Entities? "
            "Also how many distinct historical orders have status invoiced? "
            "Cite both sources."
        )
        answer = agent.structured_fact_answer(q, evidence, [], REQUIRED_MIXED)
        self.assertIsNotNone(answer)
        self.assertIn("912", answer)
        self.assertLess(answer.index("Denominator"), answer.index("Distinct historical"))

    def test_reference_only_numerator_uses_target_baseline(self):
        ratio = dict(PASSAGE_FIXTURE, title="Problem Share of Entities",
                     location="Data record 71",
                     text="Measure: Problem Share of Entities\nNumerator: Problem Entities")
        numerator = dict(PASSAGE_FIXTURE, title="Problem Entities",
                         location="Data record 72",
                         text="Measure: Problem Entities\nEligible population: Entities meeting screening rule\nVerified baseline (unfiltered): 58")
        docs = [ratio, numerator]
        evidence = {"E3": {"tool": "search_knowledge",
                           "result": {"passages": docs, "measure_links": server.returned_measure_links(docs)}}}
        answer = agent.structured_fact_answer(
            "What is the numerator of Problem Share of Entities?", evidence, [],
            {"search_knowledge"})
        self.assertIsNotNone(answer)
        self.assertIn("58", answer)
        self.assertIn("[E3]", answer)

    def test_mismatch_status_or_additional_filter_does_not_render(self):
        for sql in (
            "SELECT COUNT(DISTINCT order_id) FROM olist_orders WHERE order_status = 'processing'",
            "SELECT COUNT(DISTINCT order_id) FROM olist_orders WHERE order_status = 'approved' AND order_approved_at IS NOT NULL",
            "SELECT COUNT(order_id) FROM olist_orders WHERE order_status = 'approved'",
        ):
            with self.subTest(sql=sql):
                evidence = self.evidence()
                evidence["E1"]["result"]["sql"] = sql
                self.assertIsNone(agent.structured_fact_answer(
                    self.question, evidence, [], REQUIRED_MIXED))

    def test_truncated_or_non_scalar_sql_is_not_rendered(self):
        for change in ({"truncated": True}, {"rows": []}, {"rows": [{"result": True}]},
                       {"rows": [{"result": 1}, {"result": 2}]}):
            with self.subTest(change=change):
                evidence = self.evidence()
                evidence["E1"]["result"].update(change)
                self.assertIsNone(agent.structured_fact_answer(
                    self.question, evidence, [], REQUIRED_MIXED))

    def test_missing_or_changed_dependency_does_not_render(self):
        for change in ("missing", "changed"):
            with self.subTest(change=change):
                evidence = self.evidence()
                data = evidence["E2"]["result"]
                if change == "missing":
                    data["passages"].pop()
                else:
                    data["measure_links"][0]["referenced_verified_baseline_unfiltered"] = "9999"
                self.assertIsNone(agent.structured_fact_answer(
                    self.question, evidence, [], REQUIRED_MIXED))

    def test_unhandled_extra_subquestion_does_not_render(self):
        self.assertIsNone(agent.structured_fact_answer(
            self.question + " Also explain management actions.", self.evidence(), [],
            REQUIRED_MIXED))

    def test_filtered_or_interpretive_question_does_not_render(self):
        for q in (
            self.question.replace("status approved", "status approved in 2017"),
            self.question.replace("Cite both sources.", "Compare both populations."),
            self.question.replace("according to the KPI dictionary", "for the 2017 period"),
        ):
            with self.subTest(question=q):
                self.assertIsNone(agent.structured_fact_answer(
                    q, self.evidence(), [], REQUIRED_MIXED))

    def test_document_passage_conflict_is_not_rendered(self):
        evidence = self.evidence()
        evidence["E2"]["result"]["passages"][1]["text"] += "\nVerified baseline (unfiltered): 9999"
        self.assertIsNone(agent.structured_fact_answer(
            self.question, evidence, [], REQUIRED_MIXED))

    def test_incomplete_or_failed_evidence_never_uses_structured_answer(self):
        self.assertIsNone(agent.structured_fact_answer(
            self.question, self.evidence(), [{"tool": "query_database"}], REQUIRED_MIXED))
        evidence = self.evidence()
        evidence.pop("E2")
        self.assertIsNone(agent.structured_fact_answer(
            self.question, evidence, [], REQUIRED_MIXED))


class ExtendedCompositionTests(unittest.IsolatedAsyncioTestCase):
    # Synthetic values, titles, source locations and thresholds, deliberately
    # different from the live evaluation baselines.
    rank_question = (
        "For elevated-risk and severe-risk sellers, show the top two sellers in each "
        "group by eligible order count (report the count and risk class, not seller IDs). "
        "Also explain the documented classification thresholds for both risk groups. "
        "Cite the supporting documentation and tool results."
    )
    rank_required = {"get_top_sellers", "search_knowledge"}
    document_question = (
        "According to the KPI dictionary, what is the exact verified unfiltered "
        "total processed transfer value in BRL? Explain whether it represents "
        "Olist's earnings or margin and cite the source."
    )

    def ranked(self):
        def passage(title, location, content):
            return dict(PASSAGE_FIXTURE, title=title, location=f"Data record {location}",
                        text=f"Measure: {title}\n" + content)
        docs = [
            passage("Elevated-Risk Sellers", 81,
                    "Numerator: Sellers with class ELEVATED_RISK\n"
                    "Eligible population: Eligible Sellers with late rate 4 % to under 9 %\n"
                    "Limitations: Illustrative band"),
            passage("Severe-Risk Sellers", 82,
                    "Numerator: Sellers with class SEVERE_RISK\n"
                    "Eligible population: Sellers with at least 45 eligible links and late rate at least 9 %\n"
                    "Limitations: Illustrative screening choice"),
            passage("Eligible Sellers", 83,
                    "Eligible population: Sellers with at least 45 eligible links\n"
                    "Verified baseline (unfiltered): 512"),
        ]
        evidence = {"E3": {"tool": "search_knowledge",
                           "result": {"passages": docs, "measure_links": server.returned_measure_links(docs)}}}
        for label, risk, counts in [("E5", "ELEVATED_RISK", [543, 237]),
                                    ("E2", "SEVERE_RISK", [719, 501])]:
            evidence[label] = {"tool": "get_top_sellers", "result": {
                "risk_class": risk, "requested_limit": 2, "returned_records": 2,
                "records": [
                    {"risk_class": risk, "eligible_order_count": count,
                     "seller_id": f"private_fixture_{i}"}
                    for i, count in enumerate(counts)
                ],
            }}
        return evidence

    def documentary(self):
        doc = dict(PASSAGE_FIXTURE, title="Total Processed Transfer Value (R$)",
                   location="Data record 87",
                   text="Measure: Total Processed Transfer Value (R$)\n"
                        "Verified baseline (unfiltered): R$ 1,234.56\n"
                        "Limitations: Processed transfers, not earnings or margin")
        return {"E4": {"tool": "search_knowledge", "result": {"passages": [doc]}}}

    async def test_rank_composition_cites_each_group_and_shared_rule_without_model(self):
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer(
                self.rank_question, [], self.ranked(), [], self.rank_required)
            model.assert_not_called()
        for value in ("543", "237", "719", "501", "at least 45 eligible links",
                      "4 % to under 9 %", "at least 9 %", "Illustrative band",
                      "[E5]", "[E2]", "[E3]", "Data record 81", "Data record 82",
                      "Data record 83"):
            self.assertIn(value, answer)
        self.assertNotIn("private_fixture", answer)
        self.assertNotIn(agent.FALLBACK_MARKER, answer)

    def test_rank_missing_or_duplicate_group_rejected(self):
        for duplicate in (False, True):
            evidence = self.ranked()
            evidence.pop("E2")
            if duplicate:
                evidence["E1"] = copy.deepcopy(evidence["E5"])
            self.assertIsNone(agent.structured_fact_answer(
                self.rank_question, evidence, [], self.rank_required))

    def test_rank_inconsistent_counts_or_limit_rejected(self):
        for change in ({"requested_limit": 1}, {"returned_records": 3},
                       {"records": [{"risk_class": "SEVERE_RISK", "eligible_order_count": 0},
                                    {"risk_class": "SEVERE_RISK", "eligible_order_count": 100}]}):
            evidence = self.ranked()
            evidence["E2"]["result"].update(change)
            self.assertIsNone(agent.structured_fact_answer(
                self.rank_question, evidence, [], self.rank_required))

    def test_rank_wrong_or_missing_dependency_rejected(self):
        for missing in (True, False):
            evidence = self.ranked()
            data = evidence["E3"]["result"]
            if missing:
                data["passages"].pop()
            else:
                data["measure_links"][0]["referenced_eligible_population"] = "Incorrect"
            self.assertIsNone(agent.structured_fact_answer(
                self.rank_question, evidence, [], self.rank_required))

    def test_rank_extra_request_or_ids_not_silently_ignored(self):
        for question in (self.rank_question + " Also recommend a management action.",
                         self.rank_question.replace("not seller IDs", "and seller IDs"),
                         self.rank_question.replace("eligible order count", "late delivery rate")):
            self.assertIsNone(agent.structured_fact_answer(
                question, self.ranked(), [], self.rank_required))

    async def test_document_value_and_limitation_without_model(self):
        with patch.object(agent, "call_ollama") as model:
            answer = await agent.generate_answer(
                self.document_question, [], self.documentary(), [], {"search_knowledge"})
            model.assert_not_called()
        self.assertIn("R$ 1,234.56", answer)
        self.assertIn("Processed transfers, not earnings or margin", answer)
        self.assertIn("[E4]", answer)
        self.assertIn("Data record 87", answer)
        self.assertNotIn(agent.FALLBACK_MARKER, answer)

    def test_document_baseline_without_interpretation(self):
        answer = agent.structured_fact_answer(
            "What is the verified unfiltered baseline of Total Processed Transfer Value in BRL?",
            self.documentary(), [], {"search_knowledge"})
        self.assertIn("R$ 1,234.56", answer)

    def test_document_mismatched_limitation_and_extra_scope_rejected(self):
        for question in (
            self.document_question.replace("earnings or margin", "profit"),
            self.document_question.replace("unfiltered", "2017"),
            self.document_question + " Also compare with revenue.",
            self.document_question.replace("in BRL", "in USD"),
        ):
            self.assertIsNone(agent.structured_fact_answer(
                question, self.documentary(), [], {"search_knowledge"}))

    def test_document_ambiguous_value_or_missing_limitation_rejected(self):
        for extra in ("\nVerified baseline (unfiltered): R$ 999.00",
                      "\nLimitations: None"):
            evidence = self.documentary()
            evidence["E4"]["result"]["passages"][0]["text"] += extra
            self.assertIsNone(agent.structured_fact_answer(
                self.document_question, evidence, [], {"search_knowledge"}))



class EmbeddingCacheTests(unittest.TestCase):
    """Fictional vectors and temporary cache files, never actual Ollama/data."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "cache" / "semantic.json"
        self.docs = [
            dict(PASSAGE_FIXTURE, title="Fixture A", text="First distinct fixture text"),
            dict(PASSAGE_FIXTURE, title="Fixture B", location="Data record 2",
                 text="Second distinct fixture text"),
        ]
        self.digest = patch.object(cache, "embedding_model_digest", return_value="a" * 64)
        self.model = self.digest.start()
        self.addCleanup(self.digest.stop)
        self.builder = Mock(side_effect=self.build)

    @staticmethod
    def build(passages, report=False):
        result = []
        for i, passage in enumerate(passages):
            vector = [0.0] * cache.semantic.EMBEDDING_DIMENSIONS
            vector[i % len(vector)] = 1.0
            result.append({"passage": passage, "embedding": vector})
        return result

    def get(self, docs=None, **kwargs):
        return cache.get_cached_index(
            self.docs if docs is None else docs, builder=self.builder,
            cache_path=self.path, **kwargs)

    def test_create_disk_cache_without_document_text(self):
        index, identity, status = self.get()
        self.assertEqual(status, "rebuilt_and_saved")
        self.builder.assert_called_once()
        raw = self.path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        self.assertNotIn("First distinct fixture text", raw)
        self.assertNotIn("Fixture A", raw)
        self.assertNotIn("fixture_document.csv", raw)
        self.assertEqual(set(payload), {"identity", "vectors", "vectors_sha256"})
        self.assertEqual(payload["identity"], identity)
        self.assertEqual(len(index), len(self.docs))

    def test_disk_hit_uses_fresh_document_objects_no_embedding_build(self):
        original, _, _ = self.get()
        self.builder.reset_mock()
        fresh_docs = copy.deepcopy(self.docs)
        index, _, status = self.get(fresh_docs)
        self.assertEqual(status, "disk_hit")
        self.builder.assert_not_called()
        self.assertEqual(original, index)
        self.assertIs(index[0]["passage"], fresh_docs[0])

    def test_memory_hit_uses_current_document_objects_without_disk_read(self):
        index, identity, _ = self.get()
        self.builder.reset_mock()
        current = copy.deepcopy(self.docs)
        with patch.object(cache, "read_disk_cache", side_effect=AssertionError("disk read")):
            result, _, status = self.get(current, previous_index=index,
                                         previous_identity=identity)
        self.assertEqual(status, "memory_hit")
        self.builder.assert_not_called()
        self.assertIs(result[0]["passage"], current[0])

    def test_modified_text_or_source_metadata_invalidates_memory_and_disk(self):
        index, identity, _ = self.get()
        mutated = copy.deepcopy(self.docs)
        mutated[0]["text"] = "Changed text with the same title and location"
        self.builder.reset_mock()
        result, new_identity, status = self.get(mutated, previous_index=index,
                                                previous_identity=identity)
        self.assertEqual(status, "rebuilt_and_saved")
        self.assertNotEqual(identity, new_identity)
        self.builder.assert_called_once()
        self.assertEqual(result[0]["passage"]["text"], mutated[0]["text"])
        mutated[0]["location"] = "Data record 99"
        _, next_identity, status = self.get(mutated)
        self.assertEqual(status, "rebuilt_and_saved")
        self.assertNotEqual(next_identity, new_identity)

    def test_order_change_invalidates(self):
        _, old_identity, _ = self.get()
        _, identity, status = self.get(list(reversed(self.docs)))
        self.assertEqual(status, "rebuilt_and_saved")
        self.assertNotEqual(old_identity, identity)

    def test_model_digest_change_invalidates(self):
        index, identity, _ = self.get()
        self.model.return_value = "b" * 64
        self.builder.reset_mock()
        _, new_identity, status = self.get(previous_index=index, previous_identity=identity)
        self.assertEqual(status, "rebuilt_and_saved")
        self.assertNotEqual(identity, new_identity)
        self.builder.assert_called_once()

    def test_embedding_implementation_change_invalidates(self):
        source = Path(self.temp.name) / "fixture_semantic.py"
        source.write_text("# embedding implementation one", encoding="utf-8")
        with patch.object(cache.semantic, "__file__", str(source)):
            _, identity, _ = self.get()
            source.write_text("# embedding implementation two", encoding="utf-8")
            _, new_identity, status = self.get()
        self.assertEqual(status, "rebuilt_and_saved")
        self.assertNotEqual(identity, new_identity)

    def test_stale_format_version_invalidates(self):
        self.get()
        with patch.object(cache, "CACHE_VERSION", cache.CACHE_VERSION + 1):
            _, _, status = self.get()
        self.assertEqual(status, "rebuilt_and_saved")

    def test_unavailable_model_digest_disables_all_cache_reuse(self):
        index, identity, _ = self.get()
        original_cache = self.path.read_bytes()
        self.model.return_value = None
        self.builder.reset_mock()
        with patch.object(cache, "read_disk_cache", side_effect=AssertionError("disk read")):
            _, current_identity, status = self.get(previous_index=index,
                                                   previous_identity=identity)
        self.assertEqual(status, "uncached")
        self.assertIsNone(current_identity)
        self.builder.assert_called_once()
        self.assertEqual(self.path.read_bytes(), original_cache)

    def test_corrupt_json_falls_back_to_rebuild(self):
        self.get()
        self.path.write_text("invalid json", encoding="utf-8")
        _, _, status = self.get()
        self.assertEqual(status, "rebuilt_and_saved")
        json.loads(self.path.read_text(encoding="utf-8"))

    def test_valid_shape_with_invalid_checksum_rebuilds(self):
        self.get()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        # Change only a valid normalized vector, keep the old checksum.
        data["vectors"][0] = list(reversed(data["vectors"][0]))
        self.path.write_text(json.dumps(data), encoding="utf-8")
        _, _, status = self.get()
        self.assertEqual(status, "rebuilt_and_saved")

    def test_wrong_dimension_nonfinite_zero_or_boolean_vectors_rebuild(self):
        for fault in ("dimension", "nan", "norm", "bool", "count"):
            with self.subTest(fault=fault):
                self.get()
                data = json.loads(self.path.read_text(encoding="utf-8"))
                vectors = data["vectors"]
                if fault == "dimension":
                    vectors[0].pop()
                elif fault == "nan":
                    vectors[0][0] = float("nan")
                elif fault == "norm":
                    vectors[0] = [0.0] * len(vectors[0])
                elif fault == "bool":
                    vectors[0][0] = True
                else:
                    vectors.pop()
                self.path.write_text(json.dumps(data), encoding="utf-8")
                _, _, status = self.get()
                self.assertEqual(status, "rebuilt_and_saved")

    def test_failed_write_preserves_usable_fresh_index(self):
        with patch.object(cache, "write_disk_cache", return_value=False):
            index, identity, status = self.get()
        self.assertEqual(status, "rebuilt_not_saved")
        self.assertEqual(len(index), len(self.docs))
        self.assertIsNotNone(identity)
        self.assertFalse(self.path.exists())

    def test_model_changes_during_build_rejects_without_writing(self):
        self.model.side_effect = ["a" * 64, "b" * 64]
        with self.assertRaises(RuntimeError):
            self.get()
        self.assertFalse(self.path.exists())

    def test_failed_embedding_build_never_writes_cache(self):
        self.builder.side_effect = ValueError("fixture embedding failure")
        with self.assertRaises(ValueError):
            self.get()
        self.assertFalse(self.path.exists())

    def test_oversized_cache_rejected(self):
        self.path.parent.mkdir()
        self.path.write_bytes(b"x" * 513)
        identity = cache.cache_identity(self.docs)
        with patch.object(cache, "MAX_CACHE_BYTES", 512):
            index, reason = cache.read_disk_cache(self.path, identity, self.docs)
        self.assertIsNone(index)
        self.assertEqual(reason, "oversized_cache")


class ModelDigestTests(unittest.TestCase):
    def response(self, models):
        session = Mock()
        response = Mock()
        response.json.return_value = {"models": models}
        session.get.return_value = response
        manager = Mock()
        manager.__enter__ = Mock(return_value=session)
        manager.__exit__ = Mock(return_value=False)
        return manager, session

    def test_exact_model_tag_and_local_metadata_request(self):
        model = cache.semantic.EMBEDDING_MODEL
        manager, session = self.response([
            {"name": "unrelated-model", "digest": "b" * 64},
            {"name": model, "model": model, "digest": "a" * 64},
        ])
        with patch.object(cache.requests, "Session", return_value=manager):
            self.assertEqual(cache.embedding_model_digest(), "a" * 64)
        self.assertFalse(session.trust_env)
        session.get.assert_called_once_with(cache.MODEL_LIST_URL,
                                           timeout=cache.MODEL_CHECK_TIMEOUT,
                                           allow_redirects=False)

    def test_missing_ambiguous_or_malformed_model_digest_not_reused(self):
        tag = cache.semantic.EMBEDDING_MODEL
        for models in ([], [{"name": tag, "digest": "not a digest"}],
                       [{"name": tag, "digest": "a" * 64},
                        {"name": tag, "digest": "b" * 64}]):
            manager, _ = self.response(models)
            with self.subTest(models=len(models)), patch.object(
                    cache.requests, "Session", return_value=manager):
                self.assertIsNone(cache.embedding_model_digest())


class FreshCatalogueTests(unittest.TestCase):
    def test_each_search_reloads_catalogue_and_passes_previous_index_identity(self):
        first = [dict(PASSAGE_FIXTURE)]
        second = [dict(PASSAGE_FIXTURE, text="Updated current reference text")]
        index1, index2 = object(), object()
        id1, id2 = {"fixture": "one"}, {"fixture": "two"}
        with patch.object(server, "knowledge", None), \
             patch.object(server, "semantic_index", None), \
             patch.object(server, "semantic_identity", None), \
             patch.object(server, "load_knowledge", side_effect=[first, second]) as load, \
             patch.object(server, "get_cached_index", side_effect=[
                 (index1, id1, "rebuilt_and_saved"), (index2, id2, "rebuilt_and_saved")]) as cached, \
             patch.object(server, "advanced_search", side_effect=[
                 [("fixture", first[0])], [("fixture", second[0])]]):
            a = server.search_knowledge("Fixture 1", limit=1)
            b = server.search_knowledge("Fixture 2", limit=1)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(cached.call_args_list[1].args[0], second)
        self.assertIs(cached.call_args_list[1].kwargs["previous_index"], index1)
        self.assertEqual(cached.call_args_list[1].kwargs["previous_identity"], id1)
        self.assertEqual(a["passages"][0]["text"], first[0]["text"])
        self.assertEqual(b["passages"][0]["text"], second[0]["text"])
        self.assertEqual(b["embedding_index_status"], "rebuilt_and_saved")


class ReformulationCacheTests(unittest.TestCase):
    """Test exact-input, memory-only caching without actual model calls."""

    def setUp(self):
        rewrite.clear_reformulation_cache()
        self.addCleanup(rewrite.clear_reformulation_cache)
        self.docs = [{"title": "Fixture total"}, {"title": "Fixture eligible"}]
        self.question = "What is the total?"
        self.digest = self.enterContext(patch.object(
            rewrite, "get_reformulation_model_digest", return_value="a" * 64))
        self.request = self.enterContext(patch.object(
            rewrite, "request_reformulation", return_value="Fixture total"))

    def test_exact_repeat_only_calls_inference_once(self):
        first = rewrite.reformulate_query(self.question, self.docs)
        second = rewrite.reformulate_query(self.question, self.docs)
        self.assertEqual(first, second)
        self.request.assert_called_once()
        self.assertEqual(len(rewrite._reformulation_cache), 1)

    def test_different_original_question_is_not_a_hit(self):
        rewrite.reformulate_query(self.question, self.docs)
        rewrite.reformulate_query("What is the eligible total?", self.docs)
        self.assertEqual(self.request.call_count, 2)

    def test_changed_catalogue_invalidates(self):
        rewrite.reformulate_query(self.question, self.docs)
        rewrite.reformulate_query(self.question, self.docs + [{"title": "New KPI"}])
        self.assertEqual(self.request.call_count, 2)

    def test_catalogue_order_does_not_change_effective_prompt(self):
        rewrite.reformulate_query(self.question, self.docs)
        rewrite.reformulate_query(self.question, self.docs[::-1])
        self.request.assert_called_once()

    def test_changed_model_digest_invalidates(self):
        rewrite.reformulate_query(self.question, self.docs)
        self.digest.return_value = "b" * 64
        rewrite.reformulate_query(self.question, self.docs)
        self.assertEqual(self.request.call_count, 2)

    def test_changed_model_tag_invalidates(self):
        rewrite.reformulate_query(self.question, self.docs)
        with patch.object(rewrite, "MODEL", "fictional-model"):
            rewrite.reformulate_query(self.question, self.docs)
        self.assertEqual(self.request.call_count, 2)

    def test_request_options_and_prompt_invalidate(self):
        payload = {"model": "fixture", "options": {"temperature": 0.1},
                   "messages": [{"role": "system", "content": "Original"}]}
        rewrite.cached_reformulation(payload)
        changed = copy.deepcopy(payload)
        changed["options"]["temperature"] = 0.2
        rewrite.cached_reformulation(changed)
        changed["messages"][0]["content"] = "Updated"
        rewrite.cached_reformulation(changed)
        self.assertEqual(self.request.call_count, 3)

    def test_unavailable_digest_never_reuses_previous_rewrite(self):
        rewrite.reformulate_query(self.question, self.docs)
        self.digest.return_value = None
        self.request.return_value = "New uncached rewrite"
        self.assertEqual(rewrite.reformulate_query(self.question, self.docs),
                         "New uncached rewrite")
        self.assertEqual(self.request.call_count, 2)
        self.assertNotIn("New uncached rewrite", rewrite._reformulation_cache.values())

    def test_digest_change_during_inference_does_not_cache(self):
        self.digest.side_effect = ["a" * 64, "b" * 64, "b" * 64, "b" * 64]
        rewrite.reformulate_query(self.question, self.docs)
        self.assertFalse(rewrite._reformulation_cache)
        rewrite.reformulate_query(self.question, self.docs)
        self.assertEqual(self.request.call_count, 2)

    def test_failed_inference_is_not_cached(self):
        self.request.side_effect = [RuntimeError("fixture failure"), "Fixture total"]
        with self.assertRaises(RuntimeError):
            rewrite.reformulate_query(self.question, self.docs)
        self.assertFalse(rewrite._reformulation_cache)
        self.assertEqual(rewrite.reformulate_query(self.question, self.docs),
                         "Fixture total")

    def test_invalid_rewrite_is_not_cached(self):
        for bad in (None, "", "x" * 251, ["bad"]):
            self.request.return_value = bad
            with self.assertRaises(ValueError):
                rewrite.reformulate_query(self.question, self.docs)
            self.assertFalse(rewrite._reformulation_cache)

    def test_lru_limit_and_recent_hit_refresh(self):
        with patch.object(rewrite, "REFORMULATION_CACHE_LIMIT", 2):
            for q in ("A", "B", "A", "C", "A"):
                rewrite.reformulate_query(q, self.docs)
            self.assertEqual(self.request.call_count, 3)
            self.assertEqual(len(rewrite._reformulation_cache), 2)
            rewrite.reformulate_query("B", self.docs)
            self.assertEqual(self.request.call_count, 4)

    def test_clearing_rewrite_cache_requires_inference(self):
        rewrite.reformulate_query(self.question, self.docs)
        rewrite.clear_reformulation_cache()
        rewrite.reformulate_query(self.question, self.docs)
        self.assertEqual(self.request.call_count, 2)

    def test_cached_result_is_normalized_and_key_not_raw_question(self):
        self.request.return_value = "  Fixture   total  "
        self.assertEqual(rewrite.reformulate_query(self.question, self.docs),
                         "Fixture total")
        key = next(iter(rewrite._reformulation_cache))
        self.assertRegex(key, r"^[a-f0-9]{64}$")
        self.assertNotIn(self.question, key)


class RewriteModelDigestTests(unittest.TestCase):
    def test_exact_tag_lookup_is_local_and_no_redirects(self):
        response = Mock()
        response.json.return_value = {"models": [
            {"name": "other", "digest": "b" * 64},
            {"name": "fixture", "digest": "sha256:" + "A" * 64},
        ]}
        session = Mock()
        session.get.return_value = response
        manager = Mock()
        manager.__enter__ = Mock(return_value=session)
        manager.__exit__ = Mock(return_value=False)
        with patch.object(rewrite.requests, "Session", return_value=manager):
            self.assertEqual(rewrite.get_reformulation_model_digest("fixture"), "a" * 64)
        self.assertFalse(session.trust_env)
        session.get.assert_called_once_with(
            rewrite.MODEL_LIST_URL, timeout=rewrite.MODEL_CHECK_TIMEOUT,
            allow_redirects=False)

    def test_missing_ambiguous_or_malformed_identity_disables_cache(self):
        response = Mock()
        session = Mock()
        session.get.return_value = response
        manager = Mock()
        manager.__enter__ = Mock(return_value=session)
        manager.__exit__ = Mock(return_value=False)
        for payload in (
            {}, {"models": [{"name": "other", "digest": "a" * 64}]},
            {"models": [{"name": "fixture", "digest": "bad"}]},
            {"models": [{"name": "fixture", "digest": "a" * 64}] * 2},
        ):
            response.json.return_value = payload
            with patch.object(rewrite.requests, "Session", return_value=manager):
                self.assertIsNone(rewrite.get_reformulation_model_digest("fixture"))


class DirectPlanningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        client = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(
            tools=fake_discovery())))
        self.tools, self.schemas = await agent.discover_tools(client)

    def plan(self, question, history=None, required=None, schemas=None):
        return agent.direct_evidence_plan(
            question, history or [],
            agent.scoped_required_tools(question) if required is None else required,
            self.schemas if schemas is None else schemas)

    def test_explicit_status_count_preserves_original(self):
        q = "Using SQLite, how many distinct historical orders have the status approved? Return the count."
        calls = self.plan(q)
        self.assertEqual(calls, [tool_call("query_database", {"question": q})])

    def test_mixed_reference_and_sql_preserve_separate_scopes(self):
        q = ("Using SQLite, how many distinct orders have the status processing? "
             "Also explain the denominator of the high-risk share of all sellers according to the KPI dictionary. "
             "Cite both sources.")
        calls = self.plan(q)
        self.assertEqual([x["function"]["name"] for x in calls],
                         ["query_database", "search_knowledge"])
        self.assertEqual(calls[0]["function"]["arguments"]["question"],
                         "Using SQLite, how many distinct orders have the status processing")
        self.assertIn("denominator", calls[1]["function"]["arguments"]["query"])
        self.assertEqual(calls[1]["function"]["arguments"]["limit"], 3)

    def test_explicit_reference_only_can_route(self):
        q = "What is the numerator of the documented late delivery rate according to the KPI dictionary?"
        calls = self.plan(q)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "search_knowledge")

    def test_explicit_baseline_preserves_question(self):
        q = live.CASES["document-payment"]["question"]
        self.assertEqual(self.plan(q), [tool_call("search_knowledge", {"query": q, "limit": 3})])

    def test_rank_picks_requested_classes_and_limit(self):
        q = ("For moderate-risk and high-risk sellers, show the top three sellers in each "
             "group by eligible association count (report the count and risk class, not seller IDs). "
             "Also explain the documented classification thresholds for both risk groups. "
             "Cite the supporting documentation and tool results.")
        calls = self.plan(q)
        self.assertEqual(calls[:2], [
            tool_call("get_top_sellers", {"risk_class": "MODERATE_RISK", "limit": 3}),
            tool_call("get_top_sellers", {"risk_class": "HIGH_RISK", "limit": 3})
        ])
        self.assertEqual(calls[2]["function"]["name"], "search_knowledge")
        self.assertIn("moderate-risk and high-risk", calls[2]["function"]["arguments"]["query"])

    def test_history_and_missing_discovery_disable_direct_plan(self):
        q = live.CASES["sql-canceled-count"]["question"]
        self.assertIsNone(self.plan(q, history=[{"question": "Older", "answer": "Older"}]))
        self.assertIsNone(self.plan(q, schemas={}))
        self.assertIsNone(self.plan(q, required={"query_database", "search_knowledge"}))

    def test_unrecognized_or_filtered_requests_keep_model_path(self):
        questions = [
            MIXED,
            LATE,
            live.CASES["unsupported-profit"]["question"],
            "Using SQLite, how many distinct orders have the status delivered in 2018?",
            "Using SQLite, how many distinct orders have the status delivered? Also recommend actions.",
            "Using SQLite, how many distinct orders have the status canceled? How many shipped?",
            "According to the KPI dictionary, what is the exact verified unfiltered payment value? Explain why it changed.",
            "Please help with the previous result.",
            "For high-risk and moderate-risk sellers, show the top 30 sellers in each group by eligible order count (report the count and risk class, not seller IDs). Also explain the documented classification thresholds for both risk groups.",
        ]
        for q in questions:
            with self.subTest(question=q):
                self.assertIsNone(self.plan(q))

    async def test_sql_direct_call_uses_same_parser_and_context(self):
        q = live.CASES["sql-canceled-count"]["question"]
        client = fake_client(result(dict(SQL_FIXTURE, status="executed")))
        with patch.object(agent, "call_ollama") as planner, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse) as parser:
            evidence, failures, required = await agent.collect_evidence(
                client, q, [], self.tools, self.schemas)
        planner.assert_not_called()
        parser.assert_called_once_with(tool_call("query_database", {"question": q}), self.schemas)
        client.call_tool.assert_awaited_once_with(
            "query_database", {"question": q, "original_question": q})
        self.assertEqual(required, {"query_database"})
        self.assertEqual(failures, [])
        self.assertEqual(evidence["E1"]["result"]["rows"], SQL_FIXTURE["rows"])

    async def test_mixed_direct_calls_keep_full_original_and_focused_sql(self):
        q = live.CASES["mixed-eligible-share"]["question"]
        client = fake_client(result(dict(SQL_FIXTURE, status="executed")),
                             result(KNOWLEDGE_FIXTURE))
        with patch.object(agent, "call_ollama") as planner, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(
                client, q, [], self.tools, self.schemas)
        planner.assert_not_called()
        self.assertEqual(failures, [])
        self.assertEqual(required, {"query_database", "search_knowledge"})
        self.assertEqual([v["tool"] for v in evidence.values()],
                         ["query_database", "search_knowledge"])
        for call in client.call_tool.await_args_list:
            self.assertEqual(call.args[1]["original_question"], q)
        self.assertNotIn("denominator", client.call_tool.await_args_list[0].args[1]["question"])
        self.assertEqual(client.call_tool.await_args_list[1].args[1]["limit"], 3)

    async def test_ranking_calls_three_tools_without_planning(self):
        q = live.CASES["mixed-risk-thresholds"]["question"]
        client = fake_client(result({"risk_class": "HIGH_RISK", "records": []}),
                             result({"risk_class": "MODERATE_RISK", "records": []}),
                             result(KNOWLEDGE_FIXTURE))
        with patch.object(agent, "call_ollama") as planner, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(
                client, q, [], self.tools, self.schemas)
        planner.assert_not_called()
        self.assertEqual(client.call_tool.await_count, 3)
        self.assertEqual([v["tool"] for v in evidence.values()],
                         ["get_top_sellers", "get_top_sellers", "search_knowledge"])
        self.assertEqual(failures, [])
        self.assertEqual(required, {"get_top_sellers", "search_knowledge"})

    async def test_direct_scope_rejection_is_failure_not_evidence(self):
        q = live.CASES["sql-canceled-count"]["question"]
        client = fake_client(result({"status": "scope_rejected", "reason": "Fixture rejection"}))
        with patch.object(agent, "call_ollama") as planner, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(
                client, q, [], self.tools, self.schemas)
        planner.assert_not_called()
        self.assertEqual(evidence, {})
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["status"], "scope_rejected")

    async def test_missing_evidence_after_direct_plan_uses_existing_model_fallback(self):
        q = live.CASES["mixed-eligible-share"]["question"]
        client = fake_client(result(dict(SQL_FIXTURE, status="executed")),
                             result({"passages": []}),
                             result(KNOWLEDGE_FIXTURE))
        fallback = {"tool_calls": [
            tool_call("search_knowledge", {"query": "Fixture alternative", "limit": 3})
        ]}
        with patch.object(agent, "call_ollama", return_value=fallback) as planner, \
             patch.object(agent, "parse_tool_call", side_effect=fake_parse):
            evidence, failures, required = await agent.collect_evidence(
                client, q, [], self.tools, self.schemas)
        planner.assert_called_once()
        self.assertEqual(len(failures), 1)
        self.assertEqual(required, {"query_database", "search_knowledge"})
        self.assertEqual(len(evidence), 2)
        self.assertEqual(client.call_tool.await_count, 3)

    async def test_ambiguous_request_still_calls_real_planning_path(self):
        client = fake_client()
        with patch.object(agent, "call_ollama",
                          return_value={"content": "NOT_ENOUGH_EVIDENCE"}) as planner:
            evidence, failures, required = await agent.collect_evidence(
                client, MIXED, [], self.tools, self.schemas)
        self.assertEqual(planner.call_count, agent.MAX_ROUNDS)
        client.call_tool.assert_not_awaited()
        self.assertEqual(evidence, {})
        self.assertEqual(required, REQUIRED_MIXED)


def main():
    print("=" * 60)
    print("OLIST MCP AGENT EVALUATION")
    print("Version 0.2.6 - Deterministic Routing, Regression and Cache Tests")
    print("Target: MCP agent V0.9.4 / server V0.3.4")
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
        (server, "retrieve_passages"), (server, "get_cached_index"),
        (cache.requests, "Session"),
        (rewrite, "request_reformulation"),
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
