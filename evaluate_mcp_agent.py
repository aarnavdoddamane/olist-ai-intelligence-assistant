"""Deterministic regression tests for the V0.9.3.3 MCP agent.
V0.1 baseline tests retained; additional V0.2 reliability regressions.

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
import evaluate_live_agent as live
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
        with patch.object(server, "knowledge", [other, ratio, target, distractor]), \
             patch.object(server, "semantic_index", object()), \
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


def main():
    print("=" * 60)
    print("OLIST MCP AGENT EVALUATION")
    print("Version 0.2.3 - Deterministic Regression Tests")
    print("Target: MCP agent V0.9.3.3")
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
