"""Local MCP server V0.3.1: restricted analytics, advanced retrieval and Text-to-SQL.

Run through a local stdio client. The earlier four-tool server remains unchanged.
No unrestricted SQL, filesystem access or write tools are exposed.
"""

import re
import sys
import threading
from contextlib import redirect_stdout
from typing import Any

import requests
from mcp.server import MCPServer

from olist_mcp_server import (
    SearchQuery,
    KnowledgeLimit,
    get_order_summary,
    get_seller_summary,
    get_top_sellers,
)
from ask_olist_agent_rag import check_dataset_safety
from ask_olist_agent_advanced import advanced_search
from database_schema import check_database_safety
from knowledge_retrieval import load_knowledge, retrieve_passages
from semantic_retrieval import build_semantic_index
from sql_query_engine import execute_sql_query
from text_to_sql import MAX_QUESTION_LENGTH, build_schema_catalogue, generate_sql_plan


mcp = MCPServer("Olist Advanced Intelligence Server")

# Re-register the three already-live-tested analytical functions.
for function in (get_order_summary, get_seller_summary, get_top_sellers):
    mcp.tool()(function)

# The advanced tools are sequential in this local prototype. Serialize their
# lazy initialization and diagnostic output; stdout is reserved for MCP.
advanced_lock = threading.RLock()
knowledge = None
semantic_index = None
schema_catalogue = None


@mcp.tool()
def search_knowledge(
    query: SearchQuery,
    limit: KnowledgeLimit = 3,
    original_question: SearchQuery | None = None,
) -> dict[str, Any]:
    """Find relevant BI2 business rules, KPI definitions, baselines and limitations.

    Uses original-question-preserving query reformulation, local embeddings,
    semantic and keyword ranking, and exact KPI dependency retrieval.
    Results are documentary evidence, not automatically verified answers.
    Provide a focused query and a limit of 1 to 3 passages.
    """
    global knowledge, semantic_index

    focus = query.strip()
    original = (original_question or query).strip()
    if not focus or not original:
        raise ValueError("Knowledge questions cannot be blank.")

    with advanced_lock, redirect_stdout(sys.stderr):
        if knowledge is None:
            knowledge = load_knowledge(report=True)

        try:
            if semantic_index is None:
                print("[MCP KNOWLEDGE INDEX] Building local embeddings.")
                semantic_index = build_semantic_index(
                    passages=knowledge, report=True
                )

            ranked = advanced_search(
                original, focus, knowledge, semantic_index, {}
            )
            passages = [
                {
                    "source": passage["source"],
                    "location": passage["location"],
                    "title": passage.get("title", ""),
                    "text": passage["text"],
                    "method": method,
                }
                for method, passage in ranked[:limit]
            ]
            retrieval_method = "advanced_semantic_and_keyword"
            note = "Ranked documentary passages; relevance is not proof of answerability."

        except (
            requests.RequestException, OSError, RuntimeError,
            ValueError, KeyError, TypeError
        ) as error:
            # Keep document access available when the embedding/reformulation
            # stack fails. Never describe a fallback as successful semantic RAG.
            print(f"[MCP RETRIEVAL FALLBACK] {type(error).__name__}")
            passages = retrieve_passages(
                focus, limit=limit, passages=knowledge
            )
            retrieval_method = "keyword_fallback"
            note = (
                "Advanced retrieval failed. Focused keyword results only; "
                "the requested evidence may be incomplete."
            )

    return {
        "query": focus,
        "retrieval_method": retrieval_method,
        "returned_passages": len(passages),
        "passages": passages,
        "interpretation_limit": note,
    }


def status_count_scope(question):
    """Recognize plain delivered-status counts/rankings without date eligibility.

    Conservative lexical contract for this observed error class. Not a general
    semantic SQL parser or a proof that every filter/join is correct.
    """
    text = question.casefold()
    return bool(
        re.search(r"\bdelivered\b", text)
        and re.search(r"\b(orders?|order\s+ids?)\b", text)
        and re.search(
            r"\b(how many|number|count|counts|distinct|total|top|highest|"
            r"lowest|most|least|rank|ranking|distribution|breakdown)\b",
            text,
        )
        and not re.search(
            r"\b(date[s]?|timestamp[s]?|time|timing|hour[s]?|day[s]?|"
            r"week[s]?|month[s]?|quarter[s]?|year[s]?|period[s]?|calendar|"
            r"late|lateness|delay[s]?|on[- ]time|early|estimated|expected|"
            r"actual|duration|transit|deadline|before|"
            r"after|between|since|until|during|20\d{2})\b",
            text,
        )
    )


def has_unrequested_timestamp_reference(question, sql):
    if not status_count_scope(question):
        return False

    # Ignore ordinary SQL string literals/comments. Quoted and qualified
    # column identifiers are still matched. This is intentionally targeted.
    cleaned = re.sub(
        r"'(?:''|[^'])*'|--[^\r\n]*|/\*[\s\S]*?\*/",
        " ",
        sql,
    )
    return bool(re.search(
        r"\b(order_delivered_customer_date|order_estimated_delivery_date|"
        r"order_delivered_carrier_date|order_purchase_timestamp|order_approved_at)\b",
        cleaned,
        re.I,
    ))


def sql_scope_prompt(focus, retry=False):
    """Use only the focused analytical request; never blend document topics."""
    suffix = (
        "\nUse only requested filters and eligibility conditions."
    )
    if status_count_scope(focus):
        suffix += (
            " Count delivered status only (order_status = 'delivered'); "
            "do not filter or require delivery or estimated date columns."
        )
    if retry:
        suffix += (
            " The previous SQL was rejected for an unrequested timestamp "
            "reference. Remove that reference."
        )
    if len(focus) + len(suffix) <= MAX_QUESTION_LENGTH:
        return focus + suffix
    # Never silently truncate the business question.
    return focus


@mcp.tool()
def query_database(
    question: SearchQuery,
    original_question: SearchQuery | None = None,
) -> dict[str, Any]:
    """Generate and execute one restricted read-only SQLite query.

    Accepts a natural-language analytical question, never a request to
    execute supplied SQL. Use for historical orders, customers, regions,
    dates, items, products, reviews or recorded payment data. Do not use
    for precomputed BI2 risk classifications, documented KPI methodology,
    company revenue or profit unavailable in the database. Generated SQL
    can be semantically incorrect even when authorized and executed.
    """
    global schema_catalogue

    focus = question.strip()
    original = (original_question or question).strip()
    if not focus or not original:
        raise ValueError("SQL questions cannot be blank.")

    with advanced_lock, redirect_stdout(sys.stderr):
        if schema_catalogue is None:
            schema_catalogue = build_schema_catalogue()

        # Focused SQL question only: documentation clauses are not part of
        # the calculation. The client preserves a single SQL-only request
        # verbatim, including explicit date requirements.
        generation_seconds = 0.0
        attempts = 0

        for attempt in range(2):
            attempts += 1
            plan, elapsed = generate_sql_plan(
                sql_scope_prompt(focus, retry=bool(attempt)),
                schema_catalogue,
            )
            generation_seconds += elapsed

            if plan["status"] == "unsupported":
                return {
                    "status": "unsupported",
                    "reason": plan["reason"],
                    "sql_generation_seconds": round(generation_seconds, 3),
                }

            if not has_unrequested_timestamp_reference(focus, plan["sql"]):
                break

            print("[SQL SCOPE VALIDATION] Unrequested timestamp reference rejected before execution.")

        else:
            return {
                "status": "scope_rejected",
                "reason": (
                    "The proposed SQL added date/timestamp fields to a "
                    "status-only delivered-order count. No query was executed."
                ),
                "sql_generation_seconds": round(generation_seconds, 3),
            }

        result = execute_sql_query(
            plan["sql"], max_rows=20
        )

    return {
        "status": "executed",
        "source": "Read-only Olist reference SQLite database",
        "planner_reason_unverified": plan["reason"],
        "sql_generation_seconds": round(generation_seconds, 3),
        "scope_validation_attempts": attempts,
        "scope_contract": (
            "delivered_status_without_unrequested_timestamp_fields"
            if status_count_scope(focus) else "general_restricted_sql"
        ),
        **result,
        "interpretation_limit": (
            "Raw historical SQL result; execution does not establish "
            "correct business semantics or equivalence to a BI2 KPI."
        ),
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        check_dataset_safety()
        check_database_safety()

    mcp.run(transport="stdio")
