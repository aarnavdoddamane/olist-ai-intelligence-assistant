"""Local MCP server V0.3.4: restricted analytics, advanced retrieval and Text-to-SQL.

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
from embedding_cache import get_cached_index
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
semantic_identity = None
schema_catalogue = None


def add_population_dependency(ranked, catalogue, limit):
    """Follow a unique exact measure title in an eligibility definition.

    Keep the leading direct results. Use the last slot for a referenced
    population only when no such population is already returned.
    No fixed record numbers, risk thresholds or metric values are embedded.
    """
    chosen = list(ranked[:limit])
    if limit < 3 or len(chosen) < 2:
        return chosen
    by_title = {}
    for passage in catalogue:
        title = passage.get("title", "").strip().casefold()
        if title:
            by_title.setdefault(title, []).append(passage)
    selected_keys = {(p.get("source"), p.get("location")) for _, p in chosen}
    # Preserve a dependency previously selected by the denominator/numerator logic.
    if len(chosen) >= limit and chosen[-1][0].startswith("Referenced measure"):
        return chosen
    for _, passage in chosen[:2]:
        for line in passage.get("text", "").splitlines():
            field, sep, value = line.partition(":")
            if not sep or field.strip().casefold() != "eligible population":
                continue
            value = value.strip().casefold()
            for title in sorted(by_title, key=len, reverse=True):
                if not (value == title or value.startswith(title + " with ")
                        or value.startswith(title + " having ")):
                    continue
                matches = by_title[title]
                if len(matches) != 1:
                    continue
                dependency = matches[0]
                key = (dependency.get("source"), dependency.get("location"))
                if key in selected_keys:
                    continue
                item = ("Referenced measure (Eligible population)", dependency)
                if len(chosen) < limit:
                    chosen.append(item)
                else:
                    chosen[-1] = item
                return chosen
    return chosen


def document_key(passage):
    return passage.get("source"), passage.get("location")


def document_fields(passage):
    fields = {}
    for line in passage.get("text", "").splitlines():
        field, sep, value = line.partition(":")
        if sep:
            fields[field.strip().casefold()] = value.strip()
    return fields


def title_phrase(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def unique_titles(catalogue):
    by_title = {}
    for passage in catalogue:
        title = passage.get("title", "").strip().casefold()
        if title:
            by_title.setdefault(title, []).append(passage)
    return {title: rows[0] for title, rows in by_title.items()
            if len(rows) == 1}


def exact_named_measures(focus, original, catalogue):
    """Match complete normalized multiword titles, not individual keywords.

    Use the original as well as the focused question so the model cannot
    accidentally displace the named measure through reformulation. Drop a
    shorter match contained in a longer named measure (e.g. its denominator
    title inside the complete ratio title). Only uniquely named records.
    """
    questions = [f" {title_phrase(text)} " for text in (original, focus)]
    matches = []
    normalized_titles = {}
    for passage in unique_titles(catalogue).values():
        phrase = title_phrase(passage.get("title", ""))
        if len(phrase.split()) >= 2:
            normalized_titles.setdefault(phrase, []).append(passage)
    for phrase, entries in normalized_titles.items():
        if len(entries) != 1:
            continue
        if any(f" {phrase} " in question for question in questions):
            matches.append((phrase, entries[0]))
    matches.sort(key=lambda item: (-len(item[0].split()), -len(item[0]), item[0]))
    selected = []
    for phrase, passage in matches:
        if any(f" {phrase} " in f" {longer} " for longer, _ in selected):
            continue
        selected.append((phrase, passage))
    return [("Exact named measure", passage) for _, passage in selected]


def referenced_measure(passage, field, titles):
    """Resolve exact named KPI relationships, not guessed text similarity."""
    value = document_fields(passage).get(field.casefold(), "").casefold()
    if field != "Eligible population":
        return titles.get(value)
    # Documented eligibility sometimes names another measure in a phrase.
    for title in sorted(titles, key=len, reverse=True):
        if (value == title or value.startswith(title + " with ")
                or value.startswith(title + " having ")):
            return titles[title]
    return None


def select_document_evidence(ranked, catalogue, focus, original, limit):
    """Reserve a bounded slot for a referenced definition if available.

    Exact named KPIs precede relevance-ranked passages. Retain up to two
    primary results; resolve dependencies by exact catalogue title. When
    three distinct primary titles were explicitly named, preserve them
    rather than silently dropping a requested measure. The server never
    exceeds the caller's validated passage limit.
    """
    exact = exact_named_measures(focus, original, catalogue)
    candidates, seen = [], set()
    for method, passage in exact + list(ranked):
        key = document_key(passage)
        if key not in seen:
            candidates.append((method, passage))
            seen.add(key)
    if not candidates or limit <= 1:
        return candidates[:limit]
    primary_count = min(limit, max(min(2, limit - 1), len(exact)))
    # With no exact title, direct limit=2 preserves two ranked passages.
    if limit == 2 and not exact:
        primary_count = 2
    titles = unique_titles(catalogue)
    # When a unique explicitly named measure refers to a requested
    # numerator/denominator, place its definition immediately next to it,
    # ahead of unrelated relevance matches. Resolve only exact references.
    requested_fields = [
        field for field in ("Denominator", "Numerator")
        if re.search(r"\b" + field.casefold() + r"s?\b",
                     f"{original} {focus}".casefold())
    ]
    if len(exact) == 1 and any(
        referenced_measure(exact[0][1], field, titles) is not None
        for field in requested_fields
    ):
        primary_count = 1
    primary = candidates[:primary_count]
    chosen = list(primary)
    seen = {document_key(p) for _, p in chosen}
    fields = requested_fields + [
        field for field in ("Denominator", "Numerator", "Eligible population")
        if field not in requested_fields
    ]
    for field in fields:
        for _, passage in primary:
            if len(chosen) >= limit:
                return chosen
            dependency = referenced_measure(passage, field, titles)
            if dependency is None or document_key(dependency) in seen:
                continue
            chosen.append((f"Referenced measure ({field})", dependency))
            seen.add(document_key(dependency))
    for method, passage in candidates[primary_count:]:
        if len(chosen) >= limit:
            break
        if document_key(passage) not in seen:
            chosen.append((method, passage))
            seen.add(document_key(passage))
    return chosen


def returned_measure_links(passages):
    """Describe only exact relationships between passages actually returned."""
    titles = unique_titles(passages)
    links = []
    for passage in passages:
        for field in ("Denominator", "Numerator", "Eligible population"):
            target = referenced_measure(passage, field, titles)
            if target is None or document_key(target) == document_key(passage):
                continue
            fields = document_fields(target)
            links.append({
                "measure": passage.get("title", ""),
                "measure_source": passage.get("source"),
                "measure_location": passage.get("location"),
                "relationship": field,
                "referenced_measure": target.get("title", ""),
                "referenced_source": target.get("source"),
                "referenced_location": target.get("location"),
                "referenced_eligible_population": fields.get("eligible population"),
                "referenced_verified_baseline_unfiltered": fields.get("verified baseline (unfiltered)"),
            })
    return links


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
    global knowledge, semantic_index, semantic_identity

    focus = query.strip()
    original = (original_question or query).strip()
    if not focus or not original:
        raise ValueError("Knowledge questions cannot be blank.")

    with advanced_lock, redirect_stdout(sys.stderr):
        # Reload the small validated catalogue on every document request.
        # Both memory and disk vectors must match the current corpus and model.
        knowledge = load_knowledge(report=knowledge is None)
        index_cache_status = "not_available"

        try:
            semantic_index, semantic_identity, index_cache_status = get_cached_index(
                knowledge, previous_index=semantic_index,
                previous_identity=semantic_identity,
                builder=build_semantic_index, report=True,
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
                for method, passage in select_document_evidence(
                    ranked, knowledge, focus, original, limit
                )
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
            ranked = [
                ("Focused keyword fallback", passage)
                for passage in retrieve_passages(
                    focus, limit=limit, passages=knowledge
                )
            ]
            passages = [
                {
                    "source": passage["source"],
                    "location": passage["location"],
                    "title": passage.get("title", ""),
                    "text": passage["text"],
                    "method": method,
                }
                for method, passage in select_document_evidence(
                    ranked, knowledge, focus, original, limit
                )
            ]
            retrieval_method = "keyword_fallback"
            note = (
                "Advanced retrieval failed. Focused keyword results only; "
                "the requested evidence may be incomplete."
            )

    return {
        "query": focus,
        "requested_limit": limit,
        "retrieval_method": retrieval_method,
        "embedding_index_status": index_cache_status,
        "returned_passages": len(passages),
        "passages": passages,
        "measure_links": returned_measure_links(passages),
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


def unsupported_financial_scope(question):
    """Narrow capability guard for explicit absent company financial metrics.

    This is based on the approved historical schema (no company financial
    statements, operating expenses or budgets). It is not a general intent
    classifier. Ignore explicit exclusion/contrast clauses so recorded-payment
    requests are not mistaken for requests to calculate company profit.
    """
    primary = re.split(r"[?!;\n]|\.\s+", question, maxsplit=1)[0].casefold()
    primary = re.split(
        r"\b(?:rather than|instead of|not (?:company |olist(?:'s)? )?|"
        r"without (?:using |calculating |estimating )?)\b", primary, maxsplit=1
    )[0]
    if not re.search(
        r"\b(?:how much|how many|what|calculate|compute|show|give|"
        r"report|estimate|determine|find|compare|total|amount)\b", primary
    ):
        return None

    if re.search(r"\b(?:marketing|advertising|corporate|operating)\s+budgets?\b", primary):
        return "The approved SQLite schema does not contain company budget records."
    if re.search(r"\b(?:profit(?:s|ability)?|net income|earnings|(?:profit|gross|net|operating)\s+margin)\b", primary):
        return (
            "The approved SQLite schema does not contain company revenue and "
            "expense records sufficient to establish profit or profit margin. "
            "Recorded customer payments are not a substitute."
        )
    if re.search(r"\b(?:company|olist(?:'s)?|marketplace(?:'s)?|annual|net|gross|operating)\s+revenue\b", primary):
        return (
            "The approved SQLite schema does not contain company revenue records. "
            "Recorded customer payments are not company revenue."
        )
    return None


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

        # Validate the approved schema before reporting an explicit absence
        # of company financial records; no SQL plan or proxy computation.
        limitation = unsupported_financial_scope(focus)
        if limitation:
            return {
                "status": "unsupported",
                "reason": limitation,
                "reason_origin": "approved_schema",
                "sql_generation_seconds": 0.0,
            }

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
