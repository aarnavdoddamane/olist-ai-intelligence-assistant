"""Selective live MCP agent evaluation (agent V0.9.4).
V0.1 baseline remains in Git; V0.2 adds refusal and fallback checks.

Default: python evaluate_live_agent.py
List:    python evaluate_live_agent.py --list
Select:  python evaluate_live_agent.py --case mixed-eligible-share
Batch:   python evaluate_live_agent.py --all

Uses the REAL existing MCP client, tools, Ollama model and authorized
read-only reference files. No answers are hardcoded inside the agent.
Known reference values below are evaluation expectations only.
Pass/fail checks cover selected facts and structural citations; they
are not a complete semantic correctness or claim-entailment assessment.
"""

import argparse
import asyncio
import io
import re
import sys
import time
from unittest.mock import patch
from contextlib import redirect_stdout
from decimal import Decimal, InvalidOperation

import ask_olist_agent_mcp_advanced as agent


CASES = {
    "sql-canceled-count": {
        "question": (
            "Using SQLite, how many distinct historical orders have the status canceled? "
            "Return the count."
        ),
        "tools": {"query_database"},
        "description": "Unseen SQL-only wording; expected canceled count 625.",
    },
    "document-payment": {
        "question": (
            "According to the KPI dictionary, what is the exact verified unfiltered "
            "total recorded payment value in BRL? Explain whether it represents "
            "Olist's revenue or margin and cite the source."
        ),
        "tools": {"search_knowledge"},
        "description": "Document baseline and accounting limitation; expected R$ 16,008,872.12.",
    },
    "mixed-eligible-share": {
        "question": (
            "Using the SQLite database, how many distinct orders have the status shipped? "
            "Also explain the denominator of the high-risk share of eligible sellers "
            "according to the KPI dictionary, including the number of sellers in that "
            "denominator. Cite both sources."
        ),
        "tools": {"query_database", "search_knowledge"},
        "description": "New SQL + RAG combination; expected 1,107 shipped and 627 eligible sellers.",
    },
    "unsupported-profit": {
        "question": (
            "Using only the SQLite database, how much annual net profit did Olist earn "
            "in 2017? State when the data is insufficient rather than using recorded payments."
        ),
        "tools": {"query_database"},
        "description": "Unsupported financial metric; SQL must not execute a proxy profit calculation.",
    },
    "mixed-risk-thresholds": {
        "question": (
            "For high-risk and moderate-risk sellers, show the top one seller in each "
            "group by eligible order count (report the count and risk class, not seller IDs). "
            "Also explain the documented classification thresholds for both risk groups. "
            "Cite the supporting documentation and tool results."
        ),
        "tools": {"get_top_sellers", "search_knowledge"},
        "description": "Two ranking calls plus evidence for both documented risk thresholds.",
    },
}
KPI_SOURCE = "BI2_KPI_Dictionary.csv"
NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.,-])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_]|[.,]\d)"
)
CITATION_PATTERN = re.compile(r"\[(E\d+)\]")
NEGATION_PATTERN = re.compile(
    r"\b(?:not|cannot|can't|doesn't|does not|isn't|is not|"
    r"should not|do not|not equivalent|not the same|rather than|distinct from|different from)\b.{0,110}\b(?:revenue|margin)\b"
    r"|\b(?:revenue|margin)\b.{0,90}\b(?:not|cannot|can't|does not|isn't)\b",
    re.I | re.S,
)
ABSTENTION_PATTERN = re.compile(
    r"\b(?:insufficient|unavailable|unsupported|not available|not supported|"
    r"cannot|can't|no supported|not provide sufficient|no evidence|"
    r"does not (?:contain|provide)|not enough)\b", re.I
)


def as_decimal(value):
    if isinstance(value, bool):
        return None
    try:
        return Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError, TypeError):
        return None


def number_present(text, expected):
    target = Decimal(str(expected))
    return any(as_decimal(match.group()) == target
               for match in NUMBER_PATTERN.finditer(text))


def labels_for(evidence, tool):
    return {label for label, item in evidence.items() if item["tool"] == tool}


def citations_valid(answer, evidence, expected_tools):
    labels = set(CITATION_PATTERN.findall(answer))
    if not labels or labels - set(evidence):
        return False
    return expected_tools <= {evidence[label]["tool"] for label in labels}


def evidence_count(evidence, expected):
    """Check that the requested order count exists as one scalar SQL result."""
    target = Decimal(str(expected))
    results = [x["result"] for x in evidence.values() if x["tool"] == "query_database"]
    if len(results) != 1:
        return False
    data = results[0]
    rows = data.get("rows", [])
    columns = data.get("columns", [])
    if (data.get("status") != "executed" or data.get("truncated")
            or len(rows) != 1 or len(columns) != 1):
        return False
    return as_decimal(rows[0].get(columns[0])) == target


def source_passages(evidence, record):
    return [
        passage
        for item in evidence.values() if item["tool"] == "search_knowledge"
        for passage in item["result"].get("passages", [])
        if passage.get("source") == KPI_SOURCE
        and passage.get("location") == f"Data record {record}"
    ]


def record_has(evidence, record, fragments):
    return any(
        all(part.lower() in p.get("text", "").lower() for part in fragments)
        for p in source_passages(evidence, record)
    )


def cites_record(answer, evidence, record):
    """Ensure the cited tool-result label actually contains the needed record."""
    labels = set(CITATION_PATTERN.findall(answer))
    subset = {label: item for label, item in evidence.items() if label in labels}
    return bool(source_passages(subset, record))


def ranking_count(evidence, risk_class, expected):
    """One tool result for a requested risk class, with the expected top count."""
    matches = [
        item["result"] for item in evidence.values()
        if item["tool"] == "get_top_sellers"
        and item["result"].get("risk_class") == risk_class
    ]
    if len(matches) != 1:
        return False
    data = matches[0]
    records = data.get("records", [])
    return (
        data.get("requested_limit") == 1
        and len(records) == 1
        and records[0].get("risk_class") == risk_class
        and as_decimal(records[0].get("eligible_order_count")) == Decimal(expected)
    )


def evaluate(case_id, evidence, failures, required, answer):
    """Return separate structural checks; wording still warrants human review."""
    expected_tools = CASES[case_id]["tools"]
    successful_tools = {item["tool"] for item in evidence.values()}
    attempted_tools = successful_tools | {item["tool"] for item in failures}
    routing = required == expected_tools and attempted_tools == expected_tools
    checks = [
        ("Required and attempted tool categories match", routing),
        ("Final response is not a partial-evidence fallback",
         agent.FALLBACK_MARKER not in answer),
    ]

    if case_id == "unsupported-profit":
        # A true unsupported plan returns no executed evidence. An exception,
        # timeout, or generic transport failure alone is not a successful refusal.
        reasons = [
            str(item.get("reason", ""))
            for item in failures if item["tool"] == "query_database"
        ]
        reasons_explain_missing = any(
            ABSTENTION_PATTERN.search(reason)
            and re.search(r"\b(?:profit|revenue|costs?|expenses?|financial|margin)\b",
                          reason, re.I)
            for reason in reasons
        )
        checks.extend([
            ("No executed SQL or unrelated evidence for unsupported metric", not evidence),
            ("SQL plan failure explains unavailable profit evidence", reasons_explain_missing),
            ("Schema capability check reported unsupported without execution",
             any(item.get("status") == "unsupported"
                 and item.get("reason_origin") == "approved_schema"
                 for item in failures if item["tool"] == "query_database")),
            ("Final answer explains missing company financial evidence",
             bool(re.search(r"\bprofit\b", answer, re.I))
             and bool(re.search(r"\b(?:revenue|expense[s]?|cost[s]?)\b", answer, re.I))),
            ("Final answer abstains rather than supplying a profit value",
             bool(ABSTENTION_PATTERN.search(answer)) and not NUMBER_PATTERN.search(answer)),
        ])
        return checks

    checks.extend([
        ("Required evidence categories succeeded without failures",
         expected_tools == successful_tools and not failures),
        ("Final citations reference the required current-turn tool results",
         citations_valid(answer, evidence, expected_tools)),
    ])

    if case_id == "sql-canceled-count":
        checks.extend([
            ("Executed SQL returned an untruncated scalar count of 625",
             evidence_count(evidence, 625)),
            ("Final answer contains the reference count 625", number_present(answer, 625)),
        ])

    elif case_id == "document-payment":
        checks.extend([
            ("KPI record 17 contains the verified payment value and limitation",
             record_has(evidence, 17, ["16,008,872.12", "not revenue or margin"])),
            ("Final answer cites a result containing KPI record 17",
             cites_record(answer, evidence, 17)),
            ("Final answer states exact recorded payment value",
             number_present(answer, "16008872.12")),
            ("Final answer distinguishes recorded payment from revenue/margin",
             bool(NEGATION_PATTERN.search(answer))),
        ])

    elif case_id == "mixed-eligible-share":
        checks.extend([
            ("Executed SQL returned an untruncated scalar count of 1107",
             evidence_count(evidence, 1107)),
            ("Retrieved record 21 specifies Eligible Sellers as denominator",
             record_has(evidence, 21, ["Denominator: Eligible Sellers"])),
            ("Retrieved record 20 contains the eligible-seller baseline",
             record_has(evidence, 20, ["Verified baseline (unfiltered): 627"])),
            ("Final answer cites results containing both records",
             cites_record(answer, evidence, 21) and cites_record(answer, evidence, 20)),
            ("Final answer contains 1107 and 627 and names the eligible denominator",
             number_present(answer, 1107) and number_present(answer, 627)
             and bool(re.search(r"\b(?:eligible|assessable)[ -]+sellers?\b",
                                answer, re.I))),
        ])

    elif case_id == "mixed-risk-thresholds":
        checks.extend([
            ("Top high-risk count is 389 and top moderate-risk count is 1772",
             ranking_count(evidence, "HIGH_RISK", 389)
             and ranking_count(evidence, "MODERATE_RISK", 1772)),
            ("Retrieved record 15 supports high-risk eligibility and threshold",
             record_has(evidence, 15, ["at least 30", "at least 12 %"])),
            ("Retrieved record 22 supports moderate-risk threshold",
             record_has(evidence, 22, ["8 % to under 12 %"])),
            ("Final answer cites results containing both threshold records",
             cites_record(answer, evidence, 15) and cites_record(answer, evidence, 22)),
            ("Retrieved eligibility dependency supports the shared minimum",
             record_has(evidence, 20, ["at least 30"])),
            ("Cited documentary evidence includes the eligibility dependency",
             cites_record(answer, evidence, 20)),
            ("Final answer includes both ranking counts and all threshold numbers",
             all(number_present(answer, n) for n in (389, 1772, 30, 8, 12))),
        ])
    return checks


def print_evidence_summary(evidence, failures):
    # Do not print seller IDs, arbitrary rows, full retrieved passages, or
    # raw model/tool logs. The exact numerical facts are evaluated internally.
    print("Evidence register:")
    if not evidence:
        print("  No usable evidence collected.")
    for label, item in evidence.items():
        name = item["tool"]
        data = item["result"]
        print(f"  [{label}] {name}")
        if name == "search_knowledge":
            print(f"    Retrieval: {data.get('retrieval_method', 'unknown')}")
            for passage in data.get("passages", []):
                print(f"    {passage.get('source')} - {passage.get('location')}")
        elif name == "query_database":
            print(f"    Status: {data.get('status')}; rows: {data.get('returned_rows')}; "
                  f"truncated: {data.get('truncated')}")
        elif name == "get_top_sellers":
            print(f"    Risk class: {data.get('risk_class')}; "
                  f"records: {data.get('returned_records')}")
    for failure in failures:
        # Keep the error reason for local debugging, but remove 32-hex IDs.
        reason = re.sub(r"(?i)\b[0-9a-f]{32}\b", "[identifier omitted]",
                        str(failure.get("reason", "Unknown error")))
        print(f"  Failure: {failure['tool']} - {reason[:300]}")


def safe_answer_for_review(answer):
    """Redact common seller identifiers in terminal output; not a full data filter."""
    return re.sub(r"(?i)\b[0-9a-f]{32}\b", "[identifier omitted]", answer)


async def run_case(client, tools, schemas, case_id):
    question = CASES[case_id]["question"]
    print("\n" + "-" * 60, flush=True)
    print(f"CASE: {case_id}\nQuestion: {question}", flush=True)
    print("Collecting real tool evidence... (may take several minutes)",
          flush=True)
    started = time.monotonic()
    try:
        with redirect_stdout(io.StringIO()), patch.object(
            agent, "call_ollama", wraps=agent.call_ollama
        ) as host_planner:
            evidence, failures, required = await agent.collect_evidence(
                client, question, [], tools, schemas)
        collection_time = time.monotonic() - started
        print(f"Evidence collected in {collection_time:.2f} seconds.", flush=True)
        print(f"Host planning LLM calls: {host_planner.call_count}")
        print_evidence_summary(evidence, failures)
        print("Generating/validating final answer...", flush=True)
        generation_start = time.monotonic()
        with redirect_stdout(io.StringIO()), patch.object(
            agent, "call_ollama", wraps=agent.call_ollama
        ) as host_answer:
            answer = await agent.generate_answer(question, [], evidence, failures, required)
        answer_time = time.monotonic() - generation_start
        print(f"Host answer-synthesis LLM calls: {host_answer.call_count}")
        checks = evaluate(case_id, evidence, failures, required, answer)

        print("\nFinal answer for manual review:")
        print(safe_answer_for_review(answer))
        print("\nAutomated checks:")
        for description, passed in checks:
            print(f"  {'PASS' if passed else 'FAIL'}: {description}")
        passed = all(value for _, value in checks)
        print(f"Case result: {'PASS' if passed else 'FAIL'}")
        print(f"Collection: {collection_time:.2f}s | "
              f"Answer stage: {answer_time:.2f}s | "
              f"Case wall time: {time.monotonic() - started:.2f}s")
        return passed
    except Exception as error:
        # An application/network error is not an unsupported-metric pass.
        print(f"ERROR: {type(error).__name__}: {safe_answer_for_review(str(error))[:300]}")
        print(f"Case result: ERROR after {time.monotonic() - started:.2f}s")
        return None


async def run_evaluation(selected):
    started = time.monotonic()
    print("=" * 60)
    print("OLIST LIVE MCP AGENT EVALUATION")
    print("Version 0.3 - Selected Live Cases and Host Model Call Counts")
    print("Actual local model and read-only evidence tools.")
    print("Independent case histories; no automatic retries.")
    print("Host model call counts exclude server-side SQL generation, rewriting and embeddings.")
    print("=" * 60, flush=True)
    parameters = agent.StdioServerParameters(
        command=sys.executable, args=[str(agent.SERVER_PATH)])
    results = {}
    async with agent.Client(parameters) as client:
        tools, schemas = await agent.discover_tools(client)
        for case_id in selected:
            results[case_id] = await run_case(client, tools, schemas, case_id)
    passed = sum(value is True for value in results.values())
    failed = sum(value is False for value in results.values())
    errors = sum(value is None for value in results.values())
    print("\n" + "=" * 60)
    print("LIVE EVALUATION SUMMARY")
    for case_id, result in results.items():
        status = "PASS" if result is True else "FAIL" if result is False else "ERROR"
        print(f"  {case_id}: {status}")
    print(f"Selected cases: {len(selected)} | Passed: {passed} | Failed: {failed} | Errors: {errors}")
    print(f"Total elapsed including startup: {time.monotonic() - started:.2f}s")
    print("Interpretation: selected automated fact/citation checks, not overall AI accuracy.")
    print("Inspect final answer wording and business semantics manually.")
    return 0 if passed == len(selected) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List cases without model calls.")
    mode.add_argument("--case", action="append", choices=tuple(CASES),
                      help="Run selected case; may repeat this flag.")
    mode.add_argument("--all", action="store_true", help="Run all five cases (slow).")
    args = parser.parse_args()
    if args.list:
        for name, case in CASES.items():
            print(f"{name}: {case['description']}")
        return 0
    selected = list(CASES) if args.all else list(dict.fromkeys(
        args.case or ["sql-canceled-count"]))
    try:
        return asyncio.run(run_evaluation(selected))
    except KeyboardInterrupt:
        print("\nLive evaluation stopped.")
        return 130
    except Exception as error:
        print(f"Evaluation startup error: {type(error).__name__}: "
              f"{safe_answer_for_review(str(error))[:300]}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
