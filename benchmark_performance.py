"""Measure selected retrieval stages without changing the application.

Run from the Olist project root with the existing .venv and local Ollama.
This benchmark calls the actual advanced server's document search directly.
It does NOT start MCP transport, call its host planner, run SQL, or generate
a final conversational answer. The first run starts with a fresh process
index; the second reuses process state. Ollama itself may already be warm.

The embedding cache persists vectors only; query rewrites stay in memory.
Source documents are read only.
The default question is an existing evaluation question, not a stored answer.
"""

import argparse
import hashlib
import io
import json
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from unittest.mock import patch

import ask_olist_agent_advanced as retrieval
import olist_mcp_server_advanced as server
import embedding_cache as cache
import query_reformulation as rewrite


QUESTION = (
    "According to the KPI dictionary, what is the exact verified unfiltered "
    "total recorded payment value in BRL? Explain whether it represents "
    "Olist's revenue or margin and cite the source."
)
FOCUSED_QUERY = (
    "Total Recorded Payment Value (R$): verified unfiltered baseline "
    "and documented limitations."
)


def timed(function, stage, records):
    """Wrap an actual function and measure every invocation, even on failure."""
    def wrapped(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            records[stage].append(time.perf_counter() - start)
    return wrapped


def fingerprint_evidence(data):
    """Compare exact returned evidence without printing document contents."""
    evidence = {
        "retrieval_method": data.get("retrieval_method"),
        "passages": [
            {
                "source": p.get("source"),
                "location": p.get("location"),
                "title": p.get("title"),
                "text": p.get("text"),
            }
            for p in data.get("passages", [])
        ],
        "measure_links": data.get("measure_links", []),
    }
    encoded = json.dumps(evidence, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def measure_search():
    """Instrument the existing functions in this benchmark process only."""
    timings = defaultdict(list)
    functions = [
        (server, "load_knowledge", "Load and validate documents"),
        (cache, "cache_identity", "Check cache identity and model digest"),
        (cache, "read_disk_cache", "Read and validate disk cache"),
        (cache, "write_disk_cache", "Persist validated vectors"),
        (server, "build_semantic_index", "Build semantic document index"),
        (rewrite, "get_reformulation_model_digest", "Check rewrite model digest"),
        (rewrite, "request_reformulation", "LLM query generation"),
        (retrieval, "retrieve_semantic", "Semantic query retrieval"),
        (retrieval, "retrieve_passages", "Keyword query retrieval"),
        (server, "retrieve_passages", "Keyword fallback retrieval"),
        (server, "select_document_evidence", "Select documents and dependencies"),
    ]
    # Suppress the normal verbose tool logs so only timings and source
    # locations are shown. Do not retain or print retrieved passage text.
    with ExitStack() as stack:
        for module, name, stage in functions:
            original = getattr(module, name)
            stack.enter_context(patch.object(module, name, timed(original, stage, timings)))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        start = time.perf_counter()
        data = server.search_knowledge(
            query=FOCUSED_QUERY, limit=3, original_question=QUESTION
        )
        elapsed = time.perf_counter() - start
    return data, dict(timings), elapsed


def display_run(number, data, timings, elapsed):
    print(f"RUN {number} | {'Fresh process index' if number == 1 else 'Same-process repeat'}")
    print(f"Retrieval method: {data.get('retrieval_method')}")
    print(f"Embedding index: {data.get('embedding_index_status', 'unknown')}")
    print(f"Actual LLM rewrite requests: {len(timings.get('LLM query generation', []))}")
    print(f"Passages returned: {data.get('returned_passages')}")
    print("Source locations:")
    for passage in data.get("passages", []):
        print(f"  {passage.get('source')} - {passage.get('location')}")
    print("\nStage timings (non-overlapping instrumented functions)")
    print(f"{'Stage':38s} {'Calls':>7s} {'Seconds':>12s}")
    print("-" * 60)
    stage_order = (
        "Load and validate documents",
        "Check cache identity and model digest",
        "Read and validate disk cache",
        "Persist validated vectors",
        "Build semantic document index",
        "Check rewrite model digest",
        "LLM query generation",
        "Semantic query retrieval",
        "Keyword query retrieval",
        "Keyword fallback retrieval",
        "Select documents and dependencies",
    )
    for stage in stage_order:
        durations = timings.get(stage, [])
        print(f"{stage:38s} {len(durations):7d} {sum(durations):12.3f}")
    measured = sum(sum(d) for d in timings.values())
    print("-" * 60)
    print(f"{'Other retrieval overhead':38s} {'-':>7s} {max(0.0, elapsed - measured):12.3f}")
    print(f"{'Search total':38s} {'-':>7s} {elapsed:12.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, choices=(1, 2), default=2,
                        help="One first search, or that search plus an identical repeat.")
    args = parser.parse_args()
    print("=" * 60)
    print("OLIST RETRIEVAL PERFORMANCE BENCHMARK")
    print("Version 0.3 - Embedding and Reformulation Cache")
    print("=" * 60)
    print("Actual local read-only RAG; no SQL, full-agent planning or answer synthesis.")
    print("Ollama may already be warm. No model or cache is forcibly cleared.")
    print("Index status distinguishes a new build, disk hit, memory hit and uncached mode.")
    print("Comparing the same original question and focused search query.")
    print("Rewrite cache is memory-only; each process starts with no cached rewrite.\n", flush=True)

    results = []
    for number in range(1, args.runs + 1):
        print(f"Measuring search {number}/{args.runs} ...", flush=True)
        try:
            data, timings, elapsed = measure_search()
            method = data.get("retrieval_method")
            passed = (
                method == "advanced_semantic_and_keyword"
                and isinstance(data.get("passages"), list)
                and len(data["passages"]) > 0
            )
            display_run(number, data, timings, elapsed)
            print(f"Advanced retrieval completed: {'YES' if passed else 'NO'}")
            if not passed:
                print("Fallback or unavailable evidence; do not compare this as a normal semantic run.")
            results.append((elapsed, fingerprint_evidence(data), passed))
        except Exception as error:
            print(f"Benchmark stopped: {type(error).__name__}. "
                  "Check that the reference files, Ollama and expected modules are available.")
            return 1
        print()

    print("=" * 60)
    print("BASELINE SUMMARY")
    if len(results) == 2:
        first, repeat = results
        if first[2] and repeat[2]:
            equal = first[1] == repeat[1]
            print(f"First search: {first[0]:.3f} seconds")
            print(f"Repeat search: {repeat[0]:.3f} seconds")
            print(f"Identical ordered evidence and dependency metadata: {'YES' if equal else 'NO'}")
            if first[0] > 0:
                print(f"Observed latency reduction: {(1 - repeat[0] / first[0]) * 100:.2f}%")
            if not equal:
                print("Inspect evidence variability before claiming equivalent retrieval quality.")
        else:
            print("A non-semantic or failed run prevents a valid comparison.")
    else:
        print(f"First search: {results[0][0]:.3f} seconds")
    print("This is an isolated retrieval measurement, not end-to-end agent latency or accuracy.")
    return 0 if all(row[2] for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
