
import argparse

from time import perf_counter

from knowledge_retrieval import (
    load_knowledge,
    retrieve_passages
)

from semantic_retrieval import (
    build_semantic_index,
    retrieve_semantic
)


RRF_CONSTANT = 60

CANDIDATE_LIMIT = 5

DEFAULT_LIMIT = 3


# Identify a unique knowledge passage
def passage_key(passage):

    return (
        passage["source"],
        passage["location"]
    )


# Combine ranked results using Reciprocal Rank Fusion
def fuse_rankings(
    keyword_results,
    semantic_results,
    limit=DEFAULT_LIMIT
):

    if type(limit) is not int or not 1 <= limit <= 5:
        raise ValueError(
            "Limit must be between 1 and 5."
        )

    combined = {}

    rankings = [

        ("keyword", keyword_results),

        ("semantic", semantic_results)

    ]

    for method, results in rankings:

        seen = set()

        for rank, result in enumerate(
            results,
            start=1
        ):

            key = passage_key(result)

            if key in seen:
                continue

            seen.add(key)

            if key not in combined:

                combined[key] = {
                    "source": result["source"],
                    "location": result["location"],
                    "title": result["title"],
                    "text": result["text"],
                    "score": 0.0,
                    "keyword_rank": None,
                    "semantic_rank": None
                }

            combined[key]["score"] += (
                1 / (RRF_CONSTANT + rank)
            )

            combined[key][f"{method}_rank"] = rank

    # Apply deterministic tie-breaking
    def ranking_key(item):

        keyword_rank = (
            item["keyword_rank"]
            or CANDIDATE_LIMIT + 1
        )

        semantic_rank = (
            item["semantic_rank"]
            or CANDIDATE_LIMIT + 1
        )

        return (
            -item["score"],
            min(keyword_rank, semantic_rank),
            item["source"],
            item["location"]
        )

    ranked_results = sorted(
        combined.values(),
        key=ranking_key
    )

    return ranked_results[:limit]


# Retrieve passages using both search engines
def retrieve_hybrid(
    question,
    limit=DEFAULT_LIMIT,
    passages=None,
    index=None
):

    if type(limit) is not int or not 1 <= limit <= 5:
        raise ValueError(
            "Limit must be between 1 and 5."
        )

    if not isinstance(question, str):

        raise ValueError("Question must be text.")

    question = question.strip()

    if not question:

        return []

    if passages is None:

        if index is None:

            passages = load_knowledge()

        else:

            passages = [
                item["passage"]
                for item in index
            ]

    if index is None:

        index = build_semantic_index(
            passages=passages
        )

    keyword_results = retrieve_passages(
        question,
        limit=CANDIDATE_LIMIT,
        passages=passages
    )

    semantic_results = retrieve_semantic(
        question,
        limit=CANDIDATE_LIMIT,
        index=index
    )

    return fuse_rankings(
        keyword_results,
        semantic_results,
        limit=limit
    )


# Display hybrid retrieval results
def display_results(results):

    if not results:

        print("\nNo passages retrieved.")
        return

    for number, result in enumerate(
        results,
        start=1
    ):

        print(f"\n--- HYBRID RESULT {number} ---")

        print(
            f"Source: {result['source']}"
        )

        print(
            f"Location: {result['location']}"
        )

        print(
            f"RRF score: {result['score']:.6f}"
        )

        print(
            f"Keyword rank: "
            f"{result['keyword_rank'] or 'Not retrieved'}"
        )

        print(
            f"Semantic rank: "
            f"{result['semantic_rank'] or 'Not retrieved'}"
        )

        print(f"\n{result['text']}")


# Compare all three methods using the existing benchmark
def run_comparison(knowledge, semantic_index):

    from evaluate_search_methods import (
        TEST_CASES,
        evaluate_results,
        summarize
    )

    records = {

        "Keyword": [],

        "Semantic": [],

        "Hybrid": []

    }

    available_sources = {
        passage_key(passage)
        for passage in knowledge
    }

    for test in TEST_CASES:

        if not set(test["expected"]).issubset(
            available_sources
        ):

            raise ValueError(
                f"Expected source is missing: "
                f"{test['name']}"
            )

    for number, test in enumerate(
        TEST_CASES,
        start=1
    ):

        question = test["question"]

        print("\n" + "=" * 60)

        print(
            f"TEST {number}: {test['name']}"
        )

        print(f"Question: {question}")

        # Keyword candidate retrieval
        start = perf_counter()

        keyword_candidates = retrieve_passages(
            question,
            limit=CANDIDATE_LIMIT,
            passages=knowledge
        )

        keyword_time = perf_counter() - start

        # Semantic candidate retrieval
        start = perf_counter()

        semantic_candidates = retrieve_semantic(
            question,
            limit=CANDIDATE_LIMIT,
            index=semantic_index
        )

        semantic_time = perf_counter() - start

        # Fuse both candidate lists
        start = perf_counter()

        hybrid_results = fuse_rankings(
            keyword_candidates,
            semantic_candidates,
            limit=DEFAULT_LIMIT
        )

        fusion_time = perf_counter() - start

        methods = [

            (
                "Keyword",
                keyword_candidates[:DEFAULT_LIMIT],
                keyword_time
            ),

            (
                "Semantic",
                semantic_candidates[:DEFAULT_LIMIT],
                semantic_time
            ),

            (
                "Hybrid",
                hybrid_results,
                keyword_time
                + semantic_time
                + fusion_time
            )

        ]

        for method, results, elapsed in methods:

            metrics = evaluate_results(
                results,
                test["expected"]
            )

            metrics["elapsed"] = elapsed

            records[method].append(metrics)

            print(f"\n{method.upper()} SEARCH")

            for rank, result in enumerate(
                results,
                start=1
            ):

                print(
                    f"  {rank}. "
                    f"{result['source']} - "
                    f"{result['location']}"
                )

            first_rank = metrics["first_rank"]

            print(
                f"  First expected source: "
                f"{first_rank or 'Not found'}"
            )

            print(
                "  Complete evidence: "
                + (
                    "PASS"
                    if metrics["complete_at_3"]
                    else "FAIL"
                )
            )

    summaries = {
        method: summarize(rows)
        for method, rows in records.items()
    }

    print("\n" + "=" * 72)

    print("THREE-METHOD RETRIEVAL EVALUATION")

    print("=" * 72)

    print(
        f"Answerable questions: {len(TEST_CASES)}"
    )

    print(
        f"Candidates per engine: {CANDIDATE_LIMIT}"
    )

    print(
        f"Evaluated results per method: {DEFAULT_LIMIT}"
    )

    print(
        f"RRF constant: {RRF_CONSTANT}"
    )

    print()

    print(
        f"{'Metric':<25}"
        f"{'Keyword':>14}"
        f"{'Semantic':>14}"
        f"{'Hybrid':>14}"
    )

    print("-" * 67)

    for label, key in [

        ("Hit@1", "hit_at_1"),

        ("Hit@3", "hit_at_3"),

        (
            "Complete evidence@3",
            "complete_at_3"
        )

    ]:

        print(
            f"{label:<25}"
            f"{summaries['Keyword'][key]:>14.2%}"
            f"{summaries['Semantic'][key]:>14.2%}"
            f"{summaries['Hybrid'][key]:>14.2%}"
        )

    for label, key in [

        ("MRR@3", "mrr"),

        (
            "Average latency (s)",
            "average_latency"
        )

    ]:

        print(
            f"{label:<25}"
            f"{summaries['Keyword'][key]:>14.4f}"
            f"{summaries['Semantic'][key]:>14.4f}"
            f"{summaries['Hybrid'][key]:>14.4f}"
        )

    print("\nEvaluation limitations:")

    print(
        "- All methods use the same knowledge base."
    )

    print(
        "- The same 11 answerable benchmark "
        "questions are reused."
    )

    print(
        "- Unsupported questions are not "
        "included in accuracy metrics."
    )

    print(
        "- Hybrid latency includes both retrieval "
        "methods and rank fusion."
    )

    print(
        "- Initial semantic indexing time "
        "is excluded from query latency."
    )

    print(
        "- Retrieval performance does not "
        "guarantee correct AI answers."
    )

    print("\nEvaluation completed.")


# Main program
def main():

    parser = argparse.ArgumentParser(
        description="Olist Hybrid Retrieval Engine"
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compare all three retrieval methods."
    )

    arguments = parser.parse_args()

    print("=" * 60)

    print("OLIST HYBRID RETRIEVAL ENGINE")

    print("Version 0.1 - Reciprocal Rank Fusion")

    print("=" * 60)

    knowledge = load_knowledge(report=True)

    start = perf_counter()

    semantic_index = build_semantic_index(
        passages=knowledge,
        report=True
    )

    elapsed = perf_counter() - start

    print(
        f"\nKnowledge passages: {len(knowledge)}"
    )

    print(
        f"Indexing time: {elapsed:.3f} seconds"
    )

    if arguments.evaluate:

        run_comparison(
            knowledge,
            semantic_index
        )

        return

    print("\nHybrid retrieval ready.")

    print("Type 'exit' to close.\n")

    while True:

        question = input(
            "Enter your question: "
        ).strip()

        if question.lower() == "exit":

            print("Goodbye!")

            break

        if not question:

            continue

        print(
            "\nCombining keyword and semantic search..."
        )

        results = retrieve_hybrid(
            question,
            passages=knowledge,
            index=semantic_index
        )

        display_results(results)

        print(
            "\nNote: High ranking does not "
            "guarantee factual evidence.\n"
        )


if __name__ == "__main__":

    main()
