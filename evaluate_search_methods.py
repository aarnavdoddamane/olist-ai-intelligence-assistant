
from time import perf_counter

from knowledge_retrieval import (
    load_knowledge,
    retrieve_passages
)

from semantic_retrieval import (
    build_semantic_index,
    retrieve_semantic
)


TOP_K = 3

KPI_SOURCE = "BI2_KPI_Dictionary.csv"

README_SOURCE = "README_setup.txt"


# Expected source locations used only for evaluation
TEST_CASES = [

    {
        "name": "Total recorded payment value",
        "question": (
            "What is the total recorded payment value?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 17")
        ]
    },

    {
        "name": "High-risk seller classification",
        "question": (
            "What are the business rules used to "
            "classify high-risk sellers?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 15")
        ]
    },

    {
        "name": "Multiple risk thresholds",
        "question": (
            "What are the classification thresholds "
            "for high-risk and moderate-risk sellers?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 15"),
            (KPI_SOURCE, "Data record 22")
        ]
    },

    {
        "name": "High-risk share of all sellers",
        "question": (
            "What is the denominator used for "
            "the high-risk share of all sellers?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 16")
        ]
    },

    {
        "name": "High-risk share of eligible sellers",
        "question": (
            "What is the denominator used for "
            "the high-risk share of eligible sellers?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 21")
        ]
    },

    {
        "name": "Blank seller sample-group label",
        "question": (
            "Why is the seller sample-group label "
            "blank for sellers with no delivered orders?"
        ),
        "expected": [
            (README_SOURCE, "Lines 49-58")
        ]
    },

    {
        "name": "Average recorded payment",
        "question": (
            "What is the average recorded "
            "payment per paid order?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 34")
        ]
    },

    {
        "name": "Credit card payment share",
        "question": (
            "What is the credit card payment "
            "share percentage?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 18")
        ]
    },

    {
        "name": "Paraphrased customer payments",
        "question": (
            "How much money did customers "
            "pay through the marketplace?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 17")
        ]
    },

    {
        "name": "Paraphrased supplier reliability",
        "question": (
            "How do we identify unreliable suppliers "
            "based on their historical delivery performance?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 15")
        ]
    },

    {
        "name": "Paraphrased minimum sample size",
        "question": (
            "How much historical order activity "
            "is needed before we can evaluate a seller?"
        ),
        "expected": [
            (KPI_SOURCE, "Data record 20")
        ]
    }
]


# Questions without sufficient documented evidence
UNSUPPORTED_QUESTIONS = [

    "What is Olist's annual marketing budget?",

    "What was Olist's annual net profit?"
]


# Identify a retrieved passage
def source_key(result):

    return (
        result["source"],
        result["location"]
    )


# Measure retrieval performance for one question
def evaluate_results(results, expected):

    expected = set(expected)

    retrieved = [
        source_key(result)
        for result in results[:TOP_K]
    ]

    retrieved_set = set(retrieved)

    matching_ranks = [
        rank
        for rank, source in enumerate(
            retrieved,
            start=1
        )
        if source in expected
    ]

    first_rank = (
        min(matching_ranks)
        if matching_ranks
        else None
    )

    return {
        "hit_at_1": int(first_rank == 1),

        "hit_at_3": int(
            first_rank is not None
        ),

        "complete_at_3": int(
            expected.issubset(retrieved_set)
        ),

        "reciprocal_rank": (
            1 / first_rank
            if first_rank
            else 0
        ),

        "first_rank": first_rank
    }


# Display the retrieved source locations
def print_results(method, results, metrics, elapsed):

    print(f"\n{method}")

    if not results:

        print("No passages retrieved.")

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(
            f"  {rank}. {result['source']} - "
            f"{result['location']}"
        )

    rank = metrics["first_rank"]

    if rank is None:

        print("  First expected source: Not found")

    else:

        print(f"  First expected source: Rank {rank}")

    print(
        "  Complete evidence: "
        + (
            "PASS"
            if metrics["complete_at_3"]
            else "FAIL"
        )
    )

    print(f"  Retrieval time: {elapsed:.3f} seconds")


# Calculate aggregate performance metrics
def summarize(records):

    count = len(records)

    return {

        "total": count,

        "hit_at_1": (
            sum(
                row["hit_at_1"]
                for row in records
            ) / count
        ),

        "hit_at_3": (
            sum(
                row["hit_at_3"]
                for row in records
            ) / count
        ),

        "complete_at_3": (
            sum(
                row["complete_at_3"]
                for row in records
            ) / count
        ),

        "mrr": (
            sum(
                row["reciprocal_rank"]
                for row in records
            ) / count
        ),

        "average_latency": (
            sum(
                row["elapsed"]
                for row in records
            ) / count
        )
    }


# Run the complete comparison
def run_evaluation():

    print("=" * 60)
    print("OLIST SEARCH METHODS EVALUATION")
    print("Version 1.0 - Keyword vs Semantic")
    print("=" * 60)

    knowledge = load_knowledge(report=True)

    print(
        f"\nKnowledge passages: {len(knowledge)}"
    )

    available_sources = {
        source_key(passage)
        for passage in knowledge
    }

    for test in TEST_CASES:

        for source in test["expected"]:

            if source not in available_sources:

                raise ValueError(
                    f"Expected source is missing: {source}"
                )

    indexing_start = perf_counter()

    semantic_index = build_semantic_index(
        passages=knowledge,
        report=True
    )

    indexing_time = (
        perf_counter() - indexing_start
    )

    keyword_records = []

    semantic_records = []

    for number, test in enumerate(
        TEST_CASES,
        start=1
    ):

        print("\n" + "=" * 60)

        print(
            f"TEST {number}: {test['name']}"
        )

        print(f"Question: {test['question']}")

        print("\nExpected sources:")

        for source, location in test["expected"]:

            print(f"  {source} - {location}")

        # Keyword retrieval
        start = perf_counter()

        keyword_results = retrieve_passages(
            test["question"],
            limit=TOP_K,
            passages=knowledge
        )

        keyword_time = perf_counter() - start

        keyword_metrics = evaluate_results(
            keyword_results,
            test["expected"]
        )

        keyword_metrics["elapsed"] = keyword_time

        keyword_records.append(keyword_metrics)

        print_results(
            "KEYWORD SEARCH",
            keyword_results,
            keyword_metrics,
            keyword_time
        )

        # Semantic retrieval
        start = perf_counter()

        semantic_results = retrieve_semantic(
            test["question"],
            limit=TOP_K,
            index=semantic_index
        )

        semantic_time = perf_counter() - start

        semantic_metrics = evaluate_results(
            semantic_results,
            test["expected"]
        )

        semantic_metrics["elapsed"] = semantic_time

        semantic_records.append(semantic_metrics)

        print_results(
            "SEMANTIC SEARCH",
            semantic_results,
            semantic_metrics,
            semantic_time
        )

    keyword_summary = summarize(keyword_records)

    semantic_summary = summarize(semantic_records)

    print("\n" + "=" * 60)
    print("COMPARATIVE EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Answerable questions: {len(TEST_CASES)}")

    print(f"Retrieval limit: {TOP_K}")

    print(
        f"Semantic indexing time: "
        f"{indexing_time:.3f} seconds"
    )

    print()

    print(
        f"{'Metric':<25}"
        f"{'Keyword':>15}"
        f"{'Semantic':>15}"
    )

    print("-" * 55)

    for label, key in [

        ("Hit@1", "hit_at_1"),

        ("Hit@3", "hit_at_3"),

        ("Complete evidence@3", "complete_at_3")

    ]:

        print(
            f"{label:<25}"
            f"{keyword_summary[key]:>15.2%}"
            f"{semantic_summary[key]:>15.2%}"
        )

    print(
        f"{'MRR@3':<25}"
        f"{keyword_summary['mrr']:>15.4f}"
        f"{semantic_summary['mrr']:>15.4f}"
    )

    print(
        f"{'Average latency (s)':<25}"
        f"{keyword_summary['average_latency']:>15.4f}"
        f"{semantic_summary['average_latency']:>15.4f}"
    )

    print("\n" + "=" * 60)
    print("UNSUPPORTED QUESTION DIAGNOSTICS")
    print("=" * 60)

    for question in UNSUPPORTED_QUESTIONS:

        print(f"\nQuestion: {question}")

        keyword_results = retrieve_passages(
            question,
            limit=TOP_K,
            passages=knowledge
        )

        semantic_results = retrieve_semantic(
            question,
            limit=TOP_K,
            index=semantic_index
        )

        for method, results in [

            ("Keyword", keyword_results),

            ("Semantic", semantic_results)

        ]:

            print(
                f"  {method}: "
                f"{len(results)} passages retrieved"
            )

            if results:

                top = results[0]

                print(
                    f"  Top source: "
                    f"{top['source']} - "
                    f"{top['location']}"
                )

                print(
                    f"  Top ranking score: "
                    f"{top['score']:.4f}"
                )

    print("\nEVALUATION LIMITATIONS")

    print(
        "- Expected sources are manually defined "
        "evaluation references."
    )

    print(
        "- A matching source does not prove that "
        "a generated answer is correct."
    )

    print(
        "- Keyword scores and cosine similarity "
        "scores are not directly comparable."
    )

    print(
        "- Unsupported questions are diagnostic "
        "tests, not answerable retrieval tests."
    )

    print(
        "- Retrieval latency excludes initial "
        "semantic indexing."
    )

    print(
        "- This small benchmark does not establish "
        "general retrieval accuracy."
    )

    print("\nEvaluation completed.")


if __name__ == "__main__":

    run_evaluation()
