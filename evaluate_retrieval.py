from knowledge_retrieval import (
    load_knowledge,
    retrieve_passages
)


# ==================================================
# RETRIEVAL EVALUATION DATASET
# ==================================================

TEST_CASES = [
    {
        "name": "Total recorded payment value",
        "question": (
            "total recorded payment value definition and "
            "whether it can be interpreted as Olist's revenue"
        ),
        "limit": 1,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 17"
            )
        ]
    },
    {
        "name": "High-risk seller classification",
        "question": (
            "business rules for classifying sellers "
            "as high risk"
        ),
        "limit": 3,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 15"
            )
        ]
    },
    {
        "name": "Combined risk classification",
        "question": (
            "classification thresholds for high-risk "
            "and moderate-risk sellers"
        ),
        "limit": 2,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 15"
            ),
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 22"
            )
        ]
    },
    {
        "name": "High-risk share denominator",
        "question": (
            "denominator for high-risk share "
            "of all sellers"
        ),
        "limit": 1,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 16"
            )
        ]
    },
    {
        "name": "Eligible seller share definition",
        "question": (
            "high-risk share of eligible sellers"
        ),
        "limit": 1,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 21"
            )
        ]
    },
    {
        "name": "Seller display limitation",
        "question": (
            "Why is the seller sample-group label blank "
            "for sellers with no delivered orders?"
        ),
        "limit": 1,
        "expected": [
            (
                "README_setup.txt",
                "Lines 49-58"
            )
        ]
    },
    {
        "name": "Average recorded payment",
        "question": (
            "average recorded payment per paid order"
        ),
        "limit": 3,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 34"
            )
        ]
    },
    {
        "name": "Credit card payment share",
        "question": (
            "credit card payment share percentage"
        ),
        "limit": 3,
        "expected": [
            (
                "BI2_KPI_Dictionary.csv",
                "Data record 18"
            )
        ]
    }
]


# ==================================================
# TEST EXECUTION
# ==================================================

def run_evaluation():

    print("=" * 60)
    print("OLIST RETRIEVAL EVALUATION")
    print("Version 1.0 - Automated Regression Testing")
    print("=" * 60)

    knowledge = load_knowledge(report=True)

    kpi_count = sum(
        passage["source"] == "BI2_KPI_Dictionary.csv"
        for passage in knowledge
    )

    readme_count = sum(
        passage["source"] == "README_setup.txt"
        for passage in knowledge
    )

    print(f"\nKPI passages: {kpi_count}")
    print(f"README passages: {readme_count}")
    print(f"Total passages: {len(knowledge)}")

    if kpi_count != 41 or readme_count != 8:

        print("\n[WARNING] Knowledge base has changed.")

        print(
            "This evaluation was designed for the "
            "original 41 KPI and 8 README passages."
        )

    passed = 0
    failed = 0

    for number, test in enumerate(TEST_CASES, start=1):

        print("\n" + "-" * 60)
        print(f"TEST {number}: {test['name']}")
        print(f"Question: {test['question']}")
        print(f"Retrieval limit: {test['limit']}")

        results = retrieve_passages(
            question=test["question"],
            limit=test["limit"],
            passages=knowledge
        )

        retrieved = {
            (
                result["source"],
                result["location"]
            )
            for result in results
        }

        expected = set(test["expected"])

        missing = expected - retrieved

        print("\nRetrieved sources:")

        for rank, result in enumerate(results, start=1):

            print(
                f"{rank}. {result['source']} "
                f"- {result['location']} "
                f"(Score: {result['score']})"
            )

        if not missing:

            passed += 1
            print("\nRESULT: PASS")

        else:

            failed += 1
            print("\nRESULT: FAIL")

            print("Missing expected sources:")

            for source, location in sorted(missing):
                print(f"- {source}: {location}")

    total = passed + failed

    success_rate = (
        passed / total * 100
        if total
        else 0
    )

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success rate: {success_rate:.2f}%")

    if failed == 0:

        print(
            "\nAll defined retrieval tests passed."
        )

    else:

        print(
            "\nSome retrieval tests require investigation."
        )

    return failed == 0


if __name__ == "__main__":

    success = run_evaluation()

    raise SystemExit(0 if success else 1)
