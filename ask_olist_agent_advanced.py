"""Version 0.7.1 - local, multi-tool RAG with query reformulation.

Run alongside the existing Version 0.6.1 agent. No data or
previous project files are modified by this application.
"""

import json
import re

import requests

import ask_olist_agent_rag as baseline
from knowledge_retrieval import load_knowledge, retrieve_passages
from semantic_retrieval import build_semantic_index, retrieve_semantic
from query_reformulation import reformulate_query


MAX_MODEL_ROUNDS = baseline.MAX_MODEL_ROUNDS
MAX_TOOL_CALLS = baseline.MAX_TOOL_CALLS
RESULT_LIMIT = 3

PLANNER_PROMPT = baseline.PLANNER_PROMPT + """

Additional advanced retrieval instructions:
- Use search_knowledge for business facts that are not in the
  aggregate seller metrics or seller ranking tool, including
  financial and dashboard questions. This includes questions
  that may not be answerable with the available documentation.
- For search_knowledge, specify a focused query and limit 3.
  The retrieval engine compares the original user question
  with the focused query and a reformulation of the ORIGINAL
  question. Do not equate different financial concepts.
- Preserve distinctions such as total versus average, all
  versus eligible sellers, and historical versus current.
- Resolve follow-up references using conversation context.
- A retrieved passage is not proof that the requested
  information exists. Do not treat it as sufficient solely
  because it was retrieved.
"""

ANSWER_PROMPT = baseline.ANSWER_PROMPT + """

Additional answer instructions:
- If a requested exact numerical value is in the evidence,
  state that value, its units, and any relevant limitations.
- Answer the original question, not a reformulated search
  phrase. Do not substitute a different KPI.
- Distinguish recorded customer payments from revenue, profit
  and margin whenever this distinction is relevant.
- Cite only evidence that directly supports the statement.
- Do not infer causation from a historical risk label.
- A KPI's eligible population is not automatically the
  denominator of another KPI. Follow the actual denominator
  measure and distinguish it from the numerator.
- Assessable sellers include low-, moderate- and high-risk
  sellers. The sample-size requirement determines assessability;
  the late-rate thresholds determine the risk category among
  those assessable sellers. Do not apply a high-risk threshold
  to the entire assessable population.
- For an aggregate percentage, report the numerator,
  denominator, percentage and citation concisely. Do not add
  classification thresholds unless requested.
- If classification thresholds are requested, retain the
  minimum eligible-association requirement for each risk class
  as documented in the evidence.
- Do not append claims that the answer is fully verified.
- If the requested information is not supported, output
  NOT_ENOUGH_EVIDENCE alone. Do not invent a value or a reason.
"""


def source_key(passage):
    return passage["source"], passage["location"]


# Evidence routing: retain the original safeguards and
# require a documentation search for non-aggregate questions
# unless the existing ranking tool is sufficient.
def required_tools(question):
    required = baseline.required_tools(question)

    if required:
        return required

    text = question.lower()
    seller_topic = re.search(
        r"\b(sellers?|high[- ]risk|moderate[- ]risk|"
        r"low[- ]risk|insufficient[- ]data|assessable)\b",
        text,
    )
    aggregate_intent = re.search(
        r"\b(how many|number of|count|percentage|"
        r"percent|share|proportion|total)\b",
        text,
    )

    if not (seller_topic and aggregate_intent):
        required.add("search_knowledge")

    return required


# Keep the best-ranked results from separate query variants.
# No RRF weighting or similarity threshold is assumed.
def select_evidence(rankings, limit=RESULT_LIMIT):
    selected = []
    seen = set()

    for rank in range(max((len(rows) for _, rows in rankings), default=0)):
        for method, rows in rankings:
            if rank >= len(rows):
                continue

            row = rows[rank]
            key = source_key(row)

            if key in seen:
                continue

            seen.add(key)
            selected.append((method, row))

            if len(selected) == limit:
                return selected

    return selected


# Follow exact KPI references in the numerator and denominator
# fields of the best-ranked documents. Keep the two leading
# direct matches and use the remaining slot for a referenced
# definition, when a unique match exists in the catalogue.
def include_measure_dependencies(selected, knowledge):
    if not selected:
        return selected

    catalogue = {}
    for passage in knowledge:
        title = passage.get("title", "").strip().casefold()
        if title:
            catalogue.setdefault(title, []).append(passage)

    leading = list(selected[:2])
    seen = {source_key(passage) for _, passage in leading}

    for field in ("Denominator", "Numerator"):
        for _, passage in selected[:2]:
            if len(leading) >= RESULT_LIMIT:
                return leading

            for line in passage["text"].splitlines():
                label, separator, value = line.partition(":")
                if not separator or label.strip().casefold() != field.casefold():
                    continue

                matches = catalogue.get(value.strip().casefold(), [])
                if len(matches) != 1:
                    continue

                related = matches[0]
                key = source_key(related)
                if key not in seen:
                    leading.append((f"Referenced measure ({field})", related))
                    seen.add(key)
                    break

    for method, passage in selected[2:]:
        if len(leading) >= RESULT_LIMIT:
            break

        key = source_key(passage)
        if key not in seen:
            leading.append((method, passage))
            seen.add(key)

    return leading


def advanced_search(question, focused_query, knowledge, index, cache):
    print(f"[ORIGINAL QUESTION] {question}")
    print(f"[FOCUSED QUERY] {focused_query}")

    # Reformulate the ORIGINAL question, not the planner's
    # possibly altered terminology. Keep the focused query
    # separately to help resolve follow-ups and subquestions.
    rewrite_key = ("original_reformulation", question)
    if rewrite_key not in cache:
        try:
            cache[rewrite_key] = reformulate_query(question, knowledge)
        except (
            requests.RequestException, ValueError, RuntimeError,
            KeyError, TypeError, OSError
        ) as error:
            print(f"[REFORMULATION FALLBACK] {type(error).__name__}")
            cache[rewrite_key] = question

    rewritten = cache[rewrite_key]

    print(f"[REFORMULATED QUERY] {rewritten}")

    # Reuse an embedding search if this turn already used
    # the exact same query text.
    def semantic(query):
        if query not in cache:
            cache[query] = retrieve_semantic(
                query, limit=RESULT_LIMIT, index=index
            )
        return cache[query]

    variants = [
        ("Reformulated semantic", semantic(rewritten)),
        ("Original semantic", semantic(question)),
        ("Focused semantic", semantic(focused_query)),
        (
            "Reformulated keyword",
            retrieve_passages(
                rewritten, limit=RESULT_LIMIT, passages=knowledge
            ),
        ),
    ]

    selected = select_evidence(variants, RESULT_LIMIT)
    return include_measure_dependencies(selected, knowledge)


def execute_tool(tool_call, question, knowledge, index, evidence, cache):
    function = tool_call["function"]
    name = function["name"]

    # Reuse the unchanged, validated seller tool.
    if name == "get_top_sellers":
        return baseline.execute_tool(tool_call, knowledge, evidence)

    if name != "search_knowledge":
        raise ValueError(f"Unauthorized tool: {name}")

    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    if not isinstance(arguments, dict) or set(arguments) != {"query", "limit"}:
        raise ValueError("Invalid knowledge tool arguments.")

    query = arguments["query"]
    limit = arguments["limit"]

    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("Invalid knowledge search query.")

    if type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError("Knowledge limit must be 1 to 3.")

    print(f"\n[TOOL CALL] {name}")
    print(f"[ARGUMENTS] {arguments}")

    # Fixed evidence budget: up to three distinct passages so
    # that an original and a reformulated result can both survive.
    # This deliberately overrides a narrower planner limit.
    print("[SEARCH POLICY] Up to 3 distinct evidence passages.")

    passages = advanced_search(
        question, query.strip(), knowledge, index, cache
    )

    result = []
    print("\n[RETRIEVED KNOWLEDGE]")

    for method, passage in passages:
        existing_id = next(
            (
                key for key, value in evidence.items()
                if key.startswith("S")
                and value.get("document") == passage["source"]
                and value.get("location") == passage["location"]
            ),
            None,
        )

        source_id = existing_id or (
            f"S{1 + sum(key.startswith('S') for key in evidence)}"
        )

        record = {
            "source_id": source_id,
            "document": passage["source"],
            "location": passage["location"],
            "content": passage["text"],
        }

        evidence[source_id] = record
        result.append(record)

        print(
            f"[{source_id}] {passage['source']} - "
            f"{passage['location']} ({method})"
        )

    if not result:
        print("No knowledge passages retrieved.")

    return {
        "role": "tool",
        "tool_name": name,
        "content": json.dumps(result, ensure_ascii=False),
    }


def collect_evidence(question, knowledge, index):
    evidence = {
        "DATA": {
            "source": "Verified aggregate metrics",
            "metrics": baseline.build_metrics_context(),
        }
    }

    required = required_tools(question)
    executed_tools = set()
    executed_calls = {}
    tool_count = 0
    cache = {}

    messages = [
        {"role": "system", "content": PLANNER_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question,
                    "conversation_context": baseline.get_history_context(),
                    "required_evidence_tools": sorted(required),
                },
                ensure_ascii=False,
            ),
        },
    ]

    for round_number in range(1, MAX_MODEL_ROUNDS + 1):
        print(f"\n[PLANNING ROUND {round_number}]")

        message = baseline.call_ollama(messages, enable_tools=True)
        messages.append(message)
        calls = message.get("tool_calls", []) or []

        if not calls:
            missing = required - executed_tools

            if missing:
                print("[EVIDENCE CHECK] Missing:", ", ".join(sorted(missing)))
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Execute the missing required tools using "
                            "structured calls: " + ", ".join(sorted(missing))
                        ),
                    }
                )
                continue

            print("[EVIDENCE CHECK] Required tools satisfied.")
            return evidence

        new_calls = 0

        for tool_call in calls:
            function = tool_call["function"]
            name = function["name"]
            signature = json.dumps(function, sort_keys=True)

            if signature in executed_calls:
                messages.append(executed_calls[signature])
                print("[DUPLICATE TOOL CALL] Reusing result.")
                continue

            if tool_count >= MAX_TOOL_CALLS:
                raise ValueError("Tool-call limit reached. Simplify the question.")

            result = execute_tool(
                tool_call, question, knowledge, index, evidence, cache
            )

            messages.append(result)
            executed_calls[signature] = result
            executed_tools.add(name)
            tool_count += 1
            new_calls += 1

        if new_calls == 0 and not (required - executed_tools):
            return evidence

    raise ValueError("Evidence planning exceeded the allowed number of rounds.")


def generate_answer(question, evidence):
    print("\n[GENERATING GROUNDED ANSWER]")

    required = required_tools(question)
    user_content = {
        "question": question,
        "conversation_context": baseline.get_history_context(),
        "allowed_citations": [f"[{key}]" for key in evidence],
        "verified_evidence": evidence,
    }

    messages = [
        {"role": "system", "content": ANSWER_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_content, ensure_ascii=False),
        },
    ]

    for attempt in range(2):
        message = baseline.call_ollama(messages, enable_tools=False)
        answer = message.get("content", "").strip()

        # Normalize a refusal even if the model adds extra text.
        if re.match(r"^NOT_ENOUGH_EVIDENCE\b", answer):
            return (
                "The available evidence does not provide sufficient "
                "information to answer this question."
            )

        if baseline.validate_answer(answer, evidence, required):
            return answer

        print("[ANSWER VALIDATION] Invalid or missing citations. Retrying.")

        messages.append(message)
        messages.append(
            {
                "role": "user",
                "content": (
                    "Use only these exact source labels: "
                    + ", ".join(f"[{key}]" for key in evidence)
                    + ". Cite each required evidence category. "
                    "If unsupported, output NOT_ENOUGH_EVIDENCE."
                ),
            }
        )

    raise ValueError("The AI could not produce valid evidence references.")


def ask_ai(question, knowledge, index):
    evidence = collect_evidence(question, knowledge, index)
    answer = generate_answer(question, evidence)

    print("\n[SOURCE REGISTER]")

    for source_id, record in evidence.items():
        if source_id == "DATA":
            print("[DATA] Verified aggregate seller metrics")
        elif source_id.startswith("T"):
            print(f"[{source_id}] {record['tool']} - {record['arguments']}")
        elif source_id.startswith("S"):
            print(f"[{source_id}] {record['document']} - {record['location']}")

    baseline.conversation_history.append({
        "question": question,
        "answer": answer,
    })

    del baseline.conversation_history[:-baseline.MAX_HISTORY_TURNS]

    return answer


def main():
    print("=" * 60)
    print("OLIST AI INTELLIGENCE ASSISTANT")
    print("Version 0.7.1 - Context-Preserving Multi-Tool RAG Agent")
    print("=" * 60)

    baseline.check_dataset_safety()

    knowledge = load_knowledge(report=True)
    index = build_semantic_index(passages=knowledge, report=True)

    print(f"\nKnowledge passages indexed: {len(index)}")
    print("Available tools:")
    print("1. get_top_sellers")
    print("2. search_knowledge (semantic + query reformulation)")
    print("\nType 'exit' to close the assistant.")

    while True:
        try:
            question = input("\nYou: ").strip()

            if question.lower() == "exit":
                print("Goodbye!")
                break

            if not question:
                continue

            if len(question) > 1000:
                print("Please shorten the question to 1,000 characters.")
                continue

            print("\nAnalyzing your question...")
            answer = ask_ai(question, knowledge, index)
            print(f"\nAssistant: {answer}")

        except (
            requests.RequestException, ValueError, RuntimeError,
            KeyError, TypeError, OSError
        ) as error:
            print(f"\nApplication error: {error}")

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
