import json
from pathlib import Path

import requests

from seller_analytics import DATA_PATH, get_seller_metrics
from seller_tools import get_top_sellers


# Safety check: only access the copied BI2 dataset
allowed_path = (
    Path.home()
    / "AI Portfolio"
    / "02_Datasets"
    / "Olist_BI2_Reference"
    / "03_Exports"
    / "bi2_seller_delivery_performance.csv"
)

if DATA_PATH.resolve() != allowed_path or not DATA_PATH.is_file():
    raise RuntimeError("Dataset safety check failed.")


# Load verified business data
metrics = get_seller_metrics()
risk = metrics["risk_counts"]
total = metrics["total_sellers"]
assessable = metrics["assessable_sellers"]


# Model configuration
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
API_URL = "http://localhost:11434/api/chat"

MAX_TOOL_CALLS = 4
MAX_MODEL_ROUNDS = 5


# Business context and agent instructions
context = f"""
You are an Olist supply chain intelligence assistant.

Verified historical data:

Total sellers: {total}
Assessable sellers: {assessable}
High-risk sellers: {risk["HIGH_RISK"]}
Moderate-risk sellers: {risk["MODERATE_RISK"]}
Low-risk sellers: {risk["LOW_RISK"]}
Insufficient-data sellers: {risk["INSUFFICIENT_DATA"]}

Insufficient-data share: {risk["INSUFFICIENT_DATA"] / total:.2%}
High-risk share of assessable sellers: {risk["HIGH_RISK"] / assessable:.2%}
Moderate-risk share of assessable sellers: {risk["MODERATE_RISK"] / assessable:.2%}
Low-risk share of assessable sellers: {risk["LOW_RISK"] / assessable:.2%}

Business rules:

- Insufficient data: fewer than 30 eligible associations.
- High risk: minimum 30 associations and late rate >= 12%.
- Moderate risk: minimum 30 associations and late rate >= 8% but below 12%.
- Low risk: minimum 30 associations and late rate below 8%.

Available analytical tool:

get_top_sellers retrieves actual seller IDs, eligible order
counts and risk classifications from the Olist dataset.

It ranks sellers by eligible order count,
not by late delivery rate.

Instructions:

- Answer using verified statistics and tool results.
- You may call multiple tools to answer a business question.
- If a comparison involves multiple risk categories,
  retrieve information for each requested category.
- Do not provide a final answer before retrieving all
  necessary information, unless it is unavailable.
- Use conversation history for follow-up questions.
- Do not invent seller IDs or figures.
- Use verified JSON tool output as authoritative.
- Do not change or approximate seller identifiers.
- Do not assume seller responsibility for delivery delays.
- Insufficient data does not necessarily mean missing records.
- Historical performance does not guarantee future performance.
- Clearly acknowledge unavailable information.
- Do not repeatedly call a tool with the same arguments.
- Keep answers concise and professional.
"""


# Describe the available analytical tool
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_top_sellers",
            "description": (
                "Retrieves the actual seller IDs, eligible order counts "
                "and risk classifications from the Olist dataset. "
                "Returns sellers ranked by eligible order count. "
                "Use separately for each requested risk category "
                "when performing comparisons."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "risk_class": {
                        "type": "string",
                        "description": "Seller risk category.",
                        "enum": [
                            "HIGH_RISK",
                            "MODERATE_RISK",
                            "LOW_RISK",
                            "INSUFFICIENT_DATA"
                        ]
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of sellers to retrieve.",
                        "minimum": 1,
                        "maximum": 20
                    }
                },
                "required": ["risk_class", "limit"]
            }
        }
    }
]


# Store conversation history
conversation_history = []


# Communicate with the local AI model
def call_model(messages):

    response = requests.post(
        API_URL,
        json={
            "model": MODEL,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": 0.2}
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]


# Execute only the approved analytical tool
def execute_tool(tool_call):

    function = tool_call["function"]
    name = function["name"]
    arguments = function["arguments"]

    if name != "get_top_sellers":
        return {"error": "Tool not permitted."}

    if not isinstance(arguments, dict):
        return {"error": "Invalid tool arguments."}

    if set(arguments) != {"risk_class", "limit"}:
        return {"error": "Unexpected tool arguments."}

    print(f"\n[TOOL CALL] {name}")
    print(f"[ARGUMENTS] {arguments}")

    try:
        results = get_top_sellers(**arguments)

        print("\n[VERIFIED TOOL RESULTS]")
        print(json.dumps(results, indent=2))

        return results

    except (ValueError, TypeError, OSError, ArithmeticError):
        return {"error": "Tool execution failed."}


# Multi-step AI agent loop
def ask_ai(question):

    messages = [
        {"role": "system", "content": context}
    ]

    for previous_turn in conversation_history[-3:]:
        messages.extend(previous_turn)

    turn = [
        {"role": "user", "content": question}
    ]

    messages.extend(turn)

    tool_count = 0

    # Limit the number of AI processing rounds
    for step in range(MAX_MODEL_ROUNDS):

        print(f"\n[AGENT ROUND {step + 1}]")

        ai_message = call_model(messages)

        messages.append(ai_message)
        turn.append(ai_message)

        tool_calls = ai_message.get("tool_calls", [])

        # If no further tools are needed, return an answer
        if not tool_calls:

            answer = ai_message.get("content", "")

            if "<tool_call>" in answer:
                return (
                    "The model returned an unstructured tool "
                    "request. No additional tool was executed."
                )

            conversation_history.append(turn)

            return answer

        # Execute each requested analytical operation
        for tool_call in tool_calls:

            if tool_count >= MAX_TOOL_CALLS:
                return (
                    "Tool execution limit reached. "
                    "Please narrow your question."
                )

            tool_count += 1

            result = execute_tool(tool_call)

            tool_message = {
                "role": "tool",
                "tool_name": tool_call["function"]["name"],
                "content": json.dumps(result)
            }

            messages.append(tool_message)
            turn.append(tool_message)

    return (
        "Maximum agent processing rounds reached. "
        "Please ask a narrower question."
    )


# Start the AI agent
print("=" * 50)
print("OLIST AI INTELLIGENCE ASSISTANT")
print("Version 0.4 - Multi-step Agent Prototype")
print("=" * 50)
print("Dataset safety check passed.")
print("Type 'exit' to close the assistant.\n")


while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    print("\nAnalyzing your question...")

    try:
        answer = ask_ai(question)
        print(f"\nAssistant: {answer}\n")

    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        print(f"\nApplication error: {error}\n")