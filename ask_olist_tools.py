import json
from pathlib import Path

import requests

from seller_analytics import DATA_PATH, get_seller_metrics
from seller_tools import get_top_sellers


# Safety check: only use the copied BI2 dataset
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


# Load verified business metrics
metrics = get_seller_metrics()
risk = metrics["risk_counts"]
total = metrics["total_sellers"]
assessable = metrics["assessable_sellers"]


# Configure the local AI model
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
API_URL = "http://localhost:11434/api/chat"


# Provide verified business context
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

The get_top_sellers tool retrieves actual seller IDs,
eligible order counts and risk classifications from the
seller-level Olist dataset.

It supports HIGH_RISK, MODERATE_RISK, LOW_RISK
and INSUFFICIENT_DATA categories.

The tool ranks sellers by eligible order count,
not by late delivery rate.

Instructions:

- Answer using verified statistics and tool results.
- Use conversation history for follow-up questions.
- When the user requests top sellers or seller rankings
  by eligible order count, call get_top_sellers.
- Seller IDs are available through this tool.
- Do not claim that seller IDs are unavailable when
  the requested information can be obtained using the tool.
- Choose the risk category and number of results based
  on the user's question.
- Do not invent seller IDs or figures.
- Treat the verified JSON tool output as authoritative.
- Do not assume seller responsibility for delivery delays.
- Insufficient data does not necessarily mean missing records.
- Historical performance does not guarantee future performance.
- Do not introduce unsupported performance measures.
- Clearly acknowledge unavailable information.
- Ask for clarification if necessary.
- Keep answers concise and professional.
"""


# Describe the available tool to the AI
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_top_sellers",
            "description": (
                "Retrieves the actual seller IDs, eligible order counts "
                "and risk classifications from the Olist dataset. "
                "Returns sellers ranked by eligible order count. "
                "Use this tool whenever the user requests top sellers, "
                "seller IDs or seller rankings by eligible order count "
                "within a risk category."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "risk_class": {
                        "type": "string",
                        "description": "The seller risk category.",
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


# Store recent conversations
conversation_history = []


# Send a request to Ollama
def call_model(messages, available_tools=None):

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2}
    }

    if available_tools is not None:
        payload["tools"] = available_tools

    response = requests.post(
        API_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]


# Execute only the explicitly approved tool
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


# Process the user's question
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

    # Allow the AI to request a tool
    ai_message = call_model(messages, tools)

    messages.append(ai_message)
    turn.append(ai_message)

    tool_calls = ai_message.get("tool_calls", [])

    # Process a single tool call
    if tool_calls:

        if len(tool_calls) != 1:
            return "Please request one seller ranking at a time."

        tool_call = tool_calls[0]

        result = execute_tool(tool_call)

        tool_message = {
            "role": "tool",
            "tool_name": tool_call["function"]["name"],
            "content": json.dumps(result)
        }

        messages.append(tool_message)
        turn.append(tool_message)

        # Send verified results back to the AI
        final_message = call_model(messages)
        turn.append(final_message)

        answer = final_message["content"]

    else:
        answer = ai_message["content"]

    # Remember the completed conversation
    conversation_history.append(turn)

    return answer


# Start the assistant
print("=" * 50)
print("OLIST AI INTELLIGENCE ASSISTANT")
print("Version 0.3 - Tool Calling Prototype")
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