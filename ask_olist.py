import requests
from seller_analytics import get_seller_metrics


# Load verified business data
metrics = get_seller_metrics()
risk = metrics["risk_counts"]
total = metrics["total_sellers"]
assessable = metrics["assessable_sellers"]


# Provide business context to the AI
context = f"""
You are an Olist supply chain intelligence assistant.

Verified historical business data:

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

- Insufficient data: fewer than 30 eligible seller-order associations.
- High risk: minimum 30 eligible associations and late rate >= 12%.
- Moderate risk: minimum 30 eligible associations and late rate >= 8% but below 12%.
- Low risk: minimum 30 eligible associations and late rate below 8%.

Important instructions:

- Use the verified facts and business rules provided.
- Use conversation history to understand follow-up questions.
- Do not invent figures.
- Do not assume seller responsibility for delivery delays.
- Insufficient data does not necessarily mean missing records.
- Historical performance does not guarantee future performance.
- If information is unavailable, clearly say so.
- Ask for clarification if a question is ambiguous.
- Keep answers concise and professional.
"""


# Store conversation history
conversation_history = []


# Communicate with the local AI model
def ask_ai(question):

    messages = [
        {"role": "system", "content": context},
        *conversation_history[-6:],
        {"role": "user", "content": question},
    ]

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen3:4b-instruct-2507-q4_K_M",
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=300,
    )

    response.raise_for_status()

    answer = response.json()["message"]["content"]

    # Remember the latest question
    conversation_history.append(
        {"role": "user", "content": question}
    )

    # Remember the latest answer
    conversation_history.append(
        {"role": "assistant", "content": answer}
    )

    return answer


# Start the interactive assistant
print("=" * 50)
print("OLIST AI INTELLIGENCE ASSISTANT")
print("Version 0.2 - Conversational Prototype")
print("=" * 50)
print("Type 'exit' to close the assistant.\n")


# Keep the conversation running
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

    except requests.RequestException as error:
        print(f"Connection error: {error}\n")
        