import requests
import inspect_data as analysis

prompt = f"""
You are a supply chain analyst reviewing historical Olist
e-commerce seller delivery performance.

Use the following verified business statistics:

Total sellers: {analysis.total_sellers}
Assessable sellers: {analysis.assessable}
High-risk sellers: {analysis.high_risk}
Moderate-risk sellers: {analysis.risk_counts["MODERATE_RISK"]}
Low-risk sellers: {analysis.risk_counts["LOW_RISK"]}
Sellers with insufficient data: {analysis.insufficient}
Insufficient data share: {analysis.insufficient / analysis.total_sellers:.2%}
High-risk share of assessable sellers: {analysis.high_risk / analysis.assessable:.2%}
Moderate-risk share of assessable sellers: {analysis.risk_counts["MODERATE_RISK"] / analysis.assessable:.2%}
Low-risk share of assessable sellers: {analysis.risk_counts["LOW_RISK"] / analysis.assessable:.2%}
Business classification rules:
- Insufficient data: fewer than 30 eligible seller-order associations.
- High risk: at least 30 eligible associations and a late delivery rate of 12% or higher.
- Moderate risk: at least 30 eligible associations and a late delivery rate from 8% to below 12%.
- Low risk: at least 30 eligible associations and a late delivery rate below 8%.

These thresholds are defined specifically for the BI2 project.
Insufficient data means insufficient sample size, not necessarily missing records.
All low-risk, moderate-risk and high-risk sellers meet the minimum sample-size requirement.
The risk classification indicates historical delivery performance, not proven seller responsibility for delays.
Provide:
1. A short executive summary.
2. Three key business insights.
3. Three recommended management actions.
4. Important data limitations.

Use only the supplied statistics.
Do not invent numbers or assume sellers caused delivery delays.
Distinguish insufficient data from low risk.
Use the supplied percentages exactly.
Do not calculate additional percentages.
Do not infer order-level delay frequency from seller counts.
Recommend separate actions for high-risk, moderate-risk
and insufficient-data sellers.
Do not assume historical performance guarantees future reliability.
"""

print("\nGenerating AI management summary...\n")

response = requests.post(
    "http://localhost:11434/api/chat",
    json={
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {"temperature": 0.2}
    },
    timeout=300
)

response.raise_for_status()

result = response.json()

print("AI MANAGEMENT SUMMARY")
print("=" * 50)
print(result["message"]["content"])
