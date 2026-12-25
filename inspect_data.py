import csv
from pathlib import Path

project_dir = Path(__file__).resolve().parent
portfolio_dir = project_dir.parent.parent

data_path = (
    portfolio_dir
    / "02_Datasets"
    / "Olist_BI2_Reference"
    / "03_Exports"
    / "bi2_seller_delivery_performance.csv"
)

with data_path.open("r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

print("Dataset:", data_path.name)
print("Total records:", len(rows))
print("Columns:", reader.fieldnames)

risk_counts = {}

for row in rows:
    risk = row["seller_delivery_risk_class"]
    risk_counts[risk] = risk_counts.get(risk, 0) + 1

print("\nSeller Risk Distribution:")

for risk, count in risk_counts.items():
    print(f"{risk}: {count}")

    total_sellers = len(rows)
insufficient = risk_counts["INSUFFICIENT_DATA"]
assessable = total_sellers - insufficient
high_risk = risk_counts["HIGH_RISK"]

print("\nKey Performance Indicators:")
print(f"Total sellers: {total_sellers}")
print(f"Assessable sellers: {assessable}")
print(f"Insufficient data: {insufficient / total_sellers:.2%}")
print(f"High-risk share of assessable sellers: {high_risk / assessable:.2%}")
