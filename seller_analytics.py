import csv
from pathlib import Path

DATA_PATH = (
    Path(__file__).resolve().parents[2]
    / "02_Datasets"
    / "Olist_BI2_Reference"
    / "03_Exports"
    / "bi2_seller_delivery_performance.csv"
)


def get_seller_metrics():
    risk_counts = {
        "HIGH_RISK": 0,
        "MODERATE_RISK": 0,
        "LOW_RISK": 0,
        "INSUFFICIENT_DATA": 0,
    }

    with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            risk = row["seller_delivery_risk_class"]
            risk_counts[risk] += 1

    total = sum(risk_counts.values())
    assessable = total - risk_counts["INSUFFICIENT_DATA"]

    return {
        "total_sellers": total,
        "assessable_sellers": assessable,
        "risk_counts": risk_counts,
    }


if __name__ == "__main__":
    print(get_seller_metrics())
    