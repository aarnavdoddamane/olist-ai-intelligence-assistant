import csv
import json
from decimal import Decimal
from seller_analytics import DATA_PATH


# Identify sellers by risk category and order volume
def get_top_sellers(risk_class="HIGH_RISK", limit=5):

    valid_classes = [
        "HIGH_RISK",
        "MODERATE_RISK",
        "LOW_RISK",
        "INSUFFICIENT_DATA",
    ]

    if risk_class not in valid_classes:
        raise ValueError("Invalid risk classification.")

    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Limit must be between 1 and 20.")

    sellers = []

    # Read the existing dataset
    with DATA_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            # Select sellers matching the requested risk class
            if row["seller_delivery_risk_class"] == risk_class:

                count = Decimal(
                    row["seller_eligible_order_count"]
                )

                if count < 0 or count != count.to_integral_value():
                    raise ValueError("Invalid eligible order count.")

                sellers.append({
                    "seller_id": row["seller_id"],
                    "eligible_order_count": int(count),
                    "risk_class": risk_class,
                })

    # Sort sellers by eligible order count
    sellers.sort(
        key=lambda seller: (
            -seller["eligible_order_count"],
            seller["seller_id"]
        )
    )

    # Return only the requested number of sellers
    return sellers[:limit]


# Test the tool independently
if __name__ == "__main__":

    results = get_top_sellers(
        risk_class="HIGH_RISK",
        limit=5
    )

    print(json.dumps(results, indent=2))
    