import sys
from contextlib import redirect_stdout
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from pydantic import Field

from ask_olist_agent_rag import check_dataset_safety
from seller_analytics import get_seller_metrics
from seller_tools import get_top_sellers as rank_sellers
from knowledge_retrieval import load_knowledge, retrieve_passages
from sql_query_engine import execute_sql_query


mcp = MCPServer("Olist Intelligence Server")


RiskClass = Literal[
    "HIGH_RISK",
    "MODERATE_RISK",
    "LOW_RISK",
    "INSUFFICIENT_DATA"
]


SellerLimit = Annotated[
    int,
    Field(ge=1, le=20, strict=True)
]


KnowledgeLimit = Annotated[
    int,
    Field(ge=1, le=3, strict=True)
]


SearchQuery = Annotated[
    str,
    Field(min_length=1, max_length=500)
]


# TOOL 1: ORDER SUMMARY

@mcp.tool()
def get_order_summary() -> dict[str, int]:
    """
    Retrieve the total distinct historical orders
    and distinct orders marked as delivered.
    """

    sql = """
        SELECT
            COUNT(DISTINCT order_id) AS total_orders,
            COUNT(
                DISTINCT CASE
                    WHEN order_status = 'delivered'
                    THEN order_id
                END
            ) AS delivered_orders
        FROM olist_orders
    """

    result = execute_sql_query(
        sql,
        max_rows=1
    )

    row = result["rows"][0]

    return {
        "total_orders": row["total_orders"],
        "delivered_orders": row["delivered_orders"]
    }


# TOOL 2: SELLER SUMMARY

@mcp.tool()
def get_seller_summary() -> dict[str, Any]:
    """
    Retrieve aggregate seller metrics and historical
    delivery risk classification counts from the
    processed BI2 seller performance dataset.
    """

    return get_seller_metrics()


# TOOL 3: SELLER RANKINGS

@mcp.tool()
def get_top_sellers(
    risk_class: RiskClass,
    limit: SellerLimit = 5
) -> dict[str, Any]:
    """
    Retrieve sellers from a selected risk class,
    ranked by eligible seller-order association count.

    Allowed risk classes:
    HIGH_RISK, MODERATE_RISK, LOW_RISK,
    INSUFFICIENT_DATA.

    The ranking measures eligible association volume,
    not the severity of late delivery performance.
    """

    records = rank_sellers(
        risk_class=risk_class,
        limit=limit
    )

    return {
        "risk_class": risk_class,
        "requested_limit": limit,
        "returned_records": len(records),
        "records": records
    }


# TOOL 4: KNOWLEDGE RETRIEVAL

@mcp.tool()
def search_knowledge(
    query: SearchQuery,
    limit: KnowledgeLimit = 3
) -> dict[str, Any]:
    """
    Retrieve relevant KPI definitions, calculation
    methodology and documented business limitations.

    Uses validated keyword retrieval from the local
    BI2 KPI dictionary and setup documentation.

    Retrieved passages are evidence, not verified
    answers to the user's question.
    """

    query = query.strip()

    if not query:
        raise ValueError(
            "Search query cannot be blank."
        )

    knowledge = load_knowledge()

    passages = retrieve_passages(
        query,
        limit=limit,
        passages=knowledge
    )

    return {
        "query": query,
        "retrieval_method": "keyword",
        "returned_passages": len(passages),
        "passages": passages
    }


# START MCP SERVER

if __name__ == "__main__":

    # Standard output is reserved for MCP messages.
    # Send startup diagnostic messages to stderr.

    with redirect_stdout(sys.stderr):

        check_dataset_safety()

    mcp.run(transport="stdio")
