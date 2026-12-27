import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


SERVER_PATH = (
    Path(__file__).resolve().parent
    / "olist_mcp_server.py"
)


def print_result(title, data):

    print(f"\n[{title}]")

    print(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        )
    )


async def call_tool(client, name, arguments):

    print(f"\n[TOOL CALL] {name}")
    print(f"[ARGUMENTS] {arguments}")

    result = await client.call_tool(
        name,
        arguments
    )

    if result.is_error:

        raise RuntimeError(
            f"Tool execution failed: {result.content}"
        )

    if result.structured_content is None:

        raise RuntimeError(
            "No structured result received."
        )

    return result.structured_content


def validate(condition, description):

    if not condition:

        raise RuntimeError(
            f"FAIL: {description}"
        )

    print(f"PASS: {description}")


async def main():

    print("=" * 60)
    print("OLIST MCP CLIENT")
    print("Version 0.2 - Multi-Tool MCP Integration")
    print("=" * 60)

    server_parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)]
    )

    async with Client(server_parameters) as client:

        print("\nMCP connection established.")

        # TEST 1: TOOL DISCOVERY

        print("\n[TOOL DISCOVERY]")

        tools = await client.list_tools()

        discovered = {
            tool.name
            for tool in tools.tools
        }

        for tool in tools.tools:

            print(f"- {tool.name}")

        expected_tools = {
            "get_order_summary",
            "get_seller_summary",
            "get_top_sellers",
            "search_knowledge"
        }

        validate(
            discovered == expected_tools,
            "All four MCP tools discovered"
        )

        # TEST 2: ORDER SUMMARY

        orders = await call_tool(
            client,
            "get_order_summary",
            {}
        )

        print_result(
            "ORDER SUMMARY",
            orders
        )

        validate(
            orders["total_orders"] == 99441
            and orders["delivered_orders"] == 96478,
            "Historical order counts"
        )

        # TEST 3: SELLER SUMMARY

        sellers = await call_tool(
            client,
            "get_seller_summary",
            {}
        )

        print_result(
            "SELLER SUMMARY",
            sellers
        )

        validate(
            sellers["total_sellers"] == 3095
            and sellers["assessable_sellers"] == 627
            and sellers["risk_counts"]["HIGH_RISK"] == 77,
            "Verified seller metrics"
        )

        # TEST 4: PARAMETER-DRIVEN SELLER RANKING

        ranking = await call_tool(
            client,
            "get_top_sellers",
            {
                "risk_class": "HIGH_RISK",
                "limit": 2
            }
        )

        print_result(
            "SELLER RANKING",
            ranking
        )

        counts = [
            row["eligible_order_count"]
            for row in ranking["records"]
        ]

        validate(
            counts == [389, 380],
            "High-risk seller ranking"
        )

        # TEST 5: BUSINESS KNOWLEDGE RETRIEVAL

        knowledge = await call_tool(
            client,
            "search_knowledge",
            {
                "query": "High-Risk Share of All Sellers denominator",
                "limit": 3
            }
        )

        print("\n[RETRIEVED SOURCES]")

        for passage in knowledge["passages"]:

            print(
                f"{passage['source']} - "
                f"{passage['location']}"
            )

        correct_source = any(
            passage["source"] == "BI2_KPI_Dictionary.csv"
            and passage["location"] == "Data record 16"
            and "Denominator: Total Sellers"
            in passage["text"]
            for passage in knowledge["passages"]
        )

        validate(
            correct_source,
            "Correct documented KPI denominator retrieved"
        )

        # TEST 6: INVALID TOOL PARAMETERS

        print("\n[SAFETY TEST]")

        invalid_result = await client.call_tool(
            "get_top_sellers",
            {
                "risk_class": "HIGH_RISK",
                "limit": 21
            }
        )

        validate(
            invalid_result.is_error,
            "Out-of-range seller limit rejected"
        )

    print("\n" + "=" * 60)
    print("ALL SIX MCP TESTS PASSED")
    print("=" * 60)

    print("\nMCP connection closed.")


if __name__ == "__main__":

    asyncio.run(main())
