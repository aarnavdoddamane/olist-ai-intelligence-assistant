import json
import math
import re
import sqlite3
import time

from database_schema import open_read_only_database


MAX_QUERY_LENGTH = 4000
MAX_RESULT_ROWS = 50
MAX_RESULT_COLUMNS = 20
MAX_CELL_LENGTH = 500
MAX_EXECUTION_SECONDS = 8
MAX_VM_STEPS = 20_000_000
PROGRESS_INTERVAL = 1000


# Explicitly approved analytical tables and columns
ALLOWED_COLUMNS = {

    "olist_customers": {
        "customer_id",
        "customer_unique_id",
        "customer_city",
        "customer_state"
    },

    "olist_order_items": {
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "shipping_limit_date",
        "price",
        "freight_value"
    },

    "olist_order_payments": {
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value"
    },

    "olist_order_reviews": {
        "review_id",
        "order_id",
        "review_score",
        "review_creation_date",
        "review_answer_timestamp"
    },

    "olist_orders": {
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    },

    "olist_products": {
        "product_id",
        "product_category_name",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm"
    },

    "olist_sellers": {
        "seller_id",
        "seller_city",
        "seller_state"
    },

    "product_category_name": {
        "product_category_name",
        "product_category_name_english"
    }
}


ALLOWED_FUNCTIONS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "total",
    "round",
    "abs",
    "coalesce",
    "ifnull",
    "nullif",
    "typeof",
    "date",
    "datetime",
    "julianday",
    "strftime",
    "substr",
    "lower",
    "upper",
    "trim",
    "length",
    "like",
    "glob",
    "instr",
    "replace"
}


class QueryRejected(ValueError):
    pass


# Validate the submitted SQL statement
def validate_query(sql):

    if not isinstance(sql, str):
        raise QueryRejected(
            "SQL must be a text string."
        )

    sql = sql.strip()

    if not sql:
        raise QueryRejected(
            "SQL cannot be empty."
        )

    if len(sql) > MAX_QUERY_LENGTH:
        raise QueryRejected(
            "SQL exceeds the maximum permitted length."
        )

    if "\x00" in sql:
        raise QueryRejected(
            "Invalid characters in SQL."
        )

    if not re.match(
        r"^(SELECT|WITH)\b",
        sql,
        flags=re.IGNORECASE
    ):
        raise QueryRejected(
            "Only SELECT and permitted WITH queries "
            "are allowed."
        )

    return sql


# SQLite-level authorization
def authorize_sql(
    action,
    argument_1,
    argument_2,
    database_name,
    source
):

    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK

    if action == sqlite3.SQLITE_READ:

        table_name = (argument_1 or "").lower()

        column_name = (argument_2 or "").lower()

        approved_columns = ALLOWED_COLUMNS.get(
            table_name
        )

        if approved_columns is None:
            return sqlite3.SQLITE_DENY

        # SQLite may report an empty column for COUNT(*)
        if (
            argument_2 == ""
            and database_name in (None, "main")
        ):
            return sqlite3.SQLITE_OK

        if (
            database_name == "main"
            and column_name in approved_columns
        ):
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_FUNCTION:

        function_name = (argument_2 or "").lower()

        if function_name in ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_OK

    # Deny every other SQLite operation by default
    return sqlite3.SQLITE_DENY


# Check whether returned values are safe to serialize
def validate_cell(value):

    if value is None:
        return value

    if isinstance(value, str):

        if len(value) > MAX_CELL_LENGTH:
            raise QueryRejected(
                "Returned text exceeds the permitted length."
            )

        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):

        if not math.isfinite(value):
            raise QueryRejected(
                "Non-finite numeric result."
            )

        return value

    raise QueryRejected(
        "Unsupported result data type."
    )


# Execute a controlled read-only SQL query
def execute_sql_query(sql, max_rows=20):

    sql = validate_query(sql)

    if (
        type(max_rows) is not int
        or not 1 <= max_rows <= MAX_RESULT_ROWS
    ):
        raise QueryRejected(
            f"max_rows must be between 1 "
            f"and {MAX_RESULT_ROWS}."
        )

    with open_read_only_database() as connection:

        # Further SQLite execution restrictions
        connection.setlimit(
            sqlite3.SQLITE_LIMIT_ATTACHED,
            0
        )

        connection.setlimit(
            sqlite3.SQLITE_LIMIT_LENGTH,
            1_000_000
        )

        connection.setlimit(
            sqlite3.SQLITE_LIMIT_SQL_LENGTH,
            MAX_QUERY_LENGTH
        )

        connection.setlimit(
            sqlite3.SQLITE_LIMIT_COLUMN,
            100
        )

        connection.set_authorizer(
            authorize_sql
        )

        start_time = time.monotonic()

        progress_calls = 0

        def check_execution_limits():

            nonlocal progress_calls

            progress_calls += 1

            elapsed = (
                time.monotonic() - start_time
            )

            estimated_steps = (
                progress_calls * PROGRESS_INTERVAL
            )

            if elapsed > MAX_EXECUTION_SECONDS:
                return 1

            if estimated_steps >= MAX_VM_STEPS:
                return 1

            return 0

        connection.set_progress_handler(
            check_execution_limits,
            PROGRESS_INTERVAL
        )

        try:

            cursor = connection.execute(sql)

            if cursor.description is None:
                raise QueryRejected(
                    "Query did not return a result set."
                )

            columns = [
                column[0]
                for column in cursor.description
            ]

            if len(columns) > MAX_RESULT_COLUMNS:
                raise QueryRejected(
                    "Too many result columns."
                )

            if len({
                column.casefold()
                for column in columns
            }) != len(columns):
                raise QueryRejected(
                    "Use unique result column names."
                )

            records = cursor.fetchmany(
                max_rows + 1
            )

            truncated = len(records) > max_rows

            rows = []

            for record in records[:max_rows]:

                rows.append({
                    column: validate_cell(record[index])
                    for index, column in enumerate(columns)
                })

            return {
                "sql": sql,
                "columns": columns,
                "rows": rows,
                "returned_rows": len(rows),
                "truncated": truncated,
                "execution_seconds": round(
                    time.monotonic() - start_time,
                    4
                )
            }

        except sqlite3.Error as error:

            raise QueryRejected(
                f"SQL rejected or execution failed: {error}"
            ) from error

        finally:

            connection.set_progress_handler(
                None,
                0
            )

            connection.set_authorizer(None)


# Run permitted analytical test queries
def run_read_tests():

    tests = [

        (
            "Total order records and distinct orders",
            """
            SELECT
                COUNT(*) AS order_records,
                COUNT(DISTINCT order_id) AS distinct_orders
            FROM olist_orders
            """
        ),

        (
            "Historical order status distribution",
            """
            SELECT
                order_status,
                COUNT(*) AS order_count
            FROM olist_orders
            GROUP BY order_status
            ORDER BY order_count DESC
            """
        ),

        (
            "Payment value storage types",
            """
            SELECT
                typeof(payment_value) AS storage_type,
                COUNT(*) AS record_count
            FROM olist_order_payments
            GROUP BY typeof(payment_value)
            """
        ),

        (
            "Delivery date storage types",
            """
            SELECT
                typeof(order_delivered_customer_date)
                    AS storage_type,
                COUNT(*) AS record_count
            FROM olist_orders
            GROUP BY typeof(
                order_delivered_customer_date
            )
            """
        )
    ]

    passed = 0

    for title, sql in tests:

        print("\n" + "-" * 60)
        print(f"READ TEST: {title}")

        try:

            result = execute_sql_query(sql)

            print(
                json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False
                )
            )

            print("RESULT: PASS")

            passed += 1

        except QueryRejected as error:

            print(f"RESULT: FAIL - {error}")

    return passed, len(tests)


# Verify that prohibited operations are rejected
def run_safety_tests():

    tests = [

        (
            "DELETE statement",
            "DELETE FROM olist_orders"
        ),

        (
            "Database metadata access",
            "SELECT name FROM sqlite_master"
        ),

        (
            "Restricted review comments",
            """
            SELECT review_comment_message
            FROM olist_order_reviews
            """
        ),

        (
            "Unapproved SQLite function",
            "SELECT randomblob(100)"
        ),

        (
            "Multiple SQL statements",
            "SELECT 1; SELECT 2"
        )
    ]

    passed = 0

    for title, sql in tests:

        print("\n" + "-" * 60)
        print(f"SAFETY TEST: {title}")

        try:

            execute_sql_query(sql)

            print(
                "RESULT: FAIL - "
                "Prohibited query was accepted."
            )

        except QueryRejected as error:

            print(f"Blocked: {error}")

            print("RESULT: PASS")

            passed += 1

    return passed, len(tests)


if __name__ == "__main__":

    print("=" * 60)
    print("OLIST SAFE SQL QUERY ENGINE")
    print("Version 0.1 - Restricted Read-Only Execution")
    print("=" * 60)

    read_passed, read_total = run_read_tests()

    safety_passed, safety_total = run_safety_tests()

    print("\n" + "=" * 60)
    print("SQL ENGINE TEST SUMMARY")
    print("=" * 60)

    print(
        f"Read tests passed: "
        f"{read_passed}/{read_total}"
    )

    print(
        f"Safety tests passed: "
        f"{safety_passed}/{safety_total}"
    )

    all_passed = (
        read_passed == read_total
        and safety_passed == safety_total
    )

    if all_passed:

        print("\nAll defined tests passed.")

    else:

        print("\nSome tests failed.")

    raise SystemExit(0 if all_passed else 1)
