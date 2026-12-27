import sqlite3

from pathlib import Path
from contextlib import contextmanager, closing


DATABASE_PATH = (
    Path.home().resolve()
    / "AI Portfolio"
    / "02_Datasets"
    / "Olist_BI2_Reference"
    / "01_Data"
    / "Olist_BI2_Database.db"
)


# Validate the approved database location
def check_database_safety():

    resolved_path = DATABASE_PATH.resolve(strict=True)

    if resolved_path != DATABASE_PATH:
        raise RuntimeError(
            "Database safety check failed: "
            "unexpected resolved path."
        )

    if not resolved_path.is_file():
        raise FileNotFoundError(
            "Reference database not found."
        )

    return resolved_path


# Open the reference database in read-only mode
@contextmanager
def open_read_only_database():

    database_path = check_database_safety()

    database_uri = (
        database_path.as_uri() + "?mode=ro"
    )

    with closing(
        sqlite3.connect(
            database_uri,
            uri=True,
            timeout=5
        )
    ) as connection:

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA query_only = ON"
        )

        connection.execute(
            "PRAGMA trusted_schema = OFF"
        )

        yield connection


# Retrieve database structure without reading business records
def get_database_schema():

    schema = []

    with open_read_only_database() as connection:

        objects = connection.execute(
            """
            SELECT name, type
            FROM pragma_table_list
            WHERE schema = 'main'
              AND type IN ('table', 'view')
            ORDER BY type, name
            """
        ).fetchall()

        for database_object in objects:

            table_name = database_object["name"]

            if table_name.lower().startswith("sqlite_"):
                continue

            columns = connection.execute(
                """
                SELECT
                    name,
                    type,
                    "notnull",
                    pk,
                    hidden
                FROM pragma_table_xinfo(?, ?)
                ORDER BY cid
                """,
                (table_name, "main")
            ).fetchall()

            foreign_keys = connection.execute(
                """
                SELECT
                    id,
                    seq,
                    "table" AS target_table,
                    "from" AS source_column,
                    "to" AS target_column
                FROM pragma_foreign_key_list(?, ?)
                ORDER BY id, seq
                """,
                (table_name, "main")
            ).fetchall()

            schema.append({
                "name": table_name,
                "type": database_object["type"],
                "columns": [
                    dict(column)
                    for column in columns
                ],
                "foreign_keys": [
                    dict(key)
                    for key in foreign_keys
                ]
            })

    return schema


# Display database metadata
def display_database_schema(schema):

    print(f"\nDatabase objects found: {len(schema)}")

    for number, item in enumerate(schema, start=1):

        print("\n" + "-" * 60)

        print(
            f"{number}. "
            f"{item['type'].upper()}: "
            f"{item['name']}"
        )

        print(f"Columns: {len(item['columns'])}")

        for column in item["columns"]:

            properties = []

            if column["pk"]:
                properties.append(
                    f"PRIMARY KEY POSITION {column['pk']}"
                )

            if column["notnull"]:
                properties.append("NOT NULL")

            if column["hidden"]:
                properties.append(
                    f"HIDDEN/GENERATED {column['hidden']}"
                )

            description = (
                f"  - {column['name']}: "
                f"{column['type'] or 'UNSPECIFIED'}"
            )

            if properties:
                description += (
                    " [" + ", ".join(properties) + "]"
                )

            print(description)

        print("\nDeclared foreign keys:")

        if item["foreign_keys"]:

            for key in item["foreign_keys"]:

                print(
                    f"  - {key['source_column']} "
                    f"-> {key['target_table']}."
                    f"{key['target_column']}"
                )

        else:

            print("  None declared")


# Run standalone schema inspection
def main():

    print("=" * 60)
    print("OLIST DATABASE SCHEMA INSPECTOR")
    print("Version 0.1 - Read-Only Schema Discovery")
    print("=" * 60)

    try:

        database_path = check_database_safety()

        print(f"Database: {database_path.name}")

        print(
            f"Size: "
            f"{database_path.stat().st_size / 1_000_000:.2f} MB"
        )

        print(
            f"SQLite version: {sqlite3.sqlite_version}"
        )

        print("Database safety check passed.")
        print("Access mode: READ ONLY")

        schema = get_database_schema()

        display_database_schema(schema)

        print("\n" + "=" * 60)
        print("Schema inspection completed.")
        print("No business records retrieved.")
        print("=" * 60)

    except (OSError, sqlite3.Error, RuntimeError) as error:

        print(f"\nApplication error: {error}")

        raise SystemExit(1)


if __name__ == "__main__":

    main()
