from __future__ import annotations

from typing import Any

import pyodbc
from fastmcp import FastMCP

_SQL_DRIVERS = [d for d in pyodbc.drivers() if "SQL Server" in d]
if not _SQL_DRIVERS:
    raise RuntimeError(f"No SQL Server ODBC driver found. Installed drivers: {pyodbc.drivers()}")
_DRIVER = _SQL_DRIVERS[-1]  # prefer the highest version available

CONN_STR = (
    f"DRIVER={{{_DRIVER}}};"
    "SERVER=localhost\\MSSQLSERVER01;"
    "DATABASE=CoopnamaDB;"
    "Trusted_Connection=yes;"
)

mcp = FastMCP("sql-coopnama")


def _get_conn() -> pyodbc.Connection:
    return pyodbc.connect(CONN_STR)


@mcp.tool
def list_tables() -> list[str]:
    """Return all user table names in CoopnamaDB."""
    with _get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
            "WHERE TABLE_TYPE = 'BASE TABLE' ORDER BY TABLE_NAME"
        )
        return [row[0] for row in cursor.fetchall()]


@mcp.tool
def describe_table(table_name: str) -> list[dict[str, str]]:
    """Return column names and data types for the given table."""
    with _get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COLUMN_NAME, DATA_TYPE "
            "FROM INFORMATION_SCHEMA.COLUMNS "
            "WHERE TABLE_NAME = ? "
            "ORDER BY ORDINAL_POSITION",
            table_name,
        )
        return [{"column": row[0], "type": row[1]} for row in cursor.fetchall()]


@mcp.tool
def run_query(query: str) -> list[dict[str, Any]]:
    """Execute a read-only SELECT query and return results as a list of row dicts.

    Only SELECT statements are allowed; anything else raises an error.
    """
    stripped = query.strip().upper()
    if not stripped.startswith("SELECT"):
        raise ValueError("Only SELECT queries are permitted.")
    with _get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(query)
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]


if __name__ == "__main__":
    mcp.run()
