"""Shared SQLite primitives for the small per-profile / board stores.

``open_db`` (from ``sqlite_support``) is the one connect + PRAGMA stack; ``transaction`` is the one
commit-and-ALWAYS-close shape. Every hand-rolled ``_connect``/``_transaction`` pair used to re-carry
the #69567 fix (a ``with conn:`` only commits — it never closes, so each call leaked a connection
and its WAL/SHM fds until GC, exhausting ``RLIMIT_NOFILE`` on long-running gateways) and at least
one copy missed it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
import sqlite3

from sqlite_support import add_column_if_missing, open_db

__all__ = ["add_column_if_missing", "open_db", "transaction", "write_txn"]


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error, and ALWAYS close ``conn`` (see the module docstring)."""
    try:
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        with conn:
            yield conn
    finally:
        conn.close()


DEFAULT_SQLITE_IN_CHUNK_SIZE = 500


def chunked_sqlite_params(
    values: Sequence[str], size: int = DEFAULT_SQLITE_IN_CHUNK_SIZE
) -> Iterator[Sequence[str]]:
    """Yield SQLite-host-parameter-safe chunks for large ``IN`` lists."""
    for i in range(0, len(values), size):
        yield values[i : i + size]


@contextlib.contextmanager
def write_txn(conn: sqlite3.Connection):
    """An IMMEDIATE write transaction on a long-lived connection (stays open). The explicit ROLLBACK is
    guarded so a SQLite auto-rollback (no transaction left under EIO / contention / corruption) cannot
    shadow the original error."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        raise
    else:
        conn.execute("COMMIT")
