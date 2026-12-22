"""Import MFA's interval CSVs as SQLite staging tables without a CLI dependency."""
from contextlib import closing
import csv
import sqlite3


def import_intervals(db, words, phones):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("BEGIN")
        for table, path in (("word_interval_temp", words), ("phone_interval_temp", phones)):
            if path is None:
                continue
            with path.open(encoding="utf8", newline="") as stream:
                rows = csv.reader(stream)
                header = next(rows)
                # sqlite3 .import creates TEXT columns from the first row.
                columns = ", ".join('"' + name.replace('"', '""') + '" TEXT' for name in header)
                conn.execute(f"CREATE TABLE {table} ({columns})")
                params = ",".join("?" for _ in header)
                conn.executemany(f"INSERT INTO {table} VALUES ({params})", rows)


def check_call(args):
    """Handle only MFA 3.4.4's two sqlite3 .import commands."""
    from pathlib import Path
    import re

    if len(args) == 5 and args[0] == "sqlite3" and args[2:4] == ["--cmd", ".mode csv"]:
        match = re.fullmatch(r'\.import "(.+)" (word|phone)_interval_temp', args[4])
        if match:
            path = Path(match[1])
            if match[2] == "word":
                import_intervals(args[1], path, None)
            else:
                import_intervals(args[1], None, path)
            return 0
    raise RuntimeError("Unexpected MFA SQLite import command")
