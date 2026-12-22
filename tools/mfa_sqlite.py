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
