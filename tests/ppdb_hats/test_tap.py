import re

import numpy as np
import pyarrow.parquet as pq
import pytest
from astropy.table import MaskedColumn, Table

from ppdb_hats.landing import TABLES, TIME_COLUMNS, Manifest, complete_labels, read_manifest, write_manifest
from ppdb_hats.tap import count_new, main, pull, to_arrow, watermarks, write_table


class FakeResult:
    """What pyvo's query methods return: something with ``to_table()``."""

    def __init__(self, table):
        self.table = table

    def to_table(self):
        """The result rows."""
        return self.table


class FakeService:
    """A stand-in for pyvo's TAPService that serves rows from in-memory astropy tables.

    It answers the three kinds of query the adapter sends: the column list,
    the rows at or after a watermark, and a count of them.
    """

    def __init__(self, tables, hardlimit=None):
        self.tables = tables
        self.hardlimit = hardlimit

    def run_sync(self, query):
        """Answer a column-list query."""
        table = re.search(r"table_name = 'ppdb\.(\w+)'", query).group(1)
        return FakeResult(Table({"column_name": self.tables[table].colnames}))

    def run_async(self, query, maxrec=None):
        """Answer a rows-since or count-since query, cut off at ``maxrec`` like the service."""
        table, col, watermark = re.search(r"FROM ppdb\.(\w+) WHERE (\w+) >= (\S+)", query).groups()
        rows = self.tables[table]
        rows = rows[np.asarray(rows[col]) >= float(watermark)]
        if query.startswith("SELECT COUNT(*)"):
            return FakeResult(Table({"n": [len(rows)]}))
        return FakeResult(rows[:maxrec] if maxrec else rows)


def ppdb_tables():
    """Three tiny PPDB tables, with times 1.0, 2.0, 3.0 and a masked flux in DiaSource."""
    id_cols = {"DiaObject": "diaObjectId", "DiaSource": "diaSourceId", "DiaForcedSource": "diaForcedSourceId"}
    tables = {}
    for table in TABLES:
        tables[table] = Table({id_cols[table]: [1, 2, 3], TIME_COLUMNS[table]: [1.0, 2.0, 3.0]})
    tables["DiaSource"]["psfFlux"] = MaskedColumn([10.0, 0.0, 30.0], mask=[False, True, False])
    return tables


ALL_FROM_START = dict.fromkeys(TABLES, 0.0)


def test_to_arrow_turns_masks_into_nulls():
    """Masked values become nulls, not astropy's fill values; unmasked columns have no nulls."""
    rows = to_arrow(ppdb_tables()["DiaSource"])
    assert rows["psfFlux"].to_pylist() == [10.0, None, 30.0]
    assert rows["diaSourceId"].null_count == 0
    assert "psfFlux.mask" not in rows.column_names


def test_first_pull_needs_since(tmp_path):
    """With no previous label there's no watermark, so the pull refuses and writes nothing."""
    with pytest.raises(ValueError, match="pass since="):
        pull(FakeService(ppdb_tables()), tmp_path / "landing")
    assert not (tmp_path / "landing").exists()


def test_pull_writes_label(tmp_path):
    """A pull writes each table's rows, nulls intact, and a manifest with counts and time ranges."""
    landing = tmp_path / "landing"
    manifest = pull(FakeService(ppdb_tables()), landing, since=ALL_FROM_START, label="L1")

    assert complete_labels(landing) == ["L1"]
    assert read_manifest(landing / "L1") == manifest
    assert manifest.row_counts == dict.fromkeys(TABLES, 3)
    assert manifest.time_range == dict.fromkeys(TABLES, (1.0, 3.0))
    sources = pq.read_table(landing / "L1" / "DiaSource" / "part-000000.parquet")
    assert sources["psfFlux"].to_pylist() == [10.0, None, 30.0]


def test_next_pull_starts_at_previous_watermark(tmp_path):
    """The next pull starts where the last label's time range ended (>=, so the last row repeats)."""
    landing = tmp_path / "landing"
    svc = FakeService(ppdb_tables())
    pull(svc, landing, since=ALL_FROM_START, label="L1")
    manifest = pull(svc, landing, label="L2")
    assert manifest.row_counts == dict.fromkeys(TABLES, 1)
    assert manifest.time_range == dict.fromkeys(TABLES, (3.0, 3.0))


def test_watermark_skips_labels_without_rows(tmp_path):
    """A label with no rows for a table doesn't reset that table's watermark."""
    landing = tmp_path / "landing"
    for label, ranges in [
        ("L1", dict.fromkeys(TABLES, (1.0, 5.0))),
        ("L2", {"DiaObject": (5.0, 7.0), "DiaSource": None, "DiaForcedSource": None}),
    ]:
        (landing / label).mkdir(parents=True)
        counts = {table: 0 if r is None else 1 for table, r in ranges.items()}
        write_manifest(
            landing / label, Manifest(label=label, schema_version="x", row_counts=counts, time_range=ranges)
        )
    (landing / "L3").mkdir()  # incomplete: no manifest, so ignored
    assert watermarks(landing) == {"DiaObject": 7.0, "DiaSource": 5.0, "DiaForcedSource": 5.0}


def test_since_overrides_watermark(tmp_path):
    """since replaces one table's watermark and leaves the others alone."""
    landing = tmp_path / "landing"
    svc = FakeService(ppdb_tables())
    pull(svc, landing, since=ALL_FROM_START, label="L1")
    manifest = pull(svc, landing, since={"DiaSource": 2.0}, label="L2")
    assert manifest.row_counts == {"DiaObject": 1, "DiaSource": 2, "DiaForcedSource": 1}


def test_empty_table_writes_no_files(tmp_path):
    """A table with no new rows gets no directory, a 0 count and no time range."""
    landing = tmp_path / "landing"
    manifest = pull(
        FakeService(ppdb_tables()), landing, since=ALL_FROM_START | {"DiaObject": 9.0}, label="L1"
    )
    assert manifest.row_counts["DiaObject"] == 0
    assert manifest.time_range["DiaObject"] is None
    assert not (landing / "L1" / "DiaObject").exists()


def test_row_limit_fails_loudly(tmp_path):
    """A result cut off at the service's row limit raises rather than silently losing rows."""
    with pytest.raises(RuntimeError, match="row limit"):
        pull(FakeService(ppdb_tables(), hardlimit=2), tmp_path / "landing", since=ALL_FROM_START, label="L1")
    assert complete_labels(tmp_path / "landing") == []


def test_write_table_splits_into_parts(tmp_path):
    """Big pulls are split into numbered part files that read back as the whole table."""
    rows = to_arrow(ppdb_tables()["DiaObject"])
    write_table(rows, tmp_path / "DiaObject", rows_per_file=2)
    files = sorted((tmp_path / "DiaObject").iterdir())
    assert [f.name for f in files] == ["part-000000.parquet", "part-000001.parquet"]
    assert pq.read_table(files).num_rows == 3


def test_count_new_writes_nothing(tmp_path):
    """--check counts the rows a pull would fetch and writes nothing."""
    landing = tmp_path / "landing"
    assert count_new(FakeService(ppdb_tables()), landing, since=ALL_FROM_START) == dict.fromkeys(TABLES, 3)
    assert not landing.exists()


def test_main_parses_since(tmp_path, monkeypatch):
    """The command line passes --since through, and rejects unknown tables."""
    monkeypatch.setattr("ppdb_hats.tap.make_service", lambda: FakeService(ppdb_tables()))
    main(["--landing-dir", str(tmp_path), *(f"--since={t}=2.0" for t in TABLES)])
    (label,) = complete_labels(tmp_path)
    assert read_manifest(tmp_path / label).row_counts == dict.fromkeys(TABLES, 2)
    with pytest.raises(SystemExit):
        main(["--landing-dir", str(tmp_path), "--since", "DiaSources=2.0"])
