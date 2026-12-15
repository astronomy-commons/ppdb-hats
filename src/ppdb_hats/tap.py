"""TAP input adapter: pull new PPDB rows from the TAP service into a landing label.

Each pull writes one new label (see :mod:`ppdb_hats.landing`) holding the rows
PPDB wrote since the previous label. "New" means, per table::

    DiaObject        validityStartMjdTai  >= watermark  (new AND updated objects;
                                                         PPDB keeps one row per object)
    DiaSource        timeProcessedMjdTai  >= watermark
    DiaForcedSource  timeProcessedMjdTai  >= watermark

The watermark is the end of the table's ``time_range`` in the newest label
that has rows for it. ``since`` replaces it by hand, e.g. for the first label
or to re-pull rows PPDB loaded late, stamped before the watermark.

Usage (``RSP_TOKEN`` set)::

    python -m ppdb_hats.tap --check                          # just count
    python -u -m ppdb_hats.tap                               # write a new label
    python -u -m ppdb_hats.tap --since DiaSource=61381       # re-pull from an MJD

Not seen by a pull: changes to existing source rows that don't bump
``timeProcessedMjdTai`` (e.g. ``timeWithdrawnMjdTai`` set later), and rows
deleted from PPDB.

Adapted from ``ppdb_update.py`` and ``ppdb_dump.py`` in the ``~/ppdb-tap`` stopgap.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyvo
import requests

from ppdb_hats.config import PathConfig
from ppdb_hats.landing import (
    TABLES,
    TIME_COLUMNS,
    Manifest,
    complete_labels,
    new_label,
    read_manifest,
    write_manifest,
)

logger = logging.getLogger(__name__)

TAP_URL = "https://data-int.lsst.cloud/api/ppdbtap"
"""The data-int PPDB TAP service."""

SCHEMA = "ppdb"
"""ADQL schema holding the PPDB tables."""

SCHEMA_VERSION = "unknown"
"""Written to every manifest: TAP doesn't expose a schema version. See #17."""

ROWS_PER_FILE = 5_000_000
"""Most rows per parquet file. Bigger pulls are split into numbered ``part-<NNNNNN>.parquet`` files."""


def make_service(url: str = TAP_URL) -> pyvo.dal.TAPService:
    """Connect to the TAP service with the bearer token in ``RSP_TOKEN``."""
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {os.environ['RSP_TOKEN']}"
    return pyvo.dal.TAPService(url, session=session)


def column_list(svc, table: str) -> list[str]:
    """The table's columns from ``TAP_SCHEMA``, so queries never use ``SELECT *``.

    The tables are very wide, and ``SELECT *`` has failed on hidden columns before.

    Raises
    ------
    ValueError
        If the service lists no columns for the table.
    """
    q = f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = '{SCHEMA}.{table}'"
    cols = [str(c) for c in svc.run_sync(q).to_table()["column_name"]]
    if not cols:
        raise ValueError(f"no columns found for {SCHEMA}.{table}")
    return cols


def to_arrow(table) -> pa.Table:
    """Convert an astropy table to pyarrow, with masked values as real nulls.

    astropy marks missing values with a mask and puts a fill value (0, False,
    NaN) in the data. Writing it with astropy would store the mask as an extra
    ``<col>.mask`` column that plain parquet readers ignore.
    """
    cols = {}
    for name in table.colnames:
        col = table[name]
        mask = np.ma.getmaskarray(col) if hasattr(col, "mask") else None
        cols[name] = pa.array(np.asarray(col), mask=mask if mask is not None and mask.any() else None)
    return pa.table(cols)


def watermarks(landing_dir) -> dict[str, float | None]:
    """Per table, where the next pull starts: the end of the newest ``time_range`` for it.

    Labels with no rows for a table are passed over, so a quiet night doesn't
    reset its watermark. A table that no label has rows for gets None.
    """
    result = dict.fromkeys(TABLES)
    for label in reversed(complete_labels(landing_dir)):
        manifest = read_manifest(Path(landing_dir) / label)
        for table, time_range in manifest.time_range.items():
            if result[table] is None and time_range is not None:
                result[table] = time_range[1]
        if all(v is not None for v in result.values()):
            break
    return result


def new_rows_query(table: str, cols: list[str], watermark: float) -> str:
    """ADQL for the table's rows at or after the watermark."""
    return f"SELECT {', '.join(cols)} FROM {SCHEMA}.{table} WHERE {TIME_COLUMNS[table]} >= {watermark!r}"


def fetch(svc, table: str, watermark: float) -> pa.Table:
    """Pull the table's rows at or after the watermark.

    Raises
    ------
    RuntimeError
        If the result hit the service's row limit, so rows may be missing.
    """
    hardlimit = getattr(svc, "hardlimit", None)
    t0 = time.time()
    result = svc.run_async(new_rows_query(table, column_list(svc, table), watermark), maxrec=hardlimit)
    result = result.to_table()
    if hardlimit and len(result) >= hardlimit:
        raise RuntimeError(f"{table}: hit the service's row limit of {hardlimit}; rows may be missing")
    logger.info("%s: fetched %d rows in %.0fs", table, len(result), time.time() - t0)
    return to_arrow(result)


def time_range(rows: pa.Table, table: str) -> tuple[float, float] | None:
    """First and last :data:`~ppdb_hats.landing.TIME_COLUMNS` value in the rows, or None if there are none.

    Raises
    ------
    ValueError
        If there are rows but none has a time, so the next watermark can't be set.
    """
    if len(rows) == 0:
        return None
    bounds = pc.min_max(rows[TIME_COLUMNS[table]])
    if not bounds["min"].is_valid:
        raise ValueError(f"{table}: {len(rows)} rows but no {TIME_COLUMNS[table]} values")
    return bounds["min"].as_py(), bounds["max"].as_py()


def write_table(rows: pa.Table, table_dir: Path, rows_per_file: int = ROWS_PER_FILE):
    """Write the rows as ``part-<NNNNNN>.parquet`` files of at most ``rows_per_file`` rows.

    Writes nothing for an empty table.
    """
    if len(rows) == 0:
        return
    table_dir.mkdir(parents=True)
    for part, offset in enumerate(range(0, len(rows), rows_per_file)):
        pq.write_table(rows.slice(offset, rows_per_file), table_dir / f"part-{part:06d}.parquet")


def pull(svc, landing_dir, since: dict[str, float] | None = None, label: str | None = None) -> Manifest:
    """Pull every table's new rows into a new landing label.

    Parameters
    ----------
    svc : pyvo.dal.TAPService
        The TAP service, e.g. from :func:`make_service`.
    landing_dir : str or path-like
        The landing directory.
    since : dict[str, float] or None
        Watermarks (MJD) to use instead of the previous labels', per table.
        Required for any table no label has rows for yet.
    label : str or None
        Label to write, instead of one made from the current time.

    Returns
    -------
    Manifest
        The new label's manifest.

    Raises
    ------
    ValueError
        If a table has no watermark: no label has rows for it and ``since`` doesn't give one.
    FileExistsError
        If the label already exists.
    """
    landing_dir = Path(landing_dir)
    starts = watermarks(landing_dir) | (since or {})
    missing = [table for table, wm in starts.items() if wm is None]
    if missing:
        raise ValueError(f"no previous label has rows for {missing}; pass since= for them")

    label = label or new_label()
    label_dir = landing_dir / label
    label_dir.mkdir(parents=True)
    row_counts, time_ranges = {}, {}
    for table in TABLES:
        logger.info("%s: %s >= %r", table, TIME_COLUMNS[table], starts[table])
        rows = fetch(svc, table, starts[table])
        write_table(rows, label_dir / table)
        row_counts[table] = len(rows)
        time_ranges[table] = time_range(rows, table)

    manifest = Manifest(
        label=label, schema_version=SCHEMA_VERSION, row_counts=row_counts, time_range=time_ranges
    )
    write_manifest(label_dir, manifest)
    return manifest


def count_new(svc, landing_dir, since: dict[str, float] | None = None) -> dict[str, int]:
    """Count each table's rows a :func:`pull` would fetch now, without writing anything."""
    starts = watermarks(landing_dir) | (since or {})
    counts = {}
    for table in TABLES:
        if starts[table] is None:
            raise ValueError(f"no previous label has rows for {table}; pass since= for it")
        q = f"SELECT COUNT(*) AS n FROM {SCHEMA}.{table} WHERE {TIME_COLUMNS[table]} >= {starts[table]!r}"
        counts[table] = int(svc.run_async(q).to_table()["n"][0])
    return counts


def _parse_since(items, parser) -> dict[str, float]:
    since = {}
    for item in items:
        table, _, mjd = item.partition("=")
        if table not in TABLES or not mjd:
            parser.error(f"--since wants TABLE=MJD with TABLE in {TABLES}, got {item!r}")
        since[table] = float(mjd)
    return since


def main(argv=None):
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--landing-dir", type=Path, default=PathConfig().landing_dir, help="landing directory"
    )
    parser.add_argument("--check", action="store_true", help="only count new rows; write nothing")
    parser.add_argument(
        "--since",
        action="append",
        default=[],
        metavar="TABLE=MJD",
        help="start TABLE's pull at MJD instead of the previous label's watermark (repeatable)",
    )
    args = parser.parse_args(argv)
    since = _parse_since(args.since, parser)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    svc = make_service()
    if args.check:
        for table, n in count_new(svc, args.landing_dir, since).items():
            print(f"{table:16s} {n:>11,} rows to pull")
        return
    manifest = pull(svc, args.landing_dir, since)
    print(f"Wrote {args.landing_dir / manifest.label}:")
    for table, n in manifest.row_counts.items():
        print(f"  {table:16s} {n:>11,} rows")


if __name__ == "__main__":
    main()
