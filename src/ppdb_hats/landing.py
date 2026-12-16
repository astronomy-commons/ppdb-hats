"""The landing format: the contract between input adapters and the daily run.

Every input adapter (TAP now, direct PPDB dumps later) writes new rows into
``ppdb_v2/landing/`` in this layout, and the daily run reads only this layout::

    landing/
    └── <label>/
        ├── DiaObject/*.parquet
        ├── DiaSource/*.parquet
        ├── DiaForcedSource/*.parquet
        └── manifest.json

- A **label** is one batch of new rows, named by the UTC time when the adapter
  started it (see :func:`new_label`), so labels sort in the order they were
  pulled. The daily run ingests them in that order, so a later label's copy
  of a row wins over an earlier one's (PPDB rewrites a DiaObject whenever it
  gets new sources).
- Each table directory holds only rows that are new or changed since the
  previous label, in any number of parquet files with any names. A table with
  no new rows may have no directory.
- Missing values are parquet nulls and never fill values (e.g. no astropy
  ``<col>.mask`` columns).
- ``manifest.json`` (see :class:`Manifest`) is written last, atomically. A
  label without one is still being written, or its adapter failed, and the
  daily run ignores it.

Labels are never changed after their manifest is written. A correction is a
new label.
"""

import json
import operator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from ppdb_hats.state import new_run_id, write_atomic

TABLES = ("DiaObject", "DiaSource", "DiaForcedSource")
"""PPDB tables a label holds, as named in PPDB and in the label's directories."""

MANIFEST = "manifest.json"
"""File name of a label's manifest."""

TIME_COLUMNS = {
    "DiaObject": "validityStartMjdTai",
    "DiaSource": "timeProcessedMjdTai",
    "DiaForcedSource": "timeProcessedMjdTai",
}
"""Per table, the column :attr:`Manifest.time_range` covers: when PPDB wrote the row (MJD, TAI)."""

ID_COLUMNS = {
    "DiaObject": "diaObjectId",
    "DiaSource": "diaSourceId",
    "DiaForcedSource": "diaForcedSourceId",
}
"""Per table, the column identifying a row. With :data:`TIME_COLUMNS` it identifies one version of it."""


@dataclass
class Manifest:
    """What a label holds, as written to its ``manifest.json``."""

    label: str
    """The label, same as its directory name."""
    schema_version: str
    """PPDB schema version the rows follow."""
    row_counts: dict[str, int]
    """Number of rows per table. Every table in :data:`TABLES` is listed, with 0 if it has none."""
    time_range: dict[str, tuple[float, float] | None]
    """Per table, the first and last :data:`TIME_COLUMNS` value covered (inclusive),
    or None if the table has no rows. Every table in :data:`TABLES` is listed."""

    def __post_init__(self):
        for name in ("row_counts", "time_range"):
            if set(getattr(self, name)) != set(TABLES):
                raise ValueError(f"{name} must list exactly {TABLES}, got {sorted(getattr(self, name))}")
        # Counts often come from pyarrow or pandas as numpy ints, which json can't write.
        self.row_counts = {table: operator.index(n) for table, n in self.row_counts.items()}
        # JSON has no tuples, so ranges read back as lists.
        self.time_range = {
            table: None if r is None else (float(r[0]), float(r[1])) for table, r in self.time_range.items()
        }
        for table, r in self.time_range.items():
            if (r is None) != (self.row_counts[table] == 0):
                raise ValueError(f"{table}: time_range must be None exactly when there are no rows")
            if r is not None and r[0] > r[1]:
                raise ValueError(f"{table}: time_range starts after it ends: {r}")

    def to_json(self) -> str:
        """Serialize as indented JSON."""
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Manifest":
        """Parse text written by :meth:`to_json`."""
        return cls(**json.loads(text))


def new_label(now: datetime | None = None) -> str:
    """Make a label from the current UTC time, e.g. ``"20261209T162600Z"``.

    Parameters
    ----------
    now : datetime or None
        Time to use instead of the current time. Must be timezone-aware.

    Returns
    -------
    str
        The label. It has the same form as a run ID, so labels sort in time order.
    """
    return new_run_id(now)


def write_manifest(label_dir, manifest: Manifest):
    """Write a label's manifest, which marks the label complete.

    Call this only after every parquet file of the label is written.

    Raises
    ------
    ValueError
        If the manifest's label isn't the directory's name.
    """
    label_dir = Path(label_dir)
    if manifest.label != label_dir.name:
        raise ValueError(f"manifest label {manifest.label!r} doesn't match directory {label_dir}")
    write_atomic(label_dir / MANIFEST, manifest.to_json())


def read_manifest(label_dir) -> Manifest:
    """Read a label's manifest.

    Raises
    ------
    FileNotFoundError
        If the label has no manifest, i.e. it isn't complete.
    """
    return Manifest.from_json((Path(label_dir) / MANIFEST).read_text())


def complete_labels(landing_dir) -> list[str]:
    """Labels in the landing directory that have a manifest, oldest first."""
    landing_dir = Path(landing_dir)
    if not landing_dir.exists():
        return []
    return sorted(p.parent.name for p in landing_dir.glob(f"*/{MANIFEST}"))


def table_files(label_dir, table: str) -> list[Path]:
    """The parquet files of one table in a label, sorted by name. Empty if the table has no rows."""
    if table not in TABLES:
        raise ValueError(f"unknown table {table!r}; expected one of {TABLES}")
    return sorted((Path(label_dir) / table).glob("*.parquet"))
