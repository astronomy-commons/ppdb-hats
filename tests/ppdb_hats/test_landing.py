from datetime import UTC, datetime

import numpy as np
import pytest

from ppdb_hats.landing import (
    MANIFEST,
    Manifest,
    complete_labels,
    new_label,
    read_manifest,
    table_files,
    write_manifest,
)


def make_manifest(label="20261209T162600Z", **kwargs):
    """A manifest with rows in DiaObject and DiaSource and none in DiaForcedSource."""
    fields = {
        "label": label,
        "schema_version": "9.0.0",
        "row_counts": {"DiaObject": 2, "DiaSource": 5, "DiaForcedSource": 0},
        "time_range": {
            "DiaObject": (61010.0, 61011.5),
            "DiaSource": (61010.25, 61011.5),
            "DiaForcedSource": None,
        },
    }
    return Manifest(**(fields | kwargs))


def test_new_label_is_utc_timestamp():
    """Labels are the UTC start time, so they sort in time order."""
    assert new_label(datetime(2026, 12, 9, 16, 26, 0, tzinfo=UTC)) == "20261209T162600Z"


def test_manifest_round_trips(tmp_path):
    """A manifest written to a label directory reads back the same, ranges included."""
    label_dir = tmp_path / "20261209T162600Z"
    label_dir.mkdir()
    write_manifest(label_dir, make_manifest())
    assert read_manifest(label_dir) == make_manifest()
    assert [p.name for p in label_dir.iterdir()] == [MANIFEST]  # no temp file left


def test_manifest_accepts_numpy_counts():
    """Counts from pyarrow or numpy become plain ints, so the manifest can be written."""
    counts = {"DiaObject": np.int64(2), "DiaSource": np.int64(5), "DiaForcedSource": np.int64(0)}
    manifest = make_manifest(row_counts=counts)
    assert Manifest.from_json(manifest.to_json()) == make_manifest()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"row_counts": {"DiaObject": 2, "DiaSource": 5}}, "row_counts must list"),
        ({"time_range": {"DiaObject": (1.0, 2.0), "DiaSource": (1.0, 2.0)}}, "time_range must list"),
        (
            {"time_range": {"DiaObject": None, "DiaSource": (1.0, 2.0), "DiaForcedSource": None}},
            "DiaObject: time_range must be None exactly",
        ),
        (
            {"time_range": {"DiaObject": (2.0, 1.0), "DiaSource": (1.0, 2.0), "DiaForcedSource": None}},
            "starts after it ends",
        ),
    ],
)
def test_manifest_rejects_inconsistent_fields(kwargs, match):
    """Missing tables, ranges without rows (or rows without ranges) and backwards ranges fail."""
    with pytest.raises(ValueError, match=match):
        make_manifest(**kwargs)


def test_write_manifest_checks_label(tmp_path):
    """The manifest's label must be its directory's name."""
    label_dir = tmp_path / "20261210T000000Z"
    label_dir.mkdir()
    with pytest.raises(ValueError, match="doesn't match"):
        write_manifest(label_dir, make_manifest())


def test_complete_labels_skips_labels_without_manifest(tmp_path):
    """Only labels with a manifest count, oldest first; a missing landing dir has none."""
    assert complete_labels(tmp_path / "landing") == []
    for label in ["20261209T000000Z", "20261208T000000Z", "20261210T000000Z"]:
        (tmp_path / "landing" / label / "DiaObject").mkdir(parents=True)
    for label in ["20261209T000000Z", "20261208T000000Z"]:
        write_manifest(tmp_path / "landing" / label, make_manifest(label))
    assert complete_labels(tmp_path / "landing") == ["20261208T000000Z", "20261209T000000Z"]


def test_table_files(tmp_path):
    """A table's parquet files come back sorted; a table with no directory has none."""
    (tmp_path / "DiaSource").mkdir()
    for name in ["b.parquet", "a.parquet", "notes.txt"]:
        (tmp_path / "DiaSource" / name).touch()
    assert [p.name for p in table_files(tmp_path, "DiaSource")] == ["a.parquet", "b.parquet"]
    assert table_files(tmp_path, "DiaForcedSource") == []
    with pytest.raises(ValueError, match="unknown table"):
        table_files(tmp_path, "DiaSources")
