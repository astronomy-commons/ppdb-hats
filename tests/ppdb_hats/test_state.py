import json
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from ppdb_hats.state import LockHeldError, PipelineState, RunRecord, new_run_id


def make_run(run_id, labels=(), skipped=None, **kwargs):
    """A RunRecord whose start time is its run ID, for readable failing-since checks."""
    return RunRecord(run_id=run_id, started=run_id, labels=list(labels), skipped=skipped or {}, **kwargs)


def make_written_run(run_id, labels=()):
    """A run that wrote files, named ``<run_id>.parquet``."""
    return make_run(run_id, labels, num_rows={"dia_source": 1})


def test_new_run_id_is_utc_timestamp():
    """Run IDs are the start time in UTC, to the second."""
    now = datetime(2026, 10, 27, 3, 15, 0, tzinfo=UTC)
    assert new_run_id(now) == "20261027T031500Z"


def test_new_run_id_date_only_is_utc_date():
    """Version IDs are the UTC date, which can differ from the local one."""
    # 11:30 pm Pacific on Nov 7 is 7:30 am on Nov 8 in UTC, so the version is named 20261108.
    now = datetime(2026, 11, 7, 23, 30, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
    assert new_run_id(now, date_only=True) == "20261108"


def test_file_name_derived_from_run_id():
    """A run's files are named by its run ID; a run that wrote nothing has no file name."""
    assert make_run("20261027T031500Z", num_rows={"dia_source": 5}).file_name == "20261027T031500Z.parquet"
    assert make_run("20261027T031500Z").file_name is None
    assert "file_name" not in make_run("r1", num_rows={"dia_source": 5}).to_json()


def test_file_name_ignores_empty_tables():
    """A run that wrote rows to any table has files; zero counts for every table means none."""
    assert make_run("r1", num_rows={"dia_object": 0, "dia_source": 3}).file_name == "r1.parquet"
    assert make_run("r1", num_rows={"dia_object": 0, "dia_source": 0}).file_name is None


def test_run_record_round_trips():
    """A record survives the JSON line it is logged as."""
    record = make_run(
        "r1",
        labels=["20261201", "20261202"],
        num_rows={"dia_object": 4, "dia_source": 9},
        skipped={"20261203": "missing manifest"},
    )
    assert RunRecord.from_json(record.to_json()) == record


def test_run_record_accepts_numpy_counts():
    """Counts from numpy (e.g. pandas len or sums) become plain ints, so the record can be written."""
    record = make_run("r1", num_rows={"dia_source": np.int64(5)})
    assert RunRecord.from_json(record.to_json()) == make_run("r1", num_rows={"dia_source": 5})


def test_run_record_rejects_float_counts():
    """A float count is a bug upstream, so it fails rather than being truncated."""
    with pytest.raises(TypeError):
        make_run("r1", num_rows={"dia_source": 4.5})


def test_empty_state(tmp_path):
    """A new state directory has no runs, no ingested labels and no flag."""
    state = PipelineState(tmp_path / "state")
    assert state.runs() == []
    assert state.ingested_labels() == set()
    assert state.schema_change() is None


def test_append_and_read_runs(tmp_path):
    """Runs come back in the order they were logged, and their labels count as ingested."""
    state = PipelineState(tmp_path)
    state.append_run(make_run("r1", labels=["a", "b"]))
    state.append_run(make_run("r2", labels=["c"]))
    assert [r.run_id for r in state.runs()] == ["r1", "r2"]
    assert state.ingested_labels() == {"a", "b", "c"}


def test_append_rejects_duplicate_run_id(tmp_path):
    """A repeated run ID would make two runs share catalog file names."""
    state = PipelineState(tmp_path)
    state.append_run(make_run("r1"))
    with pytest.raises(ValueError, match="r1"):
        state.append_run(make_run("r1"))


def test_skipped_labels_are_not_ingested(tmp_path):
    """A skipped label stays unlisted, so the next run finds it again."""
    state = PipelineState(tmp_path)
    state.append_run(make_run("r1", labels=["a"], skipped={"b": "corrupt footer"}))
    assert state.ingested_labels() == {"a"}


def write_catalog_files(collection_dir, file_name, pixels, catalog="dia_object"):
    """Create empty files where a run would have written to each pixel of one catalog
    in the collection, and return their paths."""
    paths = []
    for order, pixel in pixels:
        path = (
            collection_dir / catalog / "dataset" / f"Norder={order}" / "Dir=0" / f"Npix={pixel}" / file_name
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        paths.append(path)
    return paths


def test_append_run_leaves_no_temp_file(tmp_path):
    """The log is replaced atomically, so only the log itself is left in the state directory."""
    state = PipelineState(tmp_path)
    state.append_run(make_run("r1"))
    state.append_run(make_run("r2"))
    assert [p.name for p in tmp_path.iterdir()] == ["ingested.jsonl"]


def test_reingest_runs_deletes_files_and_log_lines(tmp_path):
    """Only the chosen runs' files and log lines go; other runs and runs that wrote nothing are fine."""
    state = PipelineState(tmp_path / "state")
    catalog = tmp_path / "catalog"
    r1_files = write_catalog_files(catalog, "r1.parquet", [(1, 10), (2, 50)])
    r2_files = write_catalog_files(catalog, "r2.parquet", [(1, 10)])
    state.append_run(make_written_run("r1", ["a"]))
    state.append_run(make_written_run("r2", ["b"]))
    state.append_run(make_run("r3", skipped={"c": "corrupt"}))

    removed = state.reingest_runs(catalog, ["r1", "r3"])

    assert [r.run_id for r in removed] == ["r1", "r3"]
    assert not any(p.exists() for p in r1_files)
    assert all(p.exists() for p in r2_files)
    assert state.ingested_labels() == {"b"}


def test_reingest_deletes_files_in_every_catalog(tmp_path):
    """A run writes to several catalogs (one per table), and all of its files go."""
    state = PipelineState(tmp_path / "state")
    collection = tmp_path / "collection"
    r1_files = write_catalog_files(collection, "r1.parquet", [(1, 10)], catalog="dia_object")
    r1_files += write_catalog_files(collection, "r1.parquet", [(2, 50)], catalog="dia_forced_source")
    state.append_run(make_written_run("r1", ["a"]))

    state.reingest_runs(collection, ["r1"])

    assert not any(p.exists() for p in r1_files)
    assert state.runs() == []


def test_reingest_refuses_merged_runs(tmp_path):
    """A run whose files are gone (e.g. merged by the aggregation) stops everything,
    so other runs listed with it keep their files and log lines too."""
    state = PipelineState(tmp_path / "state")
    catalog = tmp_path / "catalog"
    r1_files = write_catalog_files(catalog, "r1.parquet", [(1, 10)])
    state.append_run(make_written_run("r1", ["a"]))
    state.append_run(make_written_run("r2", ["b"]))

    with pytest.raises(FileNotFoundError, match="r2"):
        state.reingest_runs(catalog, ["r1", "r2"])

    assert all(p.exists() for p in r1_files)
    assert state.ingested_labels() == {"a", "b"}


def test_reingest_missing_files_ok(tmp_path):
    """With missing_files_ok, a run whose files are already gone is taken off the log,
    e.g. to finish a call that stopped after deleting them."""
    state = PipelineState(tmp_path / "state")
    state.append_run(make_written_run("r1", ["a"]))
    removed = state.reingest_runs(tmp_path / "catalog", ["r1"], missing_files_ok=True)
    assert [r.run_id for r in removed] == ["r1"]
    assert state.runs() == []


def test_reingest_refuses_consolidated_runs(tmp_path):
    """A consolidated run (the baseline) is refused even with missing_files_ok, since its
    rows would stay in the catalog, so other runs listed with it are untouched too."""
    state = PipelineState(tmp_path / "state")
    catalog = tmp_path / "catalog"
    consolidated = write_catalog_files(catalog, "Npix=10.parquet", [(1, 10)])
    r2_files = write_catalog_files(catalog, "r2.parquet", [(1, 10)])
    state.append_run(make_run("r1", ["a"], num_rows={"dia_source": 1}, consolidated=True))
    state.append_run(make_written_run("r2", ["b"]))

    with pytest.raises(ValueError, match="r1"):
        state.reingest_runs(catalog, ["r1", "r2"], missing_files_ok=True)

    assert all(p.exists() for p in consolidated + r2_files)
    assert state.ingested_labels() == {"a", "b"}


def test_mark_consolidated(tmp_path):
    """Marked runs become consolidated in the log; the others and the run order are unchanged."""
    state = PipelineState(tmp_path / "state")
    state.append_run(make_run("r1", ["a"], num_rows={"dia_source": 1}, consolidated=True))
    state.append_run(make_written_run("r2", ["b"]))
    state.append_run(make_written_run("r3", ["c"]))

    state._mark_consolidated(["r2"])

    runs = state.runs()
    assert [r.run_id for r in runs] == ["r1", "r2", "r3"]
    assert [r.consolidated for r in runs] == [True, True, False]


def test_run_record_reads_lines_without_consolidated():
    """Log lines written before the consolidated field existed still load, as not consolidated."""
    data = json.loads(make_run("r1").to_json())
    del data["consolidated"]
    assert RunRecord.from_json(json.dumps(data)).consolidated is False


def test_reingest_unknown_run_changes_nothing(tmp_path):
    """A typo in a run ID doesn't delete or remove the other runs listed with it."""
    state = PipelineState(tmp_path / "state")
    catalog = tmp_path / "catalog"
    r1_files = write_catalog_files(catalog, "r1.parquet", [(1, 10)])
    state.append_run(make_written_run("r1", ["a"]))
    with pytest.raises(KeyError, match="nope"):
        state.reingest_runs(catalog, ["r1", "nope"])
    assert all(p.exists() for p in r1_files)
    assert [r.run_id for r in state.runs()] == ["r1"]


def test_reingest_refuses_while_locked(tmp_path):
    """Re-ingesting while a daily run or the aggregation holds the lock fails and changes nothing."""
    state = PipelineState(tmp_path / "state")
    catalog = tmp_path / "catalog"
    r1_files = write_catalog_files(catalog, "r1.parquet", [(1, 10)])
    state.append_run(make_written_run("r1", ["a"]))
    with state.lock("daily"), pytest.raises(LockHeldError):
        state.reingest_runs(catalog, ["r1"])
    assert all(p.exists() for p in r1_files)
    assert [r.run_id for r in state.runs()] == ["r1"]
    assert not state.lock_path.exists()


def test_failing_labels_tracks_first_failure(tmp_path):
    """A label that keeps failing keeps its first failure time and its latest error.
    A label that is later ingested stops counting as failing."""
    state = PipelineState(tmp_path)
    state.append_run(make_run("r1", skipped={"a": "err1", "b": "err1"}))
    state.append_run(make_run("r2", labels=["b"], skipped={"a": "err2"}))
    state.append_run(make_run("r3", skipped={"a": "err3", "c": "err3"}))
    assert state.failing_labels() == {"a": ("r1", "err3"), "c": ("r3", "err3")}


def test_schema_change_flag(tmp_path):
    """The flag keeps its first time and every run that hit a schema change, until cleared."""
    state = PipelineState(tmp_path)
    t1 = datetime(2026, 10, 27, tzinfo=UTC)
    t2 = datetime(2026, 10, 28, tzinfo=UTC)
    state.flag_schema_change("r1", {"label": "20261201", "schema_version": "9.0.0"}, now=t1)
    state.flag_schema_change("r2", {"removed_columns": ["DiaSource.x"]}, now=t2)

    flag = state.schema_change()
    assert flag["flagged_at"] == t1.isoformat()
    assert [r["run_id"] for r in flag["runs"]] == ["r1", "r2"]
    assert flag["runs"][1]["details"] == {"removed_columns": ["DiaSource.x"]}

    state.clear_schema_change()
    assert state.schema_change() is None
    state.clear_schema_change()  # clearing twice is fine


def test_lock_excludes_second_job(tmp_path):
    """A second job can't take the lock while the first holds it, and it's removed afterwards."""
    state = PipelineState(tmp_path)
    with state.lock("daily"):
        with pytest.raises(LockHeldError, match="daily"):
            with state.lock("aggregate"):
                pass
    assert not state.lock_path.exists()


def test_lock_released_on_error(tmp_path):
    """A job that raises still releases the lock."""
    state = PipelineState(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        with state.lock("daily"):
            raise RuntimeError("boom")
    with state.lock("daily"):
        pass


def test_lock_failed_write_leaves_no_lock(tmp_path, monkeypatch):
    """If writing the holder fails (e.g. disk full), no lock is left behind to block the next job."""
    state = PipelineState(tmp_path)

    def fail_dump(obj, f):
        raise OSError("No space left on device")

    monkeypatch.setattr("ppdb_hats.state.json.dump", fail_dump)
    with pytest.raises(OSError, match="No space"):
        with state.lock("daily"):
            pass
    assert not state.lock_path.exists()
