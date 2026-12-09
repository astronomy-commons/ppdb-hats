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


def test_append_run_leaves_no_temp_file(tmp_path):
    """The log is replaced atomically, so only the log itself is left in the state directory."""
    state = PipelineState(tmp_path)
    state.append_run(make_run("r1"))
    state.append_run(make_run("r2"))
    assert [p.name for p in tmp_path.iterdir()] == ["ingested.jsonl"]


def test_reingest_runs_not_implemented(tmp_path):
    """reingest_runs is a stub until it checks each catalog; it must not touch the log."""
    state = PipelineState(tmp_path / "state")
    state.append_run(make_written_run("r1", ["a"]))
    with pytest.raises(NotImplementedError):
        state.reingest_runs(tmp_path / "collection", ["r1"])
    assert [r.run_id for r in state.runs()] == ["r1"]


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
