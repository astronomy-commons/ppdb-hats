"""Pipeline state kept between runs: the ingested log, the schema-change flag and the lock.

The state lives in its own directory (``ppdb_v2/state/``), outside the
collections, so it survives the aggregation:

- ``ingested.jsonl``: one line per daily run (see :class:`RunRecord`).
  A landing batch counts as ingested once a run lists its label in ``labels``.
  The log is always rewritten atomically, so a crash never leaves a partial line.
- ``schema_change.json``: present only while flagged. Its existence is the flag.
- ``lock``: held while a daily run or the aggregation runs, so they never overlap.

Adapted from ``alert_archive/state.py`` in alert-archive
(https://github.com/lincc-frameworks/alert-archive, commit 68e0d6a).
"""

import json
import operator
import os
import socket
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

INGESTED_LOG = "ingested.jsonl"
"""File name of the ingested log, one JSON line per daily run."""

SCHEMA_CHANGE_FLAG = "schema_change.json"
"""File name of the schema-change flag."""

LOCK_FILE = "lock"
"""File name of the lock."""


class LockHeldError(RuntimeError):
    """Raised when another job holds the pipeline lock."""


@dataclass
class RunRecord:
    """One daily run, as written to ``ingested.jsonl``."""

    run_id: str
    """Unique ID of the run. Also the name of the parquet files it wrote."""
    started: str
    """When the run started, as an ISO 8601 UTC timestamp."""
    labels: list[str] = field(default_factory=list)
    """Labels of the landing batches (``landing/<label>/``) ingested by this run."""
    num_rows: dict[str, int] = field(default_factory=dict)
    """Number of rows written per catalog, e.g. ``{"dia_source": 1200}``."""
    skipped: dict[str, str] = field(default_factory=dict)
    """Landing labels that failed, with their error. They aren't ingested, so the next run retries them."""
    consolidated: bool = False
    """True if the run's rows are in consolidated ``Npix=<pixel>.parquet`` files
    rather than files of its own, as for the baseline import or after the aggregation.
    Such a run can't be re-ingested: :meth:`PipelineState.reingest_runs` refuses it."""

    @property
    def file_name(self) -> str | None:
        """Name of the parquet file this run wrote in each pixel, or None if it wrote nothing.

        A :attr:`consolidated` run is the exception: no file has this name.
        """
        return f"{self.run_id}.parquet" if any(self.num_rows.values()) else None

    def __post_init__(self):
        # Counts often come from pyarrow or pandas as numpy ints, which json can't write.
        # operator.index turns them into plain ints, and raises on floats rather than truncating.
        self.num_rows = {catalog: operator.index(n) for catalog, n in self.num_rows.items()}

    def to_json(self) -> str:
        """Serialize as one JSON line."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> "RunRecord":
        """Parse one line written by :meth:`to_json`."""
        return cls(**json.loads(line))


def new_run_id(now: datetime | None = None, date_only: bool = False) -> str:
    """Make a run ID from the current UTC time, e.g. ``"20261027T031500Z"``.

    Runs never overlap (see :meth:`PipelineState.lock`), so a timestamp to
    the second is unique.

    Parameters
    ----------
    now : datetime or None
        Time to use instead of the current time. Must be timezone-aware.
    date_only : bool
        Return just the UTC date, e.g. ``"20261027"``, which names collection versions.

    Returns
    -------
    str
        The run ID.
    """
    now = now or datetime.now(UTC)
    return now.astimezone(UTC).strftime("%Y%m%d" if date_only else "%Y%m%dT%H%M%SZ")


class PipelineState:
    """The pipeline's state directory.

    Parameters
    ----------
    root : str or path-like
        The state directory. It is created if it doesn't exist.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def log_path(self) -> Path:
        """Path to ``ingested.jsonl``."""
        return self.root / INGESTED_LOG

    @property
    def flag_path(self) -> Path:
        """Path to ``schema_change.json``."""
        return self.root / SCHEMA_CHANGE_FLAG

    @property
    def lock_path(self) -> Path:
        """Path to the lock file."""
        return self.root / LOCK_FILE

    # ---------- ingested log ----------

    def runs(self) -> list[RunRecord]:
        """All runs in the ingested log, oldest first."""
        if not self.log_path.exists():
            return []
        with open(self.log_path) as f:
            return [RunRecord.from_json(line) for line in f if line.strip()]

    def append_run(self, record: RunRecord):
        """Add a run to the end of the ingested log.

        Call this only after the run's files are written, so a crash before
        then leaves its labels unlisted and the next run retries them.

        The whole log is rewritten atomically, so a crash leaves either the old
        log or the new one, never a partial line. The log grows by one line
        per run, so rewriting it is cheap.

        Raises
        ------
        ValueError
            If a run with the same ID is already in the log.
        """
        runs = self.runs()
        if any(r.run_id == record.run_id for r in runs):
            raise ValueError(f"run {record.run_id!r} is already in {self.log_path}")
        write_atomic(self.log_path, "".join(r.to_json() + "\n" for r in [*runs, record]))

    def reingest_runs(self, collection_dir, run_ids, missing_files_ok: bool = False) -> list[RunRecord]:
        """Delete the catalog files that runs wrote and take the runs off the log.

        The next daily run then ingests their landing batches again, into new
        files named by its own run ID. Use this to redo runs that wrote bad
        data, e.g. after fixing a bug in the transform.

        Only use this before the aggregation has merged the runs' files into
        the catalogs. After that, there are no separate files to delete, and
        re-ingesting the batches would add their rows a second time.

        Every run is checked before anything is deleted. Files are deleted
        before the log is changed, so if this stops partway, the runs are
        still in the log and nothing is ingested twice.

        This takes the pipeline lock (as job ``"reingest"``), so it can't run
        while a daily run or the aggregation is writing the catalogs or the log.

        Only the runs' parquet files are deleted. The catalogs' skymaps and
        metadata (partition info, row counts) still count them until the next
        daily run, which rebuilds both from the files on disk. Users reading
        the catalogs in between can see counts that are too high.

        Parameters
        ----------
        collection_dir : str or path-like
            The collection version the runs wrote to. Every catalog under it
            is searched, so files the runs wrote to any table are deleted.
        run_ids : iterable of str
            IDs of the runs to redo.
        missing_files_ok : bool
            If True, runs with no files left are taken off the log anyway.
            Use this only when you know the files were deleted rather than
            merged, e.g. when an earlier call stopped after deleting them
            but before changing the log.

        Returns
        -------
        list[RunRecord]
            The removed runs.

        Raises
        ------
        KeyError
            If any of the IDs isn't in the log. Nothing is deleted or removed then.
        ValueError
            If any of the runs is :attr:`~RunRecord.consolidated`, even with
            ``missing_files_ok``. Its rows can't be deleted separately, so
            re-ingesting would add them a second time. Nothing is deleted or removed then.
        FileNotFoundError
            If a run that wrote files has none left under ``collection_dir``,
            most likely because the aggregation merged them, and
            ``missing_files_ok`` is False. Nothing is deleted or removed then.
        LockHeldError
            If another job holds the pipeline lock. Nothing is deleted or removed then.
        """
        collection_dir = Path(collection_dir)
        with self.lock("reingest"):
            runs = self._find_runs(run_ids)
            consolidated = [r.run_id for r in runs if r.consolidated]
            if consolidated:
                raise ValueError(
                    f"runs {consolidated} are consolidated into Npix=*.parquet files, so their "
                    "rows can't be deleted separately and re-ingesting would add them a second time"
                )
            files = {
                r.run_id: list(collection_dir.glob(f"**/Npix=*/{r.file_name}")) for r in runs if r.file_name
            }
            merged = [run_id for run_id, paths in files.items() if not paths]
            if merged and not missing_files_ok:
                raise FileNotFoundError(
                    f"no Npix=*/<file> files in {collection_dir} for runs {merged}. If the "
                    "aggregation merged them, re-ingesting would add their rows a second time. "
                    "If you know they were deleted instead, pass missing_files_ok=True."
                )
            for path in (p for paths in files.values() for p in paths):
                path.unlink()
            return self._remove_runs(r.run_id for r in runs)

    def _remove_runs(self, run_ids) -> list[RunRecord]:
        """Take runs off the ingested log, so the next daily run ingests their batches again.

        Only :meth:`reingest_runs` should call this, holding the lock, after
        deleting the runs' catalog files. Re-ingested batches go into new files named by the new
        run ID, so any old files left in place would duplicate their rows.

        The log is rewritten atomically: a reader sees either the old log or
        the new one, never a partial file.

        Parameters
        ----------
        run_ids : iterable of str
            IDs of the runs to remove.

        Returns
        -------
        list[RunRecord]
            The removed runs' records, in log order.

        Raises
        ------
        KeyError
            If any of the IDs isn't in the log. Nothing is removed then.
        """
        removed = self._find_runs(run_ids)
        removed_ids = {r.run_id for r in removed}
        kept = [r for r in self.runs() if r.run_id not in removed_ids]
        write_atomic(self.log_path, "".join(r.to_json() + "\n" for r in kept))
        return removed

    def _mark_consolidated(self, run_ids):
        """Mark the runs the aggregation merged as :attr:`~RunRecord.consolidated`.

        Only the aggregation should call this, holding the lock, since it
        rewrites the whole log.

        :meth:`reingest_runs` then refuses them, even with ``missing_files_ok``,
        since re-ingesting would add their rows a second time. Call it before
        the collection points at the merged catalogs: a run marked too early is
        only refused needlessly, but one merged and not marked could be ingested twice.

        Raises
        ------
        KeyError
            If any of the IDs isn't in the log. Nothing is marked then.
        """
        marked_ids = {r.run_id for r in self._find_runs(run_ids)}
        runs = [replace(r, consolidated=True) if r.run_id in marked_ids else r for r in self.runs()]
        write_atomic(self.log_path, "".join(r.to_json() + "\n" for r in runs))

    def _find_runs(self, run_ids) -> list[RunRecord]:
        """Look up runs in the ingested log by ID.

        Parameters
        ----------
        run_ids : iterable of str
            IDs of the runs to look up.

        Returns
        -------
        list[RunRecord]
            The log's records for those runs, in the order they appear in the log.

        Raises
        ------
        KeyError
            If any of the IDs isn't in the log.
        """
        run_ids = set(run_ids)
        runs = [r for r in self.runs() if r.run_id in run_ids]
        missing = run_ids - {r.run_id for r in runs}
        if missing:
            raise KeyError(f"runs not in {self.log_path}: {sorted(missing)}")
        return runs

    def ingested_labels(self) -> set[str]:
        """Labels of all landing batches that some run has ingested."""
        return {label for run in self.runs() for label in run.labels}

    def failing_labels(self) -> dict[str, tuple[str, str]]:
        """Landing labels whose latest attempt failed, with when they started failing.

        Returns
        -------
        dict[str, tuple[str, str]]
            For each label that was skipped and not ingested since: the
            ``started`` time of the first run in its current run of failures,
            and the latest error.
        """
        failing = {}
        for run in self.runs():
            for label in run.labels:
                failing.pop(label, None)
            for label, error in run.skipped.items():
                since = failing[label][0] if label in failing else run.started
                failing[label] = (since, error)
        return failing

    # ---------- schema-change flag ----------

    def schema_change(self) -> dict | None:
        """The schema-change flag's contents, or None if the flag isn't set."""
        if not self.flag_path.exists():
            return None
        with open(self.flag_path) as f:
            return json.load(f)

    def flag_schema_change(self, run_id: str, details: dict, now: datetime | None = None):
        """Set the schema-change flag, or add a run to it if it's already set.

        The flag keeps when it was first set and every run that hit a schema
        change since, so a person can see what was found.

        Parameters
        ----------
        run_id : str
            The run that found the schema change.
        details : dict
            What changed, e.g. the landing label, its schema version and the
            columns added or removed. Must be JSON-serializable.
        now : datetime or None
            Time to record instead of the current time.
        """
        now = (now or datetime.now(UTC)).isoformat()
        flag = self.schema_change() or {"flagged_at": now, "runs": []}
        flag["runs"].append({"run_id": run_id, "time": now, "details": details})
        write_atomic(self.flag_path, json.dumps(flag, indent=2) + "\n")

    def clear_schema_change(self):
        """Clear the schema-change flag. Does nothing if it isn't set."""
        self.flag_path.unlink(missing_ok=True)

    # ---------- lock ----------

    @contextmanager
    def lock(self, job: str) -> Generator[None]:
        """Hold the pipeline lock while the ``with`` block runs.

        The lock file records who holds it. It is removed on exit, also when
        the block raises. If a job dies without removing it, the next job
        fails with :class:`LockHeldError` until a person checks and deletes it.

        Parameters
        ----------
        job : str
            Name of the job taking the lock, e.g. ``"daily"``.

        Raises
        ------
        LockHeldError
            If the lock is already held.
        """
        holder = {
            "job": job,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "since": datetime.now(UTC).isoformat(),
        }
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise LockHeldError(
                f"{self.lock_path} is held by {self.lock_path.read_text().strip()}. "
                "If that job is no longer running, delete the file."
            ) from None
        try:
            # Inside the try, so a failed write (e.g. disk full) doesn't leave an empty lock behind.
            with os.fdopen(fd, "w") as f:
                json.dump(holder, f)
            yield
        finally:
            self.lock_path.unlink(missing_ok=True)


def write_atomic(path: Path, text: str):
    """Replace a file's contents so readers see either the old or the new version."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
