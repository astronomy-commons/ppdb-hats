"""Email notifications for pipeline runs.

Each run sends one summary email, not one per error. :func:`daily_summary`
builds it and :func:`send_email` sends it with the ``mail`` command.

Adapted from ``alert_archive/notify.py`` in alert-archive
(https://github.com/lincc-frameworks/alert-archive, commit 68e0d6a).
"""

import os
import subprocess
import traceback

from ppdb_hats.state import RunRecord

DEFAULT_RECIPIENTS = ("olynn@andrew.cmu.edu",)
"""Who gets pipeline emails unless the caller passes its own list."""

SUBJECT_PREFIX = "[ppdb-hats]"
"""Prefix on every email subject, for filtering."""

OK_MARK = "\N{WHITE HEAVY CHECK MARK}"
"""Start of the subject when a run had no problems (a green check)."""

PROBLEM_MARK = "\N{CROSS MARK}"
"""Start of the subject when a run had a schema change or skipped labels (a red x)."""


def send_email(subject: str, body: str, recipients=DEFAULT_RECIPIENTS, mail_command: str = "mail"):
    """Send an email with the ``mail`` command.

    ``mail`` exiting cleanly means the message was handed to the local mail
    system, not that it was delivered.

    ``mail`` runs with a UTF-8 locale, so it can encode non-ASCII text such as
    the emoji in subjects. Cron and Slurm jobs started from cron don't set one.

    Parameters
    ----------
    subject : str
        Subject line. :data:`SUBJECT_PREFIX` is added in front.
    body : str
        Plain-text body.
    recipients : sequence of str
        Email addresses.
    mail_command : str
        Program to run instead of ``mail``. It is called as
        ``<mail_command> -s <subject> <recipients...>`` with the body on stdin.

    Raises
    ------
    ValueError
        If ``recipients`` is empty.
    subprocess.CalledProcessError
        If the mail command fails.
    """
    if not recipients:
        raise ValueError("no email recipients")
    try:
        subprocess.run(
            [mail_command, "-s", f"{SUBJECT_PREFIX} {subject}", *recipients],
            input=body,
            text=True,
            check=True,
            capture_output=True,
            env={**os.environ, "LC_ALL": "C.UTF-8"},
        )
    except subprocess.CalledProcessError as exc:
        # Output is captured so a successful send doesn't clutter the job log. On failure, attach
        # mail's stderr to the error, since CalledProcessError's message only gives the exit status.
        if exc.stderr:
            exc.add_note(f"{mail_command} stderr: {exc.stderr.strip()}")
        raise


def daily_summary(
    record: RunRecord,
    failing: dict[str, tuple[str, str]] | None = None,
    schema_change: dict | None = None,
) -> tuple[str, str]:
    """Build the summary email for a daily run.

    Parameters
    ----------
    record : RunRecord
        The run, as written to the ingested log.
    failing : dict[str, tuple[str, str]] or None
        Output of :meth:`PipelineState.failing_labels` after the run was
        logged. Used to tell labels failing for the first time from labels
        that have kept failing.
    schema_change : dict or None
        Details of the schema change this run found, as passed to
        :meth:`PipelineState.flag_schema_change`, or None if there was none.

    Returns
    -------
    tuple[str, str]
        The subject and body.
    """
    failing = failing or {}
    problems = []
    if schema_change:
        problems.append("SCHEMA CHANGE")
    if record.skipped:
        problems.append(f"{len(record.skipped)} label(s) skipped")
    status = ", ".join(problems) or "OK"
    mark = PROBLEM_MARK if problems else OK_MARK
    subject = f"{mark} daily {record.run_id}: {status}"

    counts_text = ", ".join(f"{catalog}: {n}" for catalog, n in sorted(record.num_rows.items()))
    lines = [
        "SUMMARY",
        f"  Run {record.run_id}, started {record.started}",
        f"  Ingested {sum(record.num_rows.values())} rows from {len(record.labels)} landing label(s)"
        + (f" into {record.file_name}" if record.file_name else ""),
        f"  Rows per catalog: {counts_text or 'none'}",
    ]

    if schema_change:
        ingested = (
            "  Labels before it were ingested (see SUMMARY); the rest wait for the schema."
            if record.labels
            else "  Nothing was ingested."
        )
        lines += [
            "",
            "SCHEMA CHANGE",
            ingested,
            "  The flag is set; daily runs and the aggregation",
            "  stop until it's cleared. Add the schema, then clear the flag.",
            *(f"  {k}: {v}" for k, v in schema_change.items()),
        ]

    if record.skipped:
        lines += ["", "SKIPPED LABELS", "  Retried next run."]
        for label, error in sorted(record.skipped.items()):
            since = failing.get(label, (record.started,))[0]
            note = "" if since == record.started else f" (failing since {since})"
            lines.append(f"  {label}{note}: {error}")

    return subject, "\n".join(lines) + "\n"


def flag_set_summary(flag: dict) -> tuple[str, str]:
    """Build the email for a daily run that stopped because the schema-change flag is set.

    Parameters
    ----------
    flag : dict
        The flag's contents, from :meth:`PipelineState.schema_change`.

    Returns
    -------
    tuple[str, str]
        The subject and body.
    """
    subject = f"{PROBLEM_MARK} daily: not run, schema-change flag set since {flag['flagged_at']}"
    lines = [
        "The schema-change flag is set, so the daily run ingested nothing.",
        "Add the schema, then clear the flag; the next run ingests the waiting labels.",
        "",
        "Runs that found a schema change:",
        *(f"  {run['run_id']} ({run['time']}): {run['details']}" for run in flag["runs"]),
    ]
    return subject, "\n".join(lines) + "\n"


def daily_failure_summary(exc: BaseException) -> tuple[str, str]:
    """Build the email for a daily run that raised an error.

    This covers every error, including authentication failures such as an
    expired RSP token (the error and traceback say what went wrong).

    Parameters
    ----------
    exc : BaseException
        The error.

    Returns
    -------
    tuple[str, str]
        The subject and body.
    """
    subject = f"{PROBLEM_MARK} daily: FAILED, {type(exc).__name__}"
    lines = [
        f"The daily run stopped with an error: {type(exc).__name__}: {exc}",
        "Nothing it ingested was logged, so the next run ingests those labels again.",
        "Orphan files aren't cleaned up automatically yet: before the next run, delete any",
        "<run_id>.parquet files this run wrote in the catalogs (and margins), or their rows",
        "will be duplicated.",
    ]
    if job_id := os.environ.get("SLURM_JOB_ID"):
        lines.append(f"Slurm job {job_id}; log: ppdb-hats-daily-{job_id}.log")
    lines += ["", "TRACEBACK", *traceback.format_exception(exc)]
    return subject, "\n".join(line.rstrip("\n") for line in lines) + "\n"


def aggregate_skipped_summary(flag: dict) -> tuple[str, str]:
    """Build the email for an aggregation skipped because the schema-change flag is set.

    Parameters
    ----------
    flag : dict
        The flag's contents, from :meth:`PipelineState.schema_change`.

    Returns
    -------
    tuple[str, str]
        The subject and body.
    """
    subject = f"{PROBLEM_MARK} aggregate: skipped, schema-change flag set since {flag['flagged_at']}"
    lines = [
        "The schema-change flag is set, so the aggregation was skipped.",
        "Add the schema, clear the flag, then run the aggregation again.",
        "",
        "Runs that found a schema change:",
        *(f"  {run['run_id']} ({run['time']}): {run['details']}" for run in flag["runs"]),
    ]
    return subject, "\n".join(lines) + "\n"
