import subprocess

import pytest

from ppdb_hats.notify import (
    OK_MARK,
    PROBLEM_MARK,
    SUBJECT_PREFIX,
    aggregate_skipped_summary,
    daily_failure_summary,
    daily_summary,
    flag_set_summary,
    send_email,
)
from ppdb_hats.state import RunRecord


@pytest.fixture
def fake_mail(tmp_path):
    """A stand-in for ``mail`` that saves its arguments and stdin to files."""
    script = tmp_path / "fake_mail"
    # A shell script, run by send_email in place of `mail`. The tests read the
    # two files it writes to check what send_email passed to the command,
    # without sending any email.
    # The \ after """ keeps #!/bin/sh on the first line, where it must be.
    script.write_text(
        f"""\
#!/bin/sh
echo "$@" > {tmp_path}/args   # its arguments: -s, subject, recipients
cat > {tmp_path}/body         # what was piped to stdin: the email body
"""
    )
    # New files aren't executable, and subprocess.run can only run a file
    # directly if it is. 0o755 = owner can read/write/execute, others read/execute.
    script.chmod(0o755)
    return script


def test_send_email(tmp_path, fake_mail):
    """The mail command gets the prefixed subject and recipients as args, and the body on stdin."""
    send_email(f"{OK_MARK} hello", "line 1\nline 2\n", ["a@x.org", "b@x.org"], mail_command=str(fake_mail))
    assert (tmp_path / "args").read_text() == f"-s {SUBJECT_PREFIX} {OK_MARK} hello a@x.org b@x.org\n"
    assert (tmp_path / "body").read_text() == "line 1\nline 2\n"


def test_send_email_fails_loudly(tmp_path):
    """A failing mail command or an empty recipient list raises."""
    with pytest.raises(subprocess.CalledProcessError):
        send_email("hello", "body", ["a@x.org"], mail_command="false")
    with pytest.raises(ValueError, match="recipients"):
        send_email("hello", "body", [])


def test_send_email_failure_includes_stderr(tmp_path):
    """When mail fails, what it printed to stderr is attached to the error, so the job log says why."""
    failing_mail = tmp_path / "mail"
    failing_mail.write_text("#!/bin/sh\necho 'cannot connect to relay' >&2\nexit 1\n")
    failing_mail.chmod(0o755)
    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        send_email("hello", "body", ["a@x.org"], mail_command=str(failing_mail))
    assert any("cannot connect to relay" in note for note in excinfo.value.__notes__)


def test_daily_summary_ok():
    """A clean run says OK and lists the rows per catalog, with no problem sections."""
    record = RunRecord(
        run_id="r1",
        started="2026-10-27T03:00:00+00:00",
        labels=["20261201", "20261202"],
        num_rows={"dia_source": 90, "dia_object": 10},
    )
    subject, body = daily_summary(record)
    assert subject == f"{OK_MARK} daily r1: OK"
    assert "Ingested 100 rows from 2 landing label(s) into r1.parquet" in body
    assert "dia_object: 10, dia_source: 90" in body
    assert "SCHEMA CHANGE" not in body
    assert "SKIPPED LABELS" not in body


def test_daily_summary_reports_problems():
    """Schema changes and skipped labels are in the subject; only repeat failures say 'failing since'."""
    record = RunRecord(
        run_id="r3",
        started="t3",
        skipped={"20261203": "missing manifest", "20261201": "corrupt footer"},
    )
    failing = {"20261203": ("t3", "missing manifest"), "20261201": ("t1", "corrupt footer")}
    subject, body = daily_summary(record, failing, schema_change={"20261204": {"schema_version": "9.0.0"}})

    assert subject == f"{PROBLEM_MARK} daily r3: SCHEMA CHANGE, 2 label(s) skipped"
    assert "Rows per catalog: none" in body
    assert "9.0.0" in body
    assert "20261203: missing manifest" in body
    assert "20261201 (failing since t1): corrupt footer" in body


def test_daily_summary_schema_change_says_what_was_ingested():
    """A schema change only says nothing was ingested when the run ingested no labels."""
    change = {"20261202": {"schema_version": "9.0.0"}}
    empty = RunRecord(run_id="r1", started="t1")
    _, body = daily_summary(empty, schema_change=change)
    assert "Nothing was ingested." in body

    partial = RunRecord(run_id="r2", started="t2", labels=["20261201"], num_rows={"dia_source": 100})
    _, body = daily_summary(partial, schema_change=change)
    assert "Nothing was ingested." not in body
    assert "Labels before it were ingested" in body


def test_daily_failure_summary(monkeypatch):
    """The failure email names the error, the Slurm log and has the traceback."""
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    try:
        raise ValueError("bad pixel")
    except ValueError as exc:
        subject, body = daily_failure_summary(exc)
    assert subject == f"{PROBLEM_MARK} daily: FAILED, ValueError"
    assert "ValueError: bad pixel" in body
    assert "ppdb-hats-daily-123.log" in body
    assert "TRACEBACK" in body and "test_daily_failure_summary" in body


def test_daily_failure_summary_auth_error(monkeypatch):
    """An expired token gets the ordinary failure email, with the server's message in it."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    try:
        raise PermissionError("401 Unauthorized: token expired")
    except PermissionError as exc:
        subject, body = daily_failure_summary(exc)
    assert subject == f"{PROBLEM_MARK} daily: FAILED, PermissionError"
    assert "401 Unauthorized: token expired" in body
    assert "Slurm job" not in body


def test_flag_summaries_list_flagged_runs():
    """The daily-not-run and aggregation-skipped emails give the flag time and every flagged run."""
    flag = {
        "flagged_at": "t1",
        "runs": [
            {"run_id": "r1", "time": "t1", "details": {"schema_version": "9.0.0"}},
            {"run_id": "r2", "time": "t2", "details": {"schema_version": "9.0.0"}},
        ],
    }
    daily_subject, daily_body = flag_set_summary(flag)
    aggregate_subject, aggregate_body = aggregate_skipped_summary(flag)

    assert daily_subject == f"{PROBLEM_MARK} daily: not run, schema-change flag set since t1"
    assert aggregate_subject == f"{PROBLEM_MARK} aggregate: skipped, schema-change flag set since t1"
    for body in (daily_body, aggregate_body):
        assert "r1 (t1)" in body and "r2 (t2)" in body
