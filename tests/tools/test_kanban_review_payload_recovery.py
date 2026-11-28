"""Review-only finalize payload recovery: real dispatch, real isolated board/claim.

The two argument shapes replayed here are equivalent to the first refused calls
in reviewer state.db messages 136241 and 136685 (empty-string metadata + garbled
extra key; nonempty garbled string metadata + extra keys). Raw transcripts are
never copied into the repository — only their shapes and non-sensitive values.
"""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.registry import registry  # register real handlers via import below

# The recovery payload keys are part of the on-board contract, not implementation
# details: a test must fail on a base that lacks them for the right reason.
_RECOVERY_INDICATOR = "_review_recovery"
_RECOVERY_ENVELOPE = "_review_recovery_original_metadata"
_RECOVERY_ORIGINAL = "original_metadata"


@pytest.fixture
def fx(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Canonical default-board path: unpinning HERMES_KANBAN_DB later must still
    # resolve board=None to this same DB, as it does for a real dispatcher worker.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    for key in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(key, raising=False)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from tools import kanban_tools  # register the real lifecycle handlers
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="review payload", assignee="reviewer-agent",
                             workspace_kind="scratch")
        assert kb.request_review(conn, tid, summary="implementation done",
                                 reviewer="reviewer-agent")
        assert kb.claim_review_task(conn, tid) is not None
        # A dispatcher-spawned worker carries a live pid fingerprint; a library
        # claim alone intentionally fails the authoritative liveness check.
        conn.execute("UPDATE tasks SET worker_pid=?, worker_started_at=NULL WHERE id=?",
                     (os.getpid(), tid))
        workspace = kb.workspaces_root() / tid
        workspace.mkdir(parents=True, exist_ok=True)
        conn.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (str(workspace), tid))
        conn.commit()
        task = kb.get_task(conn, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", str(task.claim_lock))
    return SimpleNamespace(kb=kb, kbc=kbc, registry=registry, tid=tid, task=task,
                           workspace=workspace, home=home)


def _board_state(fx):
    with fx.kbc.connect_closing() as conn:
        task = fx.kb.get_task(conn, fx.tid)
        run = fx.kb.latest_run(conn, fx.tid)
        events = fx.kb.list_events(conn, fx.tid)
    return task, run, events


def _metadata(fx):
    _, run, _ = _board_state(fx)
    value = run.metadata if run is not None else None
    return json.loads(value) if isinstance(value, str) else (value or {})


def _assert_refused_without_mutation(fx, result, needle):
    assert result.get("error") and needle in result["error"], result
    task, run, _ = _board_state(fx)
    assert task.status == "running", task.status
    assert run is None or run.outcome is None, run


def _mark_non_review_claim(fx):
    with fx.kbc.connect_closing() as conn:
        conn.execute(
            "UPDATE task_events SET payload=json_set(payload, '$.source_status', 'ready') "
            "WHERE task_id=? AND kind='claimed' AND run_id=?",
            (fx.tid, fx.task.current_run_id))
        conn.commit()


def test_observed_empty_metadata_payload_is_recovered_once(fx):
    # message 136241 shape: metadata is an empty string, extras are flattened.
    args = {
        "summary": "Reviewed and approved (artifact lens, round 1).",
        "metadata": "",
        "review_outcome": "approved",
        "reviewer_checks": ["HEAD clean", "SHA256SUMS OK"],
        "garbled-\u043a\u043b\u044e\u0447": "preserve me",
    }
    result = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert result.get("ok"), result
    task, run, events = _board_state(fx)
    assert task.status == "done" and run.outcome == "completed", (task.status, run.outcome)
    assert run.summary == args["summary"]
    md = _metadata(fx)
    assert md["review_outcome"] == "approved"
    assert md["reviewer_checks"] == ["HEAD clean", "SHA256SUMS OK"]
    assert md["garbled-\u043a\u043b\u044e\u0447"] == "preserve me"
    assert md[_RECOVERY_ENVELOPE][_RECOVERY_ORIGINAL] == ""
    assert md[_RECOVERY_INDICATOR]["applied"] is True
    assert "review_outcome" not in run.summary  # verdict lives in metadata, not prose guess
    completion_events = [e for e in events if e.kind == "completed"]
    assert len(completion_events) == 1
    # A retry after the verdict landed must be a refusal, never a second write.
    again = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert again.get("error"), again
    _, _, events_after = _board_state(fx)
    assert len([e for e in events_after if e.kind == "completed"]) == 1


def test_observed_garbled_metadata_payload_preserves_exact_value(fx):
    # message 136685 shape: metadata is a nonempty garbled string; one extra is
    # a list containing an empty string and a non-ASCII entry.
    original = "check_gradientxcf\ue793c"
    args = {
        "summary": "Reviewed and approved (execution lens, round 2) at HEAD 12ab8bc1.",
        "metadata": original,
        "review_outcome": "approved",
        "reviewer_checks": ["", "type", "worktree \u0433\u043e\u0442\u043e\u0432"],
        "type": "hash_and_files \u0562\u0565\u0576",
        "command": "sha256sum -c SHA256SUMS",
    }
    result = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert result.get("ok"), result
    md = _metadata(fx)
    assert md[_RECOVERY_ENVELOPE][_RECOVERY_ORIGINAL] == original
    assert md["reviewer_checks"] == args["reviewer_checks"]
    assert md["type"] == args["type"] and md["command"] == args["command"]
    assert md[_RECOVERY_INDICATOR]["metadata_input_type"] == "str"
    assert md[_RECOVERY_INDICATOR]["original_metadata_preserved"] is True


def test_valid_metadata_object_without_extras_is_untouched(fx):
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "summary": "ordinary completion", "metadata": {"valid": 1}}))
    assert result.get("ok"), result
    md = _metadata(fx)
    assert md == {"valid": 1}
    assert _RECOVERY_INDICATOR not in md


def test_empty_string_metadata_and_no_summary_is_still_refused(fx):
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "metadata": "", "review_outcome": "approved"}))
    _assert_refused_without_mutation(fx, result, "summary")


@pytest.mark.parametrize("misspelled,intended", [
    ("artifact", "artifacts"), ("summry", "summary"), ("taskid", "task_id"),
    ("boardd", "board"), ("created_card", "created_cards"), ("metdata", "metadata"),
])
def test_near_miss_lifecycle_keys_are_rejected_with_a_corrected_payload(fx, misspelled, intended):
    args = {"summary": "reviewed", misspelled: "value"}
    result = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert result.get("error") and "near-miss" in result["error"], result
    assert intended in result["error"]
    assert "Corrected payload:" in result["error"]
    _assert_refused_without_mutation(fx, result, "near-miss")


def test_collision_with_legitimate_metadata_is_rejected_without_mutation(fx):
    args = {"summary": "reviewed", "metadata": {"review_outcome": "from-metadata"},
            "review_outcome": "from-top-level"}
    result = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert result.get("error") and "collide" in result["error"], result
    assert "review_outcome" in result["error"]
    _assert_refused_without_mutation(fx, result, "collide")
    assert _metadata(fx) == {}


def test_reserved_envelope_collision_is_rejected_without_mutation(fx):
    args = {"summary": "reviewed", "metadata": {_RECOVERY_INDICATOR: "spoofed"},
            "review_outcome": "approved"}
    result = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert result.get("error") and "collide" in result["error"], result
    _assert_refused_without_mutation(fx, result, "collide")


def test_pathological_payload_is_bounded(fx):
    args = {"summary": "reviewed", "review_outcome": "approved",
            "oversized": "\u00e9" * (70 * 1024)}
    result = json.loads(fx.registry.dispatch("kanban_complete", args))
    assert result.get("error") and "recovery bound" in result["error"], result
    _assert_refused_without_mutation(fx, result, "recovery bound")


@pytest.mark.parametrize("pin,value", [
    ("HERMES_KANBAN_RUN_ID", None),
    ("HERMES_KANBAN_RUN_ID", "99999"),
    ("HERMES_KANBAN_CLAIM_LOCK", "other-owner"),
    ("HERMES_DELEGATED_CHILD_CONTEXT", "1"),
])
def test_only_the_bound_live_claim_can_recover(fx, monkeypatch, pin, value):
    if value is None:
        monkeypatch.delenv(pin, raising=False)
    else:
        monkeypatch.setenv(pin, value)
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "summary": "reviewed", "metadata": "", "review_outcome": "approved"}))
    assert result.get("error") and "unknown parameter" in result["error"], result
    _assert_refused_without_mutation(fx, result, "unknown parameter")


def test_stale_run_that_was_not_claimed_from_review_is_strict(fx):
    _mark_non_review_claim(fx)
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "summary": "reviewed", "metadata": "", "review_outcome": "approved"}))
    assert result.get("error") and "unknown parameter" in result["error"], result
    _assert_refused_without_mutation(fx, result, "unknown parameter")


def test_explicit_target_mismatch_is_strict(fx):
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "task_id": "t_foreign", "summary": "reviewed", "metadata": "",
        "review_outcome": "approved"}))
    assert result.get("error"), result
    _assert_refused_without_mutation(fx, result, "unknown parameter")


def test_other_lifecycle_tools_keep_the_strict_unknown_key_gate(fx):
    result = json.loads(fx.registry.dispatch("kanban_request_review", {
        "summary": "verified", "review_outcome": "approved"}))
    assert result.get("error") and "unknown parameter" in result["error"], result
    _assert_refused_without_mutation(fx, result, "unknown parameter")


def test_recovered_values_pass_through_existing_redaction(fx):
    secret = 'api_key = "sk-abcdefghijklmnopqrstuvwxyz"'
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "summary": "reviewed", "metadata": "", "secret_note": secret,
        "review_outcome": "approved"}))
    assert result.get("ok"), result
    raw = json.dumps(_metadata(fx), ensure_ascii=False)
    assert "abcdefghijklmnopqrstuvwxyz" not in raw
    assert "***" in raw


def test_comment_text_never_becomes_an_implicit_verdict(fx):
    with fx.kbc.connect_closing() as conn:
        fx.kb.add_comment(conn, fx.tid, "reviewer-agent", "approved")
        conn.commit()
    task, run, _ = _board_state(fx)
    assert task.status == "running" and (run is None or run.outcome is None)
    # The verdict is still the explicit completion call, not the comment.
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "summary": "changes requested", "metadata": "", "review_outcome": "changes_requested"}))
    assert result.get("ok"), result
    assert _metadata(fx)["review_outcome"] == "changes_requested"


def test_flat_list_arguments_stay_strict_without_mutation(fx):
    # Shape class of run 7116 (flat list, exact transcript not extractable here):
    # recovery is dict-only; a list must be refused, never partially applied.
    result = json.loads(fx.registry.dispatch("kanban_complete", ["reviewed", "approved"]))
    assert result.get("error") and "unknown parameter" in result["error"], result
    _assert_refused_without_mutation(fx, result, "unknown parameter")


def test_artifact_protection_gate_still_applies_to_recovered_payload(fx):
    missing = fx.workspace / "result.txt"
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "summary": "reviewed", "metadata": "", "review_outcome": "approved",
        "artifacts": [str(missing)]}))
    assert result.get("error"), result
    assert "artifact" in result["error"].lower()
    _assert_refused_without_mutation(fx, result, "artifact")


def test_explicit_foreign_board_cannot_borrow_another_boards_review_claim(fx, monkeypatch):
    # Reviewer round-1 blocking 1: with env board/db pins absent, an explicit
    # board must be the one where the claim is proven AND the one mutated.
    from hermes_cli import kanban_db_boards as kbb
    kbb.create_board("other")
    other_db = fx.home / "kanban" / "boards" / "other" / "kanban.db"
    with fx.kbc.connect_closing(db_path=other_db) as conn:
        foreign_id = fx.kb.create_task(
            conn, title="foreign", assignee="reviewer-agent",
            workspace_kind="scratch", initial_status="running")
        # Same task id, same live-run pins, but the claimed event on this board
        # is NOT a review claim: only the default board has one.
        conn.execute(
            "UPDATE tasks SET id=?, status='running', claim_lock=?, claim_expires=?, "
            "current_run_id=?, worker_pid=?, worker_started_at=NULL WHERE id=?",
            (fx.tid, fx.task.claim_lock, fx.task.claim_expires,
             fx.task.current_run_id, os.getpid(), foreign_id))
        conn.execute(
            "INSERT INTO task_events(task_id, run_id, kind, payload, created_at) "
            "VALUES(?,?,?,?,?)",
            (fx.tid, fx.task.current_run_id, "claimed",
             json.dumps({"source_status": "ready"}), int(time.time())))
        conn.commit()

    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "task_id": fx.tid, "board": "other", "summary": "ok", "metadata": "",
        "review_outcome": "approved"}))
    assert result.get("error") and "unknown parameter" in result["error"], result

    with fx.kbc.connect_closing() as conn:
        own, own_run = fx.kb.get_task(conn, fx.tid), fx.kb.latest_run(conn, fx.tid)
    with fx.kbc.connect_closing(db_path=other_db) as conn:
        foreign, foreign_run = fx.kb.get_task(conn, fx.tid), fx.kb.latest_run(conn, fx.tid)
    assert own.status == "running" and (own_run is None or own_run.outcome is None), own
    assert foreign.status == "running" and (foreign_run is None or foreign_run.outcome is None), foreign


def test_near_miss_refusal_redacts_argument_values_without_a_valid_claim(fx, monkeypatch):
    # Reviewer round-1 blocking 2: the corrected payload in a near-miss refusal
    # must never carry raw argument values, even when no claim can recover.
    secret = "sk-t_e63b9d8f" + "abcdefghijklmnopqrstuvwxyz"
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "stale-owner")
    raw = fx.registry.dispatch("kanban_complete", {
        "summry": "done", "note": secret})
    result = json.loads(raw)
    assert result.get("error") and "near-miss" in result["error"], result
    assert secret not in raw, "near-miss refusal leaked the raw argument value"
    assert "Corrected payload:" in result["error"] and "summary" in result["error"]
    assert "done" in result["error"]  # non-sensitive corrected value stays actionable
    _assert_refused_without_mutation(fx, result, "near-miss")


def test_explicit_same_board_still_recovers(fx):
    # The board fix must not disable recovery for a legitimate explicit target.
    result = json.loads(fx.registry.dispatch("kanban_complete", {
        "task_id": fx.tid, "board": "default", "summary": "reviewed",
        "metadata": "", "review_outcome": "approved"}))
    assert result.get("ok"), result
    assert _metadata(fx)["review_outcome"] == "approved"
    assert _metadata(fx)[_RECOVERY_INDICATOR]["applied"] is True


def test_invalid_explicit_board_is_a_strict_refusal(fx, monkeypatch):
    # An unresolvable slug must come back as a tool error, not an exception
    # escaping the recovery helper before the handler's board path runs.
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    raw = fx.registry.dispatch("kanban_complete", {
        "board": "bad board!", "summary": "reviewed", "metadata": "",
        "review_outcome": "approved"})
    result = json.loads(raw)
    assert result.get("error"), result
    _assert_refused_without_mutation(fx, result, "unknown parameter")


def test_collision_refusal_redacts_caller_supplied_key_names(fx):
    secret_key = "sk-t_e63b9d8f" + "abcdefghijklmnopqrstuvwxyz"
    raw = fx.registry.dispatch("kanban_complete", {
        "summary": "reviewed", "metadata": {secret_key: "value"},
        secret_key: "value"})
    result = json.loads(raw)
    assert result.get("error") and "collide" in result["error"], result
    assert secret_key not in result["error"], "collision refusal leaked the raw key name"
    # The registry's generic _warning still echoes unknown argument NAMES; that
    # pre-existing, round-1-disclosed behaviour lives in tools/arg_validation.py
    # (outside this card's ownership), not in the recovery refusal text.
    assert result.get("_warning"), "generic unknown-argument warning still present"
    _assert_refused_without_mutation(fx, result, "collide")
