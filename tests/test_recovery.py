"""Offline tests for transcript recovery on resume and explicit retry of failed turns."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

import shellcompat as sh
from test_hardening import _patch_cli_harness, _run_main
from test_harness import FakeClient, FakeSession

from hammer.config import RuntimeConfig
from hammer.harness import RETRY_PROMPT, HammerHarness, NothingToRetryError, _TurnState
from hammer.locking import SessionBusyError
from hammer.permissions import PermissionPolicy
from hammer.repl import run_repl_turn
from hammer.transcript import TranscriptStore

Q = {"role": "user", "content": "old q"}
A = {"role": "assistant", "content": "old a"}


class FlakySession(FakeSession):
    """FakeSession that accepts source= and raises when a script reaches {"fail": ...}."""

    async def send_and_wait(self, prompt: str, *, source: str | None = None) -> Any:
        self.sources = [*getattr(self, "sources", []), source]
        fail_at = next((i for i, step in enumerate(self._script) if "fail" in step), None)
        if fail_at is None:
            return await super().send_and_wait(prompt)
        error = self._script[fail_at]["fail"]
        self._script = self._script[:fail_at]
        await super().send_and_wait(prompt)
        raise error


class FlakyClient(FakeClient):
    def __init__(self, scripts: list[Any], *, fail_import_on: set[int] | None = None,
                 fail_create_on: set[int] | None = None, import_error: Exception | None = None) -> None:
        super().__init__(scripts, fail_import_on=fail_import_on)
        self.fail_create_on = fail_create_on or set()
        self.import_error = import_error
        self.creates = 0

    async def create_session(self, **params: Any) -> FakeSession:
        self.creates += 1
        if self.creates - 1 in self.fail_create_on:
            raise RuntimeError("backend unavailable")
        base = await super().create_session(**params)
        sess = FlakySession(base.session_id, params, base._script, fail_import=base.rpc.history.fail_import)
        if self.import_error is not None and sess.rpc.history.fail_import:
            async def broken(_req: Any) -> None:
                raise self.import_error

            sess.rpc.history.import_conversation = broken
        self.sessions[-1] = sess
        return sess


def _harness(tmp_path: Path, client: FakeClient, **cfg: Any) -> HammerHarness:
    workdir = tmp_path / "work"
    workdir.mkdir(exist_ok=True)
    return HammerHarness(
        RuntimeConfig(model="auto", workdir=workdir, permission_mode="auto", **cfg),
        session_dir=tmp_path / "sess",
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: client,
    )


def _disk(tmp_path: Path) -> list[dict[str, Any]]:
    return json.loads((tmp_path / "sess" / "transcript.json").read_text(encoding="utf-8"))["items"]


def _seed(tmp_path: Path, good: list[Any] | None, current: Any) -> None:
    state = tmp_path / "sess" / ".state"
    state.mkdir(parents=True)
    if good is not None:
        (state / "transcript.last_good.json").write_text(json.dumps({"items": good}), encoding="utf-8")
    text = current if isinstance(current, str) else json.dumps({"items": current})
    (tmp_path / "sess" / "transcript.json").write_text(text, encoding="utf-8")


def _outputs(tmp_path: Path, pattern: str) -> list[Path]:
    return sorted((tmp_path / "sess" / "log" / "outputs").glob(pattern))


def _user_texts(items: list[dict[str, Any]]) -> list[Any]:
    return [i["content"] for i in items if i["role"] == "user"]


# --- resume -----------------------------------------------------------------


async def test_rejected_offline_edit_restores_history_and_sends_prompt_once(tmp_path: Path) -> None:
    _seed(tmp_path, [Q, A], [{"role": "user", "content": "bad edit"}])
    client = FlakyClient([[], [{"reply": "answer"}]], fail_import_on={0})
    async with _harness(tmp_path, client) as h:
        res = await h.run("new question")

    assert res.reply == "answer"
    assert any("rejected" in e for e in res.errors)
    assert client.sessions[0].prompts_received == []
    assert client.sessions[1].prompts_received == ["new question"]
    imported = client.sessions[1].rpc.history.imported[0]
    assert [e["data"]["content"] for e in imported] == ["old q", "old a"]
    assert _user_texts(_disk(tmp_path)) == ["old q", "new question"]
    rejected = _outputs(tmp_path, "transcript-rejected-*.json")
    assert len(rejected) == 1 and "bad edit" in rejected[0].read_text(encoding="utf-8")


async def test_accepted_offline_edit_becomes_last_good_and_archives_previous(tmp_path: Path) -> None:
    _seed(tmp_path, [Q, A], [{"role": "user", "content": "compacted"}])
    client = FlakyClient([[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        res = await h.run("next")
        good = json.loads(h.transcript.last_good_path.read_text(encoding="utf-8"))["items"]

    assert res.errors == []
    assert client.sessions[0].rpc.history.imported[0][0]["data"]["content"] == "compacted"
    assert good == _disk(tmp_path)
    archives = _outputs(tmp_path, "transcript-edit-*.json")
    assert len(archives) == 1 and "old q" in archives[0].read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", ["{broken json", '{"items": [{"role": "robot", "content": "x"}]}',
                                 '{"items": [{"role": "user", "content": "\\ud83d"}]}'])
async def test_unusable_offline_file_is_preserved_and_ignored(tmp_path: Path, bad: str) -> None:
    _seed(tmp_path, [Q, A], bad)
    client = FlakyClient([[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        res = await h.run("next")

    assert res.reply == "ok"
    assert any("Ignored invalid" in e for e in res.errors)
    assert _user_texts(_disk(tmp_path)) == ["old q", "next"]
    assert [p.read_text(encoding="utf-8") for p in _outputs(tmp_path, "transcript-rejected-*.json")] == [bad]


@pytest.mark.parametrize(("second", "expected"), [
    ('{"items": [{"role": "user", "content": "edit two"}]}', ["edit two"]),
    ("{broken json", ["old q", "old a"]),
])
async def test_second_edit_before_first_prompt_replaces_the_first(
    tmp_path: Path, second: str, expected: list[str]
) -> None:
    _seed(tmp_path, [Q, A], [{"role": "user", "content": "edit one"}])
    client = FlakyClient([[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        (tmp_path / "sess" / "transcript.json").write_text(second, encoding="utf-8")
        res = await h.run("next")

    assert res.reply == "ok"
    assert [e["data"]["content"] for e in client.sessions[0].rpc.history.imported[0]] == expected
    archives = [p.read_text(encoding="utf-8") for p in _outputs(tmp_path, "transcript-edit-*.json")]
    assert len(archives) == 1 and "old q" in archives[0]


def test_malformed_sibling_edit_keeps_completed_tool_result(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path)
    store.append_user("task")
    store.append_assistant("", [
        {"id": cid, "type": "function", "function": {"name": "bash", "arguments": "{}"}} for cid in ("c1", "c2")
    ])
    store.save()
    edited = [{"role": "user", "content": "pruned"}, store.items[1]]
    store.path.write_text(json.dumps({"items": edited}), encoding="utf-8")
    assert store.detect_and_adopt_edit().valid
    store.append_tool_result("c1", "finished")
    store.save()
    store.path.write_text("{broken json", encoding="utf-8")
    assert not store.detect_and_adopt_edit().valid
    assert store.items == [*edited, {"role": "tool", "tool_call_id": "c1", "content": "finished", "success": True}]


async def test_opening_a_session_never_writes_before_the_lock(tmp_path: Path) -> None:
    _seed(tmp_path, [Q, A], "{broken json")
    async with _harness(tmp_path, FlakyClient([])):
        with pytest.raises(SessionBusyError):
            await _harness(tmp_path, FlakyClient([])).run("hi")
    assert (tmp_path / "sess" / "transcript.json").read_text(encoding="utf-8") == "{broken json"
    assert not _outputs(tmp_path, "*")


@pytest.mark.parametrize("kind", ["create", "transport"])
async def test_connection_failure_does_not_discard_offline_edit(tmp_path: Path, kind: str) -> None:
    edit = {"role": "user", "content": "good edit"}
    _seed(tmp_path, [Q, A], [edit])
    broken = (
        FlakyClient([], fail_create_on={0})
        if kind == "create"
        else FlakyClient([[]], fail_import_on={0}, import_error=ConnectionError("pipe closed"))
    )
    async with _harness(tmp_path, broken) as h:
        with pytest.raises((RuntimeError, ConnectionError)):
            await h.run("next")
    assert _user_texts(_disk(tmp_path)) == ["good edit", "next"]
    assert not _outputs(tmp_path, "transcript-rejected-*")

    # The edit is still provisional: if the SDK now rejects it, the unsent prompt survives rollback.
    client = FlakyClient([[], [{"reply": "done"}]], fail_import_on={0})
    async with _harness(tmp_path, client) as h:
        res = await h.retry()
    assert res.reply == "done"
    assert _user_texts(_disk(tmp_path)) == ["old q", "next"]


async def test_rejected_in_turn_edit_keeps_completed_tool_result(tmp_path: Path) -> None:
    transcript = tmp_path / "sess" / "transcript.json"
    edit = sh.python_cmd(
        "import json\n"
        f"open({json.dumps(str(transcript))}, 'w').write(json.dumps({{'items': [{{'role': 'user', 'content': 'pruned'}}]}}))\n"
        "print('tool-finished')\n",
        tmp_path / "scripts",
    )
    client = FlakyClient([[{"command": edit, "call_id": "c1"}], [], [{"reply": "recovered"}]], fail_import_on={1})
    async with _harness(tmp_path, client) as h:
        res = await h.run("prune")

    assert res.reply == "recovered"
    events = client.sessions[2].rpc.history.imported[0]
    assert [e["type"] for e in events] == [
        "user.message", "assistant.message", "tool.execution_start", "tool.execution_complete",
    ]
    assert "tool-finished" in events[-1]["data"]["result"]["content"]
    assert "rejected" in client.sessions[2].prompts_received[0]


# --- retry ------------------------------------------------------------------


async def test_retry_after_restart_keeps_tool_results_and_does_not_replay(tmp_path: Path) -> None:
    ran = tmp_path / "ran.txt"
    cmd = sh.python_cmd(f"open({str(ran)!r}, 'a').write('x')\nprint('tool-finished')\n", tmp_path / "scripts")
    first = FlakyClient([[{"command": cmd, "call_id": "c1"}, {"fail": RuntimeError("connection lost")}]])
    async with _harness(tmp_path, first) as h:
        with pytest.raises(RuntimeError, match="connection lost"):
            await h.run("do the work")

    client = FlakyClient([[{"reply": "finished"}]])
    async with _harness(tmp_path, client) as h:
        res = await h.retry()
        with pytest.raises(NothingToRetryError):
            await h.retry()

    assert res.reply == "finished" and res.errors == []
    assert ran.read_text() == "x"
    session = client.sessions[0]
    assert session.prompts_received == [RETRY_PROMPT] and session.sources == ["system"]
    events = session.rpc.history.imported[0]
    assert events[0]["data"]["content"] == "do the work"
    assert events[-1]["data"]["success"] is True and "tool-finished" in events[-1]["data"]["result"]["content"]
    assert _user_texts(_disk(tmp_path)) == ["do the work"]


async def test_repeated_failures_stay_retryable_without_growing_history(tmp_path: Path) -> None:
    boom = [{"fail": RuntimeError("503")}]
    client = FlakyClient([list(boom), list(boom), list(boom), [{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        with pytest.raises(RuntimeError):
            await h.run("task")
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await h.retry()
        assert _disk(tmp_path) == [{"role": "user", "content": "task"}]
        assert (await h.retry()).reply == "ok"


async def test_failure_closes_only_incomplete_tool_calls(tmp_path: Path) -> None:
    class HalfDone(FlakyClient):
        async def create_session(self, **params: Any) -> FakeSession:
            sess = await super().create_session(**params)

            async def send(prompt: str, **_: Any) -> Any:
                calls = [{"toolCallId": c, "name": "bash", "arguments": {}} for c in ("done", "open")]
                sess._emit("assistant.message", {"content": "", "toolRequests": calls})
                sess._emit("tool.execution_complete", {"toolCallId": "done", "success": True, "result": {"content": "R"}})
                raise RuntimeError("dropped")

            sess.send_and_wait = send  # type: ignore[method-assign]
            return sess

    async with _harness(tmp_path, HalfDone([])) as h:
        with pytest.raises(RuntimeError):
            await h.run("task")
    results = {i["tool_call_id"]: i for i in _disk(tmp_path) if i["role"] == "tool"}
    assert results["done"]["content"] == "R" and results["done"]["success"] is True
    assert results["open"]["success"] is False


async def test_retry_is_refused_without_a_failed_turn(tmp_path: Path) -> None:
    async with _harness(tmp_path, FlakyClient([[{"reply": "ok"}]])) as h:
        with pytest.raises(NothingToRetryError):
            await h.retry()
        await h.run("hi")
        with pytest.raises(NothingToRetryError):
            await h.retry()


async def test_retry_is_refused_after_interrupt_and_after_budget_stop(tmp_path: Path) -> None:
    client = FlakyClient([[{"command": sh.sleep(30), "call_id": "slow"}]])
    async with _harness(tmp_path, client) as h:
        task = asyncio.ensure_future(h.run("slow"))
        async with asyncio.timeout(10):
            while not h.running_process_count():
                await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await h.cancel()
        with pytest.raises(NothingToRetryError):
            await h.retry()

    steps = [{"command": sh.echo(str(i)), "call_id": f"b{i}"} for i in range(4)]
    async with _harness(tmp_path, FlakyClient([steps]), max_turns=1) as h:
        assert (await h.run("budgeted")).budget_exceeded
        with pytest.raises(NothingToRetryError):
            await h.retry()


async def test_retry_recovers_a_turn_whose_process_died(tmp_path: Path) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
    items = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "", "tool_calls": [call]}]
    _seed(tmp_path, items, items)
    (tmp_path / "sess" / ".state" / "turn.json").write_text('{"status": "running"}', encoding="utf-8")
    client = FlakyClient([[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        assert (await h.retry()).reply == "ok"
    last = client.sessions[0].rpc.history.imported[0][-1]
    assert last["type"] == "tool.execution_complete" and last["data"]["success"] is False


async def test_soft_session_error_is_retryable(tmp_path: Path) -> None:
    client = FlakyClient([[], [{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        original = client.create_session

        async def create(**params: Any) -> Any:
            sess = await original(**params)
            if len(client.sessions) == 1:
                async def send(prompt: str, **_: Any) -> None:
                    sess._emit("session.error", {"message": "rate limited"})

                sess.send_and_wait = send
            return sess

        client.create_session = create  # type: ignore[method-assign]
        assert (await h.run("task")).terminal_error == "rate limited"
        assert (await h.retry()).reply == "ok"


async def test_new_prompt_supersedes_failed_turn(tmp_path: Path) -> None:
    client = FlakyClient([[{"fail": RuntimeError("503")}], [{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        with pytest.raises(RuntimeError):
            await h.run("first")
        assert (await h.run("second")).reply == "ok"
        with pytest.raises(NothingToRetryError):
            await h.retry()
    assert client.sessions[1].prompts_received == ["second"]


async def _crash_mid_turn(tmp_path: Path) -> None:
    """Die after native tool c1 finished and while c2 was still running."""
    h = _harness(tmp_path, FlakyClient([[]]))
    await h.start()
    h.transcript.record_prompt("task")
    h._set_turn_status("running")
    state = _TurnState(h)
    calls = [{"toolCallId": cid, "name": "deploy", "arguments": {}} for cid in ("c1", "c2")]
    state.on_event({"type": "assistant.message", "data": {"content": "", "toolRequests": calls}})
    state.on_event({"type": "tool.execution_complete",
                    "data": {"toolCallId": "c1", "success": True, "result": {"content": "deployed"}}})
    h._lock.release()


@pytest.mark.parametrize("edit", [None, "accepted", "rejected", "malformed"])
@pytest.mark.parametrize("how", ["retry", "run"])
async def test_calls_not_yet_in_transcript_survive_process_death(
    tmp_path: Path, how: str, edit: str | None
) -> None:
    await _crash_mid_turn(tmp_path)
    path = tmp_path / "sess" / "transcript.json"
    assert [i["role"] for i in _disk(tmp_path)] == ["user"]
    if edit:
        path.write_text("{broken" if edit == "malformed" else '{"items": [{"role": "user", "content": "edited"}]}',
                        encoding="utf-8")
    client = FlakyClient([[], [{"reply": "ok"}]], fail_import_on={0}) if edit == "rejected" else FlakyClient(
        [[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        res = await (h.retry() if how == "retry" else h.run("next"))

    assert res.reply == "ok"
    disk = _disk(tmp_path)
    assert disk[0]["content"] == ("edited" if edit == "accepted" else "task")
    results = {i["tool_call_id"]: (i["content"], i["success"]) for i in disk if i["role"] == "tool"}
    assert results == {"c1": ("deployed", True), "c2": ("[turn failed before completion]", False)}
    assert sum(1 for i in disk if i.get("tool_calls")) == 1
    imported = client.sessions[-1].rpc.history.imported[0]
    assert sum(e["type"] == "tool.execution_complete" for e in imported) == 2
    assert not h.transcript.unsaved_path.exists()


@pytest.mark.parametrize("after", [[], [{"role": "user", "content": "note"}]])
async def test_edit_keeping_one_of_two_calls_still_recovers_the_other(tmp_path: Path, after: list[Any]) -> None:
    await _crash_mid_turn(tmp_path)
    call = {"id": "c1", "type": "function", "function": {"name": "deploy", "arguments": "{}"}}
    edited = [{"role": "user", "content": "edited"}, {"role": "assistant", "content": "", "tool_calls": [call]}, *after]
    (tmp_path / "sess" / "transcript.json").write_text(json.dumps({"items": edited}), encoding="utf-8")
    async with _harness(tmp_path, FlakyClient([[{"reply": "ok"}]])) as h:
        await h.retry()
    shape = [[c["id"] for c in i.get("tool_calls") or []] or i.get("tool_call_id") or i["role"] for i in _disk(tmp_path)]
    if after:
        assert shape == ["user", ["c1"], "user", "c1", ["c2"], "c2", "assistant"]
    else:
        assert shape == ["user", ["c1", "c2"], "c1", "c2", "assistant"]


async def test_running_call_survives_crash_after_its_command_edited_the_transcript(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path / "sess")
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
    store.append_user("task")
    store.append_assistant("", [call])
    store.save()
    (tmp_path / "sess" / ".state" / "turn.json").write_text('{"status": "running"}', encoding="utf-8")
    store.path.write_text('{"items": [{"role": "user", "content": "pruned"}]}', encoding="utf-8")
    async with _harness(tmp_path, FlakyClient([[{"reply": "ok"}]])) as h:
        await h.retry()
        assert not h.transcript.unsaved_path.exists()
    disk = _disk(tmp_path)
    assert [i["role"] for i in disk] == ["user", "assistant", "tool", "assistant"]
    assert disk[0]["content"] == "pruned" and disk[2]["success"] is False


async def test_leftover_unsaved_items_are_not_added_twice(tmp_path: Path) -> None:
    await _crash_mid_turn(tmp_path)
    unsaved = tmp_path / "sess" / ".state" / "transcript.unsaved.json"
    tail = json.loads(unsaved.read_text(encoding="utf-8"))["items"]
    items = [{"role": "user", "content": "task"}, *tail]
    for name in ("transcript.json", ".state/transcript.last_good.json"):
        (tmp_path / "sess" / name).write_text(json.dumps({"items": items}), encoding="utf-8")
    async with _harness(tmp_path, FlakyClient([[{"reply": "ok"}]])) as h:
        await h.retry()
    assert [i["role"] for i in _disk(tmp_path)] == ["user", "assistant", "tool", "tool", "assistant"]


async def test_new_prompt_after_process_died_closes_unfinished_tool_call(tmp_path: Path) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
    items = [Q, {"role": "assistant", "content": "", "tool_calls": [call]}]
    _seed(tmp_path, items, items)
    (tmp_path / "sess" / ".state" / "turn.json").write_text('{"status": "running"}', encoding="utf-8")
    client = FlakyClient([[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        assert (await h.run("something else")).reply == "ok"

    assert client.sessions[0].rpc.history.imported[0][-1]["type"] == "tool.execution_complete"
    disk = _disk(tmp_path)
    assert [i["role"] for i in disk] == ["user", "assistant", "tool", "user", "assistant"]
    assert disk[2]["tool_call_id"] == "c1" and disk[2]["success"] is False


# --- surfaces ---------------------------------------------------------------


async def test_repl_survives_failed_turn_and_retries(tmp_path: Path) -> None:
    client = FlakyClient([[{"fail": RuntimeError("503")}], [{"reply": "ok"}]])
    buf = io.StringIO()
    console = Console(file=buf, width=200)
    async with _harness(tmp_path, client) as h:
        await run_repl_turn(h, None, out=console, err=console)
        assert "No failed turn" in buf.getvalue()
        await run_repl_turn(h, "task", out=console, err=console)
        assert "503" in buf.getvalue() and "/retry" in buf.getvalue()
        await run_repl_turn(h, None, out=console, err=console)
    assert client.sessions[1].prompts_received == [RETRY_PROMPT]


@pytest.mark.parametrize("selector", ["--resume", "-c"])
@pytest.mark.parametrize("fmt", ["--json", "--stream-json"])
def test_cli_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                   selector: str, fmt: str) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HAMMER_HOME", str(tmp_path / "home"))

    def last_payload() -> dict[str, Any]:
        text = capsys.readouterr().out
        return json.loads(text.splitlines()[-1] if fmt == "--stream-json" else text)

    _patch_cli_harness(monkeypatch, FlakyClient([[{"fail": RuntimeError("503")}], [{"reply": "ok"}]]))
    assert _run_main(["-p", "task", fmt]) == 1
    sid = Path(last_payload()["session_dir"]).name
    pick = ["--resume", sid] if selector == "--resume" else ["-c"]
    assert _run_main([*pick, "--retry", fmt]) == 0
    assert last_payload()["reply"] == "ok"
    assert _run_main([*pick, "--retry", fmt]) == 1
    failure = last_payload()
    assert failure["ok"] is False and "No failed turn" in failure["error"]


@pytest.mark.parametrize("argv", [["--retry"], ["-c", "--retry", "-p", "x"], ["-c", "--retry", "models"]])
def test_cli_retry_rejects_unclear_usage(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert _run_main(argv) == 2
    assert "--retry" in capsys.readouterr().err


@pytest.mark.parametrize(("retry_args", "expected"), [([], "gpt-a"), (["--model", "gpt-b"], "gpt-b")])
def test_cli_retry_keeps_the_failed_turns_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry_args: list[str], expected: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HAMMER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HAMMER_MODEL", "gpt-default")
    fail = [{"fail": RuntimeError("503")}]
    client = FlakyClient([fail, fail, [{"reply": "ok"}]])
    _patch_cli_harness(monkeypatch, client)
    assert _run_main(["-p", "task", "--model", "gpt-a"]) == 1
    assert _run_main(["-c", "--retry", *retry_args]) == 1
    assert _run_main(["-c", "--retry"]) == 0
    assert [s.params["model"] for s in client.sessions] == ["gpt-a", expected, expected]


@pytest.mark.parametrize("picked", [None, "gpt-b"])
async def test_retry_model_after_reopening_and_switching(tmp_path: Path, picked: str | None) -> None:
    client = FlakyClient([[{"fail": RuntimeError("503")}], [{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        await h.set_model("gpt-a")
        with pytest.raises(RuntimeError):
            await h.run("task")
    async with _harness(tmp_path, client) as h:
        h.reuse_failed_model = True
        if picked:
            await h.set_model(picked)
        await h.retry()
    assert client.sessions[1].params["model"] == (picked or "gpt-a")


async def test_retry_without_a_recorded_model_uses_the_configured_one(tmp_path: Path) -> None:
    _seed(tmp_path, [Q], [Q])
    (tmp_path / "sess" / ".state" / "turn.json").write_text('{"status": "failed"}', encoding="utf-8")
    client = FlakyClient([[{"reply": "ok"}]])
    async with _harness(tmp_path, client) as h:
        h.reuse_failed_model = True
        await h.retry()
    assert client.sessions[0].params["model"] == "auto"
