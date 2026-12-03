# Copyright 2026 RKenzo
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ChatClaudeCode provider with a simulated ``claude`` CLI (no process is spawned)."""

import asyncio
import json
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel
import pytest

from artemis.llm import claude_code
from artemis.llm.claude_code import ChatClaudeCode, ClaudeCodeError, claude_cli_status
from artemis.llm.google.usage import usage_from_message
from artemis.llm.reliability import FailureCategory, classify_failure
from artemis.llm.router import ModelEndpoint, ModelFactory, ModelProvider
from artemis.services.token_meter import extract_usage, format_session_summary, get_meter

FAKE_BIN = "/fake/bin/claude"


class TapArgs(BaseModel):
    """Tap a screen coordinate."""

    x: int
    y: int


class Verdict(BaseModel):
    """Final verdict."""

    ok: bool
    reason: str


def _jsonl(*events: dict) -> bytes:
    return ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")


def _init(source: str = "none") -> dict:
    return {"type": "system", "subtype": "init", "apiKeySource": source}


def _result(**fields) -> dict:
    base = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "stop_reason": "end_turn",
        "result": "done",
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 3},
    }
    base.update(fields)
    return base


def _structured(text: str, calls: list[dict]) -> dict:
    return _result(structured_output={"text": text, "tool_calls": calls})


@pytest.fixture(autouse=True)
def _cli(monkeypatch):
    monkeypatch.delenv("ARTEMIS_FAKE_LLM", raising=False)
    monkeypatch.delenv("ARTEMIS_CLAUDE_CODE_USE_API_KEY", raising=False)
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: FAKE_BIN)
    ModelFactory._cache.clear()
    yield
    ModelFactory._cache.clear()


@pytest.fixture
def run_cli(monkeypatch):
    """Patch ``subprocess.run`` to return ``stdout`` and record the call.

    The system prompt file only lives during the call, so its path, text and mode are
    captured inside the fake.
    """
    calls: list[dict] = []

    def install(stdout: bytes, stderr: bytes = b""):
        def fake_run(cmd, **kwargs):
            path = Path(cmd[cmd.index("--system-prompt-file") + 1])
            calls.append(
                {
                    "cmd": cmd,
                    "system_path": path,
                    "system": path.read_text(encoding="utf-8"),
                    "system_mode": stat.S_IMODE(path.stat().st_mode),
                    **kwargs,
                }
            )
            return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)

        monkeypatch.setattr(claude_code.subprocess, "run", fake_run)
        return calls

    return install


def _stdin(call: dict) -> dict:
    return json.loads(call["input"].decode("utf-8"))


def _schema(cmd: list[str]) -> dict:
    return json.loads(cmd[cmd.index("--json-schema") + 1])


def test_bind_tools_returns_tool_calls_and_passes_enum_schema(run_cli):
    calls = run_cli(
        _jsonl(_init(), _structured("tapping", [{"name": "TapArgs", "args": {"x": 1, "y": 2}}]))
    )

    msg = (
        ChatClaudeCode(model="sonnet")
        .bind_tools([TapArgs], tool_choice="any")
        .invoke([SystemMessage("be precise"), HumanMessage("tap the button")])
    )

    assert msg.content == "tapping"
    assert msg.tool_calls[0]["name"] == "TapArgs"
    assert msg.tool_calls[0]["args"] == {"x": 1, "y": 2}
    assert msg.tool_calls[0]["id"].startswith("cc-")
    assert msg.usage_metadata == {
        "input_tokens": 15,
        "output_tokens": 3,
        "total_tokens": 18,
        "input_token_details": {"cache_read": 5, "cache_creation": 0},
    }
    cmd = calls[0]["cmd"]
    assert cmd[0] == FAKE_BIN
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert "--no-session-persistence" in cmd
    schema = _schema(cmd)
    tool_calls = schema["properties"]["tool_calls"]
    assert tool_calls["items"]["properties"]["name"]["enum"] == ["TapArgs"]
    assert tool_calls["minItems"] == 1
    system = calls[0]["system"]
    assert system.startswith("be precise")
    assert '"name": "TapArgs"' in system


@pytest.mark.parametrize("tool_names", [[], ["TapArgs"]])
def test_usage_reports_cache_details_and_logs_duration(monkeypatch, tool_names):
    usage = {
        "input_tokens": 10,
        "cache_read_input_tokens": 5,
        "cache_creation_input_tokens": 7,
        "output_tokens": 3,
    }
    fields = {"usage": usage, "duration_api_ms": 2500, "duration_ms": 2700}
    result = (
        _structured("", [{"name": "TapArgs", "args": {"x": 1, "y": 2}}])
        if tool_names
        else _result()
    )
    result.update(fields)
    fake_logger = Mock()
    monkeypatch.setattr(claude_code, "logger", fake_logger)

    msg = ChatClaudeCode()._parse_output(_jsonl(_init(), result).decode(), tool_names)

    assert msg.usage_metadata["input_tokens"] == 22
    assert msg.usage_metadata["input_token_details"] == {"cache_read": 5, "cache_creation": 7}
    assert usage_from_message(msg)["cached_tokens"] == 5
    logged = " ".join(str(c.args[0]) for c in fake_logger.info.call_args_list)
    assert "duration_api_ms=2500" in logged
    assert "cache_read=5" in logged
    assert "cache_creation=7" in logged


def test_session_usage_summary_shows_claude_code_cache():
    msg = ChatClaudeCode()._parse_output(_jsonl(_init(), _result()).decode(), [])
    session_id = uuid4()

    get_meter(session_id).record(extract_usage(msg))

    assert "15 prompt tokens, 5 cached (cached_ratio=0.333" in format_session_summary(session_id)


def test_with_structured_output_returns_pydantic_instance(run_cli):
    run_cli(
        _jsonl(
            _init(), _structured("", [{"name": "Verdict", "args": {"ok": True, "reason": "fine"}}])
        )
    )

    verdict = ChatClaudeCode().with_structured_output(Verdict).invoke("judge it")

    assert verdict == Verdict(ok=True, reason="fine")


def test_data_url_image_becomes_base64_block_in_place(run_cli):
    calls = run_cli(_jsonl(_init(), _result(result="ok")))
    content = [
        {"type": "text", "text": "before"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
        {"type": "text", "text": "after"},
    ]

    ChatClaudeCode().invoke([HumanMessage(content=content)])

    blocks = _stdin(calls[0])["message"]["content"]
    assert [b["type"] for b in blocks] == ["text", "image", "text"]
    assert blocks[0]["text"].endswith("before")
    assert blocks[1]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}
    assert blocks[2]["text"] == "after"


def test_remote_image_url_is_rejected_as_bad_request(run_cli):
    run_cli(_jsonl(_init(), _result()))
    content = [{"type": "image_url", "image_url": "https://example.com/a.png"}]

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode().invoke([HumanMessage(content=content)])

    assert err.value.status_code == 400


def test_system_prompt_goes_through_private_temp_file_not_argv(run_cli):
    calls = run_cli(_jsonl(_init(), _result()))

    ChatClaudeCode().invoke([SystemMessage("login joao password S3cr3t!"), HumanMessage("go")])

    call = calls[0]
    assert "--system-prompt" not in call["cmd"]
    assert not any("S3cr3t!" in arg for arg in call["cmd"])
    assert call["system"] == "login joao password S3cr3t!"
    if sys.platform != "win32":
        assert call["system_mode"] == 0o600
    assert not call["system_path"].exists()


@pytest.mark.parametrize("part_type", ["audio", "video", "file", "media"])
def test_unsupported_media_part_is_rejected_as_bad_request(run_cli, part_type):
    calls = run_cli(_jsonl(_init(), _result()))
    content = [
        {"type": "text", "text": "summarize the audio"},
        {"type": part_type, "base64": "QUJD", "mime_type": "audio/mpeg"},
    ]

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode().invoke([HumanMessage(content=content)])

    assert err.value.status_code == 400
    assert part_type in str(err.value)
    assert calls == []


def test_history_with_tool_calls_and_tool_results_is_serialized(run_cli):
    calls = run_cli(_jsonl(_init(), _result(result="next")))
    history = [
        HumanMessage("open settings"),
        AIMessage(content="", tool_calls=[{"name": "tap", "args": {"x": 3}, "id": "call-1"}]),
        ToolMessage(content="tapped", tool_call_id="call-1"),
    ]

    ChatClaudeCode().invoke(history)

    blocks = _stdin(calls[0])["message"]["content"]
    text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
    assert text.index("[user]") < text.index("[assistant]") < text.index("[tool result call-1]")
    assert '"name": "tap"' in text and '"id": "call-1"' in text
    assert "tapped" in text


def test_each_message_gets_its_own_text_block(run_cli):
    calls = run_cli(_jsonl(_init(), _result(result="next")))
    history = [
        HumanMessage("open settings"),
        AIMessage(content="", tool_calls=[{"name": "tap", "args": {"x": 3}, "id": "call-1"}]),
        ToolMessage(content="tapped", tool_call_id="call-1"),
    ]

    ChatClaudeCode().invoke(history)

    blocks = _stdin(calls[0])["message"]["content"]
    assert [b["type"] for b in blocks] == ["text", "text", "text"]
    assert blocks[0]["text"].startswith("[user]")
    assert blocks[1]["text"].startswith("[assistant]")
    assert blocks[2]["text"].startswith("[tool result call-1]")


def _observation(label):
    return HumanMessage(
        content=[
            {"type": "text", "text": f"# CURRENT OBSERVATION {label}"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
            {"type": "text", "text": "--- Visible UI Elements ---\n[1] Settings"},
        ]
    )


def _content_blocks(payload: bytes) -> list[dict]:
    return json.loads(payload.decode("utf-8"))["message"]["content"]


def test_payload_is_block_prefix_of_the_next_call():
    model = ChatClaudeCode()
    history = [SystemMessage("static"), HumanMessage("open settings"), _observation("[T+00:01]")]
    following = [
        *history,
        AIMessage(content="r", tool_calls=[{"name": "tap", "args": {"x": 3}, "id": "call-1"}]),
        ToolMessage(content="tapped", tool_call_id="call-1"),
        _observation("[T+00:05]"),
    ]

    first = _content_blocks(model._stdin_payload(history))
    second = _content_blocks(model._stdin_payload(following))

    assert len(second) > len(first)
    assert second[: len(first)] == first


def test_refusal_raises_and_falls_back():
    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(
            _jsonl(
                _init(),
                {"type": "assistant", "message": {"stop_reason": "refusal"}},
                _result(stop_reason="refusal", is_error=False),
            ).decode(),
            [],
        )

    assert "refusal" in str(err.value)
    assert classify_failure(err.value).should_fallback is True


def test_rate_limit_is_classified_as_rate_limit():
    stdout = _jsonl(
        _init(),
        {"type": "assistant", "error": "rate_limit", "message": {"stop_reason": None}},
        _result(is_error=True, api_error_status=429, result="limit reached"),
    ).decode()

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(stdout, [])

    assert err.value.status_code == 429
    assert classify_failure(err.value).category is FailureCategory.RATE_LIMIT


def test_authentication_failure_points_to_login():
    stdout = _jsonl(
        _init(),
        {"type": "assistant", "error": "authentication_failed", "message": {}},
        _result(is_error=True, result="Invalid API key · Please run /login"),
    ).decode()

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(stdout, [])

    assert err.value.status_code == 401
    assert "claude auth login" in str(err.value)


def test_other_cli_error_keeps_status_and_detail():
    stdout = _jsonl(
        _init(), _result(is_error=True, api_error_status=400, result="Credit balance is too low")
    ).decode()

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(stdout, [])

    assert err.value.status_code == 400
    assert "Credit balance" in str(err.value)


def test_missing_result_line_is_provider_unavailable():
    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(_jsonl(_init()).decode(), [], "boom")

    assert err.value.status_code == 502
    assert "boom" in str(err.value)


def test_missing_cli_raises_clear_auth_error(monkeypatch):
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: None)

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode().invoke("hi")

    assert err.value.status_code == 401
    assert "not found on PATH" in str(err.value)
    assert classify_failure(err.value).category is FailureCategory.AUTHENTICATION


@pytest.mark.asyncio
async def test_async_timeout_kills_the_process(monkeypatch):
    killed: list[bool] = []

    class SlowProcess:
        returncode = None

        async def communicate(self, payload):
            await asyncio.sleep(10)

        def kill(self):
            killed.append(True)

        async def wait(self):
            self.returncode = -9
            return -9

    system_files: list[Path] = []

    async def fake_exec(*cmd, **kwargs):
        system_files.append(Path(cmd[cmd.index("--system-prompt-file") + 1]))
        return SlowProcess()

    monkeypatch.setattr(claude_code.asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(TimeoutError):
        await ChatClaudeCode(timeout=0.05).ainvoke("hi")

    assert killed == [True]
    assert not system_files[0].exists()


@pytest.mark.asyncio
async def test_async_call_parses_stdout(monkeypatch):
    class DoneProcess:
        returncode = 0

        async def communicate(self, payload):
            return _jsonl(_init(), _result(result="async ok")), b""

    async def fake_exec(*cmd, **kwargs):
        return DoneProcess()

    monkeypatch.setattr(claude_code.asyncio, "create_subprocess_exec", fake_exec)

    msg = await ChatClaudeCode().ainvoke("hi")

    assert msg.content == "async ok"


@pytest.mark.asyncio
async def test_parallel_calls_spawn_one_process_each(monkeypatch):
    """Parallel object-detector searches on one shared model spawn N independent processes."""
    spawned: list[int] = []

    class DoneProcess:
        returncode = 0

        async def communicate(self, payload):
            await asyncio.sleep(0.01)
            return _jsonl(_init(), _result(result="ok")), b""

    async def fake_exec(*cmd, **kwargs):
        spawned.append(1)
        return DoneProcess()

    monkeypatch.setattr(claude_code.asyncio, "create_subprocess_exec", fake_exec)
    model = ChatClaudeCode()

    replies = await asyncio.gather(*(model.ainvoke("hi") for _ in range(4)))

    assert len(spawned) == 4
    assert [r.content for r in replies] == ["ok"] * 4


def test_api_key_source_other_than_none_is_rejected():
    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(_jsonl(_init("ANTHROPIC_API_KEY"), _result()).decode(), [])

    assert err.value.status_code == 401


def test_child_env_drops_api_key_and_disables_nonessential_traffic(run_cli, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    calls = run_cli(_jsonl(_init(), _result()))

    ChatClaudeCode().invoke("hi")

    env = calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


def test_api_key_opt_in_passes_key_and_accepts_api_key_source(run_cli, monkeypatch):
    monkeypatch.setenv("ARTEMIS_CLAUDE_CODE_USE_API_KEY", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    calls = run_cli(_jsonl(_init("ANTHROPIC_API_KEY"), _result(result="ok")))

    assert ChatClaudeCode().invoke("hi").content == "ok"

    env = calls[0]["env"]
    assert env["ANTHROPIC_API_KEY"] == "sk-test-key"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


@pytest.mark.parametrize("value", ["0", "true", "yes", ""])
def test_api_key_opt_in_requires_exactly_one(run_cli, monkeypatch, value):
    monkeypatch.setenv("ARTEMIS_CLAUDE_CODE_USE_API_KEY", value)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    calls = run_cli(_jsonl(_init(), _result()))

    ChatClaudeCode().invoke("hi")

    assert "ANTHROPIC_API_KEY" not in calls[0]["env"]


def test_tool_name_outside_enum_is_rejected():
    stdout = _jsonl(_init(), _structured("", [{"name": "rm_rf", "args": {}}])).decode()

    with pytest.raises(ClaudeCodeError) as err:
        ChatClaudeCode()._parse_output(stdout, ["TapArgs"])

    assert err.value.status_code == 502


def test_plain_call_has_no_json_schema(run_cli):
    calls = run_cli(_jsonl(_init(), _result(result="plain")))

    msg = ChatClaudeCode().invoke("hi")

    assert msg.content == "plain"
    assert "--json-schema" not in calls[0]["cmd"]


def test_sync_timeout_becomes_timeout_error(monkeypatch):
    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(claude_code.subprocess, "run", fake_run)

    with pytest.raises(TimeoutError):
        ChatClaudeCode(timeout=1).invoke("hi")


@pytest.mark.parametrize("value", ["claude-code", "claude_code", "Claude_Code"])
def test_provider_string_maps_to_claude_code(value):
    assert ModelProvider.from_string(value) is ModelProvider.CLAUDE_CODE


def test_claude_alias_still_maps_to_anthropic():
    assert ModelProvider.from_string("claude") is ModelProvider.ANTHROPIC


def test_factory_creates_claude_code_model():
    model = ModelFactory.create_model(
        ModelEndpoint(provider="claude_code", model_name="haiku", timeout_seconds=42)
    )

    assert isinstance(model, ChatClaudeCode)
    assert model.model == "haiku"
    assert model.timeout == 42


def _auth_status(monkeypatch, payload: dict):
    def fake_run(cmd, **kwargs):
        assert cmd[1:] == ["auth", "status", "--json"]
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)

    monkeypatch.setattr(claude_code.subprocess, "run", fake_run)


def test_cli_status_logged_in_hides_account_details(monkeypatch):
    _auth_status(
        monkeypatch,
        {"loggedIn": True, "authMethod": "claude.ai", "email": "x@y.z", "orgName": "Acme"},
    )

    ok, message = claude_cli_status()

    assert ok is True
    assert "claude.ai" in message
    assert "x@y.z" not in message and "Acme" not in message


def test_cli_status_logged_out(monkeypatch):
    _auth_status(monkeypatch, {"loggedIn": False, "email": "x@y.z"})

    ok, message = claude_cli_status()

    assert ok is False
    assert "claude auth login" in message
    assert "x@y.z" not in message


def test_cli_status_missing_binary(monkeypatch):
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: None)

    assert claude_cli_status() == (False, "Claude Code CLI 'claude' not found on PATH")
