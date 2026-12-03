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

"""Chat model backed by the local Claude Code CLI (``claude -p``).

Every call spawns one ``claude -p`` process. By default only a Claude subscription login
is accepted: any other ``apiKeySource`` (an API key or a Console account) fails with 401,
and ``ANTHROPIC_API_KEY`` is dropped from the child environment. With
``ARTEMIS_CLAUDE_CODE_USE_API_KEY=1`` any ``claude`` login is accepted (a Console account is
billed on the Anthropic API) and ``ANTHROPIC_API_KEY`` is kept, so billing and rate limits
belong to the Console organization that owns the key; without the key, runs stay on the
subscription. The conversation travels on stdin as a single stream-json user message
with one text block per message (images as base64 blocks) and the answer is read from
the stream-json ``result`` line. Tool calling is emulated
with ``--json-schema``: the bound tool catalog goes into the system prompt and
the model answers ``{text, tool_calls[{name, args}]}``, which is re-validated
here before becoming ``AIMessage.tool_calls``. ``with_structured_output`` comes
from LangChain's default implementation over ``bind_tools``. Usage reports the prompt
cache in ``input_token_details`` and each call logs its ``duration_api_ms``.

Failures raise ``ClaudeCodeError`` carrying an HTTP-like ``status_code`` so
``artemis.llm.reliability.classify_failure`` picks retry/fallback correctly.
"""

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

CLAUDE_BINARY = "claude"
API_KEY_OPT_IN_ENV = "ARTEMIS_CLAUDE_CODE_USE_API_KEY"

_BASE_ARGS = [
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--setting-sources",
    "",
    "--tools",
    "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--no-session-persistence",
]

CLI_NOT_FOUND_MESSAGE = f"Claude Code CLI '{CLAUDE_BINARY}' not found on PATH"
CLI_NOT_LOGGED_IN_MESSAGE = "Claude Code CLI is not logged in; run `claude auth login`"

_FORCED_TOOL_CHOICES = ("any", "required")

_SUPPORTED_PART_TYPES = ("text", "image", "image_url")


class ClaudeCodeError(Exception):
    """Failure of a ``claude -p`` call, with an HTTP-like ``status_code``."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def api_key_opted_in() -> bool:
    """Whether ``ARTEMIS_CLAUDE_CODE_USE_API_KEY`` is exactly ``"1"`` (accept any ``claude`` login)."""
    return os.environ.get(API_KEY_OPT_IN_ENV) == "1"


def _child_env() -> dict[str, str]:
    """Environment for the CLI.

    ``ANTHROPIC_API_KEY`` is dropped so the subscription wins, unless the operator
    opted into API billing with ``ARTEMIS_CLAUDE_CODE_USE_API_KEY=1``.
    """
    keep_key = api_key_opted_in()
    env = {k: v for k, v in os.environ.items() if keep_key or k != "ANTHROPIC_API_KEY"}
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def claude_cli_status(timeout: float = 10.0) -> tuple[bool, str]:
    """Return ``(ok, message)`` for the CLI being on PATH and logged in.

    Only ``loggedIn`` and ``authMethod`` are read from ``claude auth status``;
    account details (email, organization) are never logged nor returned.
    """
    binary = shutil.which(CLAUDE_BINARY)
    if binary is None:
        return False, CLI_NOT_FOUND_MESSAGE
    try:
        proc = subprocess.run(
            [binary, "auth", "status", "--json"],
            capture_output=True,
            timeout=timeout,
            env=_child_env(),
            text=True,
            encoding="utf-8",
        )
        data = json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return False, f"Could not read Claude Code CLI login status ({type(exc).__name__})"
    if isinstance(data, dict) and data.get("loggedIn"):
        return True, f"Claude Code CLI logged in ({data.get('authMethod') or 'unknown'})"
    return False, CLI_NOT_LOGGED_IN_MESSAGE


def _content_parts(content: Any) -> list[Any]:
    return [content] if isinstance(content, str) else list(content or [])


def _image_block(part: dict) -> dict | None:
    """Convert a LangChain image content part into an Anthropic base64 block."""
    kind = part.get("type")
    if kind == "image_url":
        url = part.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        url = str(url or "")
        if not url.startswith("data:") or ";base64," not in url:
            raise ClaudeCodeError(
                "Claude Code provider only accepts base64 data-URL images", status_code=400
            )
        header, data = url.split(",", 1)
        media_type = header[len("data:") :].split(";", 1)[0] or "image/png"
        return _base64_image(media_type, data)
    if kind != "image":
        return None
    source = part.get("source")
    if isinstance(source, dict) and source.get("type") == "base64":
        return _base64_image(source.get("media_type") or "image/png", source.get("data") or "")
    data = part.get("base64") or (part.get("data") if part.get("source_type") == "base64" else None)
    if not data:
        raise ClaudeCodeError("Claude Code provider only accepts base64 images", status_code=400)
    return _base64_image(part.get("mime_type") or "image/png", data)


def _base64_image(media_type: str, data: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def _part_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, dict) and part.get("type") == "text":
        return str(part.get("text") or "")
    return ""


def _label(message: BaseMessage) -> str:
    if isinstance(message, HumanMessage):
        return "[user]"
    if isinstance(message, AIMessage):
        return "[assistant]"
    if isinstance(message, ToolMessage):
        return f"[tool result {message.tool_call_id}]"
    return f"[{message.type}]"


def _tool_spec(tool: dict) -> dict:
    fn = tool.get("function", tool)
    return {
        "name": fn.get("name"),
        "description": fn.get("description", ""),
        "parameters": fn.get("parameters", {}),
    }


def _forces_tool(tool_choice: Any, names: list[str]) -> bool:
    if tool_choice is True or tool_choice in _FORCED_TOOL_CHOICES:
        return True
    if isinstance(tool_choice, str):
        return tool_choice in names
    if isinstance(tool_choice, dict):
        return tool_choice.get("type") in ("function", "tool", "any")
    return False


class ChatClaudeCode(BaseChatModel):
    """LangChain chat model that runs one ``claude -p`` process per call."""

    model: str = "sonnet"
    timeout: float = 60.0

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        return self.bind(
            tools=[convert_to_openai_tool(t) for t in tools],
            tool_choice=tool_choice,
            **kwargs,
        )

    def _build_command(self, system_file: str, tools: list[dict], tool_choice: Any) -> list[str]:
        binary = shutil.which(CLAUDE_BINARY)
        if binary is None:
            raise ClaudeCodeError(CLI_NOT_FOUND_MESSAGE, status_code=401)
        cmd = [binary, *_BASE_ARGS, "--model", self.model, "--system-prompt-file", system_file]
        if tools:
            names = [_tool_spec(t)["name"] for t in tools]
            calls: dict[str, Any] = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"enum": names}, "args": {"type": "object"}},
                    "required": ["name", "args"],
                },
            }
            if _forces_tool(tool_choice, names):
                calls["minItems"] = 1
            schema = {
                "type": "object",
                "properties": {"text": {"type": "string"}, "tool_calls": calls},
                "required": ["text", "tool_calls"],
            }
            cmd += ["--json-schema", json.dumps(schema)]
        return cmd

    def _system_prompt(self, messages: list[BaseMessage], tools: list[dict]) -> str:
        parts = [
            "".join(_part_text(p) for p in _content_parts(m.content))
            for m in messages
            if isinstance(m, SystemMessage)
        ]
        if tools:
            catalog = json.dumps([_tool_spec(t) for t in tools], ensure_ascii=False)
            parts.append(
                "These tools are not directly callable; you request them only through your"
                " structured answer:\n"
                f"{catalog}\n"
                "Answer only with the required JSON schema: put any prose in `text` and each"
                " tool call in `tool_calls` as {name, args}, where `args` must be valid for"
                " that tool's parameters."
            )
        return "\n\n".join(p for p in parts if p)

    def _stdin_payload(self, messages: list[BaseMessage]) -> bytes:
        """One text block per message (an image splits it in place), so a call's payload is a
        block-aligned prefix of the next call's whenever the history is unchanged and the CLI
        prompt cache can read it.
        """
        blocks: list[dict] = []
        pending: list[str] = []

        def flush() -> None:
            text = "".join(pending).strip()
            pending.clear()
            if text:
                blocks.append({"type": "text", "text": text})

        for message in messages:
            if isinstance(message, SystemMessage):
                continue
            pending.append(f"\n\n{_label(message)}\n")
            for part in _content_parts(message.content):
                if isinstance(part, dict) and part.get("type") not in _SUPPORTED_PART_TYPES:
                    raise ClaudeCodeError(
                        f"Claude Code provider does not accept {part.get('type')} content",
                        status_code=400,
                    )
                image = _image_block(part) if isinstance(part, dict) else None
                if image is None:
                    pending.append(_part_text(part))
                else:
                    flush()
                    blocks.append(image)
            if isinstance(message, AIMessage) and message.tool_calls:
                calls = [
                    {"name": c["name"], "args": c["args"], "id": c.get("id")}
                    for c in message.tool_calls
                ]
                pending.append(f"\ntool_calls: {json.dumps(calls, ensure_ascii=False)}")
            flush()
        if not blocks:
            blocks.append({"type": "text", "text": "(empty)"})
        line = {"type": "user", "message": {"role": "user", "content": blocks}}
        return (json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8")

    def _parse_output(self, stdout: str, tool_names: list[str], stderr: str = "") -> AIMessage:
        api_key_source = None
        stop_reasons: list[Any] = []
        errors: list[str] = []
        result: dict | None = None
        for raw in stdout.splitlines():
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                api_key_source = event.get("apiKeySource")
            elif kind == "assistant":
                stop_reasons.append((event.get("message") or {}).get("stop_reason"))
                if event.get("error"):
                    errors.append(str(event["error"]))
            elif kind == "result":
                result = event

        if api_key_source not in (None, "none") and not api_key_opted_in():
            raise ClaudeCodeError(
                f"Claude Code authenticated with apiKeySource={api_key_source!r} instead of"
                " the subscription; remove the API key from its environment/settings,"
                f" or set {API_KEY_OPT_IN_ENV}=1 to accept it (billed on the Anthropic API)",
                status_code=401,
            )
        result_data = result or {}
        stop_reasons.append(result_data.get("stop_reason"))
        if "refusal" in stop_reasons:
            raise ClaudeCodeError("Claude Code refused the request (stop_reason=refusal)")
        status = result_data.get("api_error_status")
        if status == 429 or "rate_limit" in errors:
            raise ClaudeCodeError("Claude Code rate limit (429)", status_code=429)
        detail = str(result_data.get("result") or "; ".join(errors) or "")
        failed = bool(result_data.get("is_error")) or bool(errors)
        if (
            status in (401, 403)
            or "authentication_failed" in errors
            or (failed and "login" in detail.lower())
        ):
            raise ClaudeCodeError(CLI_NOT_LOGGED_IN_MESSAGE, status_code=401)
        if failed:
            raise ClaudeCodeError(
                (detail or "Claude Code returned an error")[:500], status_code=status
            )
        if result is None:
            hint = f": {stderr.strip()[:500]}" if stderr.strip() else ""
            raise ClaudeCodeError(f"Claude Code produced no result{hint}", status_code=502)

        usage = result.get("usage") or {}
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_creation = int(usage.get("cache_creation_input_tokens") or 0)
        input_tokens = int(usage.get("input_tokens") or 0) + cache_read + cache_creation
        output_tokens = int(usage.get("output_tokens") or 0)
        usage_metadata = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_token_details": {"cache_read": cache_read, "cache_creation": cache_creation},
        }
        logger.info(
            f"Claude Code call ({self.model}): duration_api_ms={result.get('duration_api_ms')}"
            f" duration_ms={result.get('duration_ms')} input_tokens={input_tokens}"
            f" cache_read={cache_read} cache_creation={cache_creation} output_tokens={output_tokens}"
        )
        if not tool_names:
            return AIMessage(content=str(result.get("result") or ""), usage_metadata=usage_metadata)

        structured = result.get("structured_output")
        if isinstance(structured, str):
            try:
                structured = json.loads(structured)
            except ValueError:
                structured = None
        if not isinstance(structured, dict):
            structured = {}
        calls = structured.get("tool_calls")
        if not isinstance(calls, list) or not all(
            isinstance(c, dict) and c.get("name") in tool_names and isinstance(c.get("args"), dict)
            for c in calls
        ):
            raise ClaudeCodeError(
                f"Claude Code returned an invalid tool-call payload: {str(structured)[:300]}",
                status_code=502,
            )
        return AIMessage(
            content=str(structured.get("text") or ""),
            tool_calls=[
                {"name": c["name"], "args": c["args"], "id": f"cc-{uuid4().hex[:12]}"}
                for c in calls
            ],
            usage_metadata=usage_metadata,
        )

    @contextlib.contextmanager
    def _prepare(
        self, messages: list[BaseMessage], kwargs: dict
    ) -> Iterator[tuple[list[str], bytes, list[str]]]:
        """Yield ``(cmd, stdin, tool_names)`` with the system prompt in a private temp file.

        The system prompt carries the task goal (possibly credentials), so it never goes
        on the argv, which other local users can read; the file is created 0600 by
        ``tempfile`` and removed once the call ends.
        """
        tools = list(kwargs.get("tools") or [])
        payload = self._stdin_payload(messages)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", prefix="artemis-claude-", suffix=".txt", delete=False
        ) as handle:
            handle.write(self._system_prompt(messages, tools))
        try:
            cmd = self._build_command(handle.name, tools, kwargs.get("tool_choice"))
            yield cmd, payload, [_tool_spec(t)["name"] for t in tools]
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(handle.name)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        with self._prepare(messages, kwargs) as (cmd, payload, tool_names):
            try:
                proc = subprocess.run(
                    cmd,
                    input=payload,
                    capture_output=True,
                    timeout=self.timeout,
                    env=_child_env(),
                    cwd=tempfile.gettempdir(),
                )
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"Claude Code call timed out after {self.timeout}s") from None
            except FileNotFoundError:
                raise ClaudeCodeError(CLI_NOT_FOUND_MESSAGE, status_code=401) from None
        message = self._parse_output(
            proc.stdout.decode("utf-8", errors="replace"),
            tool_names,
            proc.stderr.decode("utf-8", errors="replace"),
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Run the CLI asynchronously; the process is killed on timeout or cancellation."""
        with self._prepare(messages, kwargs) as (cmd, payload, tool_names):
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=_child_env(),
                    cwd=tempfile.gettempdir(),
                )
            except FileNotFoundError:
                raise ClaudeCodeError(CLI_NOT_FOUND_MESSAGE, status_code=401) from None
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(payload), self.timeout)
            except TimeoutError:
                raise TimeoutError(f"Claude Code call timed out after {self.timeout}s") from None
            finally:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
        message = self._parse_output(
            stdout.decode("utf-8", errors="replace"),
            tool_names,
            stderr.decode("utf-8", errors="replace"),
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
