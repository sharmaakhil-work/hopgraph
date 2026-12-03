"""An Anthropic-client stand-in that sends each request through the local `claude` CLI.

Lets hopgraph run on a Claude subscription instead of an API key. It covers the one call shape hopgraph
uses, `client.messages.create(...)` with a structured-output schema, and returns an object with the same
fields the rest of the code reads (`content`, `usage`, `stop_reason`).

What differs from the API, and is reported wherever results are published:
- Token usage comes from the CLI's own accounting, so cost is an API-equivalent estimate.
- Wall-clock latency includes starting a CLI process for every call.
- No Message Batches; prompt caching is whatever the CLI does on its own.
- Extended thinking is switched off unless the call asks for an effort level, to match the API path.
"""

import json
import os
import subprocess
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

CLI_TIMEOUT_S = 300


class ClaudeCLIError(RuntimeError):
    pass


def _flatten_system(system: Any) -> str:
    if isinstance(system, str):
        return system
    return "\n\n".join(b["text"] for b in system if b.get("type") == "text")


def _block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content:
        text = b.get("text") if isinstance(b, dict) else getattr(b, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _flatten_messages(messages: list[dict]) -> str:
    """A single prompt for a single-shot CLI call. Retry turns are replayed as a labelled transcript."""
    if len(messages) == 1:
        return _block_text(messages[0]["content"])
    lines = []
    for m in messages:
        role = "Your previous answer" if m["role"] == "assistant" else "User"
        lines.append(f"### {role}\n{_block_text(m['content'])}")
    return "\n\n".join(lines)


@dataclass
class _Messages:
    binary: str
    extra_env: dict = field(default_factory=dict)

    def create(
        self,
        *,
        model: str,
        system: Any,
        messages: list[dict],
        output_config: dict | None = None,
        max_tokens: int | None = None,
        **_: Any,
    ) -> SimpleNamespace:
        schema = (output_config or {}).get("format", {}).get("schema")
        effort = (output_config or {}).get("effort")
        cmd = [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--model",
            model,
            "--system-prompt",
            _flatten_system(system),
            "--tools",
            "",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
        ]
        if schema:
            cmd += ["--json-schema", json.dumps(schema)]
        env = {**os.environ, **self.extra_env}
        if effort:
            cmd += ["--effort", effort]
        else:
            # The CLI turns extended thinking on by default; the API path never sends it for these
            # calls. Left on, it multiplied output tokens (and time) several times over.
            cmd += ["--settings", json.dumps({"alwaysThinkingEnabled": False})]
            env["MAX_THINKING_TOKENS"] = "0"
        proc = subprocess.run(
            cmd,
            input=_flatten_messages(messages),
            capture_output=True,
            text=True,
            timeout=CLI_TIMEOUT_S,
            env=env,
        )
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise ClaudeCLIError(
                f"claude CLI returned non-JSON (exit {proc.returncode}): {proc.stderr[:300]}"
            ) from e
        if out.get("is_error"):
            raise ClaudeCLIError(f"claude CLI error: {str(out.get('result'))[:300]}")

        structured = out.get("structured_output")
        text = json.dumps(structured) if structured is not None else (out.get("result") or "")
        u = out.get("usage") or {}
        usage = SimpleNamespace(
            input_tokens=u.get("input_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0),
            cache_read_input_tokens=u.get("cache_read_input_tokens", 0),
        )
        stop = "refusal" if out.get("stop_reason") == "refusal" else "end_turn"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            usage=usage,
            stop_reason=stop,
            api_duration_ms=out.get("duration_api_ms"),
        )

    def count_tokens(self, *, model: str, system: Any, messages: list[dict], **_: Any) -> SimpleNamespace:
        # No free counting endpoint through the CLI; ~4 characters per token is close enough for estimates.
        chars = len(_flatten_system(system)) + len(_flatten_messages(messages))
        return SimpleNamespace(input_tokens=chars // 4)


class ClaudeCLIClient:
    def __init__(self, binary: str = "claude", extra_env: dict | None = None):
        self.messages = _Messages(binary, extra_env or {})
