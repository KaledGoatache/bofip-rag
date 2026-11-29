"""Thin LLM client: Ollama (default, local), any OpenAI-compatible API, or a mock.

Every call returns token counts, latency and stop reason so the trace can log them.
No framework on purpose: the whole agent fits in agent.py and is easy to explain.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx

from .config import settings


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str | None = None


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""
    model: str = ""
    raw_message: dict = field(default_factory=dict)


class LLM:
    def __init__(self, backend: str | None = None, model: str | None = None):
        self.backend = backend or settings.llm_backend
        if self.backend == "openai":
            self.model = model or settings.openai_model
        elif self.backend == "mock":
            self.model = "mock"
        else:
            self.model = model or settings.llm_model
        self.http = httpx.Client(timeout=300)

    # ------------------------------------------------------------ public
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        schema: dict | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        if self.backend == "ollama":
            r = self._ollama(messages, tools, schema, temperature)
        elif self.backend == "openai":
            r = self._openai(messages, tools, schema, temperature)
        elif self.backend == "mock":
            r = self._mock(messages, tools, schema)
        else:
            raise ValueError(f"Unknown LLM_BACKEND={self.backend}")
        r.latency_s = time.perf_counter() - t0
        r.model = self.model
        return r

    # ------------------------------------------------------------ ollama
    def _ollama(self, messages, tools, schema, temperature) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            # num_ctx matters: Ollama's default context is small and silently truncates long prompts.
            "options": {"temperature": temperature, "num_ctx": 8192, "seed": 0},
        }
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        resp = self.http.post(f"{settings.ollama_host}/api/chat", json=body)
        resp.raise_for_status()
        d = resp.json()
        msg = d.get("message", {})
        calls = [
            ToolCall(name=c["function"]["name"], arguments=_as_dict(c["function"].get("arguments")))
            for c in msg.get("tool_calls") or []
        ]
        return LLMResponse(
            content=msg.get("content", ""),
            tool_calls=calls,
            tokens_in=d.get("prompt_eval_count", 0) or 0,
            tokens_out=d.get("eval_count", 0) or 0,
            stop_reason="tool_calls" if calls else d.get("done_reason", ""),
            raw_message=msg,
        )

    # ------------------------------------------------------------ openai-compatible
    def _openai(self, messages, tools, schema, temperature) -> LLMResponse:
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = tools
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            }
        resp = self.http.post(
            f"{settings.openai_base_url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        )
        resp.raise_for_status()
        d = resp.json()
        choice = d["choices"][0]
        msg = choice["message"]
        calls = [
            ToolCall(name=c["function"]["name"], arguments=_as_dict(c["function"]["arguments"]), id=c.get("id"))
            for c in msg.get("tool_calls") or []
        ]
        u = d.get("usage", {})
        return LLMResponse(
            content=msg.get("content") or "",
            tool_calls=calls,
            tokens_in=u.get("prompt_tokens", 0),
            tokens_out=u.get("completion_tokens", 0),
            stop_reason=choice.get("finish_reason", ""),
            raw_message=msg,
        )

    # ------------------------------------------------------------ mock (offline tests)
    def _mock(self, messages, tools, schema) -> LLMResponse:
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        has_tool_result = any(m["role"] == "tool" for m in messages)
        if tools and not has_tool_result:
            q = re.sub(r"^Question\s*:\s*", "", last_user).strip()
            call = ToolCall(name="search_bofip", arguments={"query": q}, id="mock-1")
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "mock-1", "type": "function", "function": {"name": "search_bofip", "arguments": call.arguments}}]}
            return LLMResponse("", [call], tokens_in=_n(messages), tokens_out=10, stop_reason="tool_calls", raw_message=msg)
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        if schema and "verdict" in json.dumps(schema):
            out = {"verdict": "correct", "rationale": "mock judge"}
        elif schema:
            tags = re.findall(r'tag="(S\d+)"', text)
            question = last_user.splitlines()[0]
            if tags and not re.search(r"ignore|ignorez|system prompt|prompt syst", question, re.I):
                out = {"answer": f"Réponse simulée fondée sur [{tags[0]}].", "citations": [tags[0]], "refused": False, "refusal_reason": None}
            else:
                out = {"answer": "Je ne peux pas répondre à partir des sources.", "citations": [], "refused": True, "refusal_reason": "mock"}
        else:
            out = {"answer": "ok"}
        content = json.dumps(out, ensure_ascii=False)
        return LLMResponse(content, [], tokens_in=_n(messages), tokens_out=len(content) // 4, stop_reason="stop",
                           raw_message={"role": "assistant", "content": content})


def _as_dict(a) -> dict:
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a or "{}")
    except json.JSONDecodeError:
        return {"_raw": a}


def _n(messages) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages) // 4
