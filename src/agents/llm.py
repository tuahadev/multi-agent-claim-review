"""The only module that talks to the LLM provider (Gemini via google-genai).

`run_agent_loop` runs one agent: the model sees its system prompt, the task, and ONLY its
own tools plus a `submit_report` tool whose parameters are the agent's output schema.
Function calling is forced (mode ANY), so every turn is either a tool call or the final
report, never free text. Tool calls go through the registry (schema-validated, never raise).
The report is validated against the schema; one invalid report gets one retry.

Also here: an on-disk response cache (development: re-runs cost no quota) and
backoff on rate-limit errors.
"""
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import jsonschema
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from src.paths import ROOT
from src.tools.registry import execute_tool, tool_spec

load_dotenv(ROOT / ".env")
MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
CACHE_DIR = ROOT / ".cache" / "llm"
SUBMIT = "submit_report"
REQUEST_TIMEOUT_MS = 120_000
MAX_RESULT_CHARS = 6000  # keep huge tool results from blowing the context / token quota


@dataclass
class AgentResult:
    agent: str
    output: dict | None             # validated report, or None on reliability failure
    valid: bool
    tool_calls: list[dict] = field(default_factory=list)   # recorded by the harness, not self-reported
    llm_calls: int = 0
    tokens: int = 0
    cached_calls: int = 0
    seconds: float = 0.0
    error: str | None = None


_client = None
_client_lock = threading.Lock()   # parallel workers must share ONE client (a discarded one closes its connection)


def _get_client():
    global _client
    with _client_lock:
        if _client is not None:
            return _client
        # timeout in ms: without it one stalled request can hang a whole evaluation run
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                               http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    return _client


def _cache_enabled() -> bool:
    return os.getenv("LLM_CACHE", "1") == "1"


def _cache_key(model, system, contents, tools) -> str:
    payload = json.dumps({
        "model": model, "system": system,
        "contents": [c.model_dump(mode="json", exclude_none=True) for c in contents],
        "tools": tools,
    }, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _generate(system: str, contents: list, declarations: list[dict]) -> tuple[types.Content, int, bool]:
    """One model call. Returns (model content, tokens used, served from cache?)."""
    key = _cache_key(MODEL, system, contents, declarations)
    path = CACHE_DIR / f"{key}.json"
    if _cache_enabled() and path.exists():
        data = json.loads(path.read_text())
        return types.Content.model_validate(data["content"]), 0, True

    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(name=d["name"], description=d["description"],
                                      parameters_json_schema=d["input_schema"])
            for d in declarations
        ])],
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    delay = 5
    for attempt in range(6):
        try:
            resp = _get_client().models.generate_content(model=MODEL, contents=contents, config=config)
            break
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < 5:
                time.sleep(delay)   # rate limit / transient: back off and retry
                delay = min(delay * 2, 60)
                continue
            raise
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt < 5:
                time.sleep(delay)   # stalled / dropped connection: retry
                delay = min(delay * 2, 60)
                continue
            raise
    content = resp.candidates[0].content
    tokens = resp.usage_metadata.total_token_count or 0
    if _cache_enabled():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"content": content.model_dump(mode="json", exclude_none=True)}))
    return content, tokens, False


def _truncate(result: dict) -> dict:
    text = json.dumps(result, default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return result
    return {"ok": result.get("ok"), "truncated": True, "partial_json": text[:MAX_RESULT_CHARS]}


def run_agent_loop(agent: str, system: str, task: str, tools: list[str], output_schema: dict,
                   max_steps: int = 6) -> AgentResult:
    started = time.time()
    declarations = [tool_spec(t) for t in tools] + [{
        "name": SUBMIT,
        "description": "Submit your final report. Call this exactly once, when you have enough evidence.",
        "input_schema": output_schema,
    }]
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]
    res = AgentResult(agent=agent, output=None, valid=False)
    report_retries = 0

    for step in range(max_steps + 2):  # +2: room for the forced submit and one retry
        try:
            content, tokens, cached = _generate(system, contents, declarations)
        except Exception as e:
            res.error = f"LLM call failed: {type(e).__name__}: {e}"
            break
        res.llm_calls += 1
        res.tokens += tokens
        res.cached_calls += cached
        contents.append(content)

        calls = [p.function_call for p in (content.parts or []) if p.function_call]
        if not calls:
            res.error = "model returned no function call"
            break

        replies = []
        for fc in calls:
            args = dict(fc.args or {})
            if fc.name == SUBMIT:
                try:
                    jsonschema.validate(args, output_schema)
                    res.output, res.valid = args, True
                except jsonschema.ValidationError as e:
                    if report_retries >= 1:
                        res.error = f"invalid report after retry: {e.message}"
                    report_retries += 1
                    replies.append(types.Part.from_function_response(
                        name=SUBMIT, response={"ok": False, "error": f"Report rejected: {e.message}. Fix and resubmit."}))
                continue
            if fc.name not in tools:
                out = {"ok": False, "error": f"tool '{fc.name}' is not available to you. Your tools: {tools}"}
            else:
                out = execute_tool(fc.name, args)
            res.tool_calls.append({"step": step, "tool": fc.name, "args": args, "ok": out["ok"],
                                   "error": out.get("error")})
            replies.append(types.Part.from_function_response(name=fc.name, response=_truncate(out)))

        if res.valid or res.error:
            break
        if step >= max_steps - 1:
            replies.append(types.Part.from_text(
                text=f"Step limit reached. Call {SUBMIT} now with the evidence you have."))
            if step >= max_steps + 1:
                res.error = "step limit exceeded without a valid report"
                break
        contents.append(types.Content(role="user", parts=replies))

    if not res.valid and not res.error:
        res.error = "no valid report produced"
    res.seconds = round(time.time() - started, 2)
    return res
