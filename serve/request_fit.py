"""Read-only planning and a generation fence for DeepSeek text chat."""
from __future__ import annotations

import array
import copy
import hashlib
import hmac
import json
import os
import re
import time
from dataclasses import dataclass

from serve import loop_guard
from serve.frontend import deepseek_keep_thinking, openai_to_messages

FORMAT = "maya-deepseek-fit-v1"
HEADER = "X-Maya-Request-Fit"
MAX_CONTEXT = (1 << 31) - 1
MAX_BODY_BYTES = 32 << 20
MAX_PREPARATIONS = 2
MAX_UPLOAD_SECONDS = 30
MAX_PREPARATION_WORK = 80 << 20
MAX_JSON_DEPTH = 64
MAX_JSON_FIELDS = 131_072
JSON_STRUCTURE = re.compile(rb'\\[\s\S]|["{}\[\],:]')

# Use the same OpenAI conversion for both phases. Exclude modes which can add
# material after that conversion, such as attachments, MCP or detached jobs.
REQUEST_FIELDS = frozenset("""
    model messages tools tool_choice max_tokens max_completion_tokens stream stream_options n
    reasoning reasoning_effort chat_template_kwargs return_progress timings_per_token response_format
    temperature top_p top_k min_p seed stop presence_penalty frequency_penalty repetition_penalty
    penalty_last_n logprobs top_logprobs logit_bias ignore_eos loop_guard
    """.split())
MESSAGE_FIELDS = frozenset("role content name reasoning reasoning_content tool_calls tool_call_id".split())


def answer_reserve_enabled():
    return (os.environ.get("MAYA_GLM_ANSWER_RESERVE") or "").strip().lower() in ("1", "true", "on", "yes")


class FitError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


class Upload:
    """Bound every socket read by the time remaining for the whole body."""
    def __init__(self, connection, reader):
        self.connection, self.reader = connection, reader
        self.previous_timeout = connection.gettimeout()
        self.until = time.monotonic() + MAX_UPLOAD_SECONDS

    def _before_read(self):
        left = self.until - time.monotonic()
        if left <= 0:
            raise TimeoutError()
        self.connection.settimeout(left if self.previous_timeout is None else min(left, self.previous_timeout))

    def read(self, size):
        data = bytearray()
        while len(data) < size:
            self._before_read()
            part = self.reader.read1(min(64 << 10, size - len(data)))
            if not part:
                break
            data.extend(part)
        self._before_read()
        return bytes(data)

    def readline(self, size):
        data = bytearray()
        while len(data) < size:
            self._before_read()
            buffered = self.reader.peek(1)[:size - len(data)]
            if not buffered:
                break
            end = buffered.find(b"\n")
            data.extend(self.reader.read(len(buffered) if end < 0 else end + 1))
            if end >= 0:
                break
        self._before_read()
        return bytes(data)

    def close(self):
        self.connection.settimeout(self.previous_timeout)


class PreparationWork:
    def __init__(self, cancel):
        self.cancel = cancel
        self.remaining = MAX_PREPARATION_WORK

    def charge(self, amount=1):
        if self.cancel is not None and self.cancel.is_set():
            raise FitError("request_fit_cancelled", "The fit request was cancelled.", 409)
        self.remaining -= amount
        if self.remaining < 0:
            raise FitError("request_fit_work_limit", "The request exceeds the fit preparation work limit.")

    def measure(self, *values):
        pending = list(values)
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                self.charge(len(value) + 1)
                pending.extend(value.keys())
                pending.extend(value.values())
            elif isinstance(value, list):
                self.charge(len(value) + 1)
                pending.extend(value)
            else:
                self.charge(len(value) + 1 if isinstance(value, str) else 1)

    def history(self, messages, *roles):
        self.charge(len(messages))
        for message in messages:
            if roles and message.get("role") not in roles:
                continue
            self.measure(message)
            calls = len(message.get("tool_calls") or ())
            # The guard removes matched pending calls from the head of a list.
            self.charge(calls * calls)


def _unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise FitError("invalid_request_fit", "Request fit requires unique JSON fields.")
    return result


def _unexpected_constant(_):
    raise FitError("invalid_request_fit", "Request fit requires finite JSON numbers.")


def _invalid():
    return FitError("invalid_request_fit", "Request fit requires a supported DeepSeek text chat with one explicit positive output limit.")


def _text(value):
    return isinstance(value, str) or isinstance(value, list) and all(
        isinstance(part, dict) and part.keys() == {"type", "text"} and
        part["type"] == "text" and isinstance(part["text"], str) for part in value)


def _bounded_json(raw, remaining=MAX_JSON_FIELDS):
    quoted = False
    depth = 0
    for match in JSON_STRUCTURE.finditer(raw):
        symbol = match.group()
        if symbol == b'"':
            quoted = not quoted
        elif not quoted and len(symbol) == 1:
            remaining -= 1
            if symbol in (b"{", b"["):
                depth += 1
            elif symbol in (b"}", b"]"):
                depth -= 1
            if depth > MAX_JSON_DEPTH or remaining < 0:
                raise FitError("request_fit_shape_limit", "The request exceeds the fit JSON shape limit.")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_unexpected_constant), remaining
    except FitError:
        raise
    except (ValueError, RecursionError, OverflowError):
        raise _invalid() from None


def read_request(raw):
    req, remaining = _bounded_json(raw)
    if not isinstance(req, dict) or req.keys() - REQUEST_FIELDS:
        raise _invalid()
    limits = [req[k] for k in ("max_tokens", "max_completion_tokens") if k in req]
    if len(limits) != 1 or type(limits[0]) is not int or not 1 <= limits[0] <= MAX_CONTEXT:
        raise _invalid()
    if "n" in req and (type(req["n"]) is not int or req["n"] != 1):
        raise _invalid()
    if any(k in req and type(req[k]) is not bool for k in ("loop_guard", "stream", "ignore_eos")):
        raise _invalid()
    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _invalid()
    for message in messages:
        if not isinstance(message, dict) or message.keys() - MESSAGE_FIELDS:
            raise _invalid()
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise _invalid()
        if not (_text(content) or content is None and role == "assistant"):
            raise _invalid()
        calls = message.get("tool_calls", [])
        if not isinstance(calls, list):
            raise _invalid()
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise _invalid()
            # The DeepSeek adapter accepts JSON arguments and twice-encoded
            # strings. Preflight both levels before it parses either of them.
            arguments = fn.get("arguments")
            for _ in range(2):
                if not isinstance(arguments, str):
                    break
                if not arguments.strip():
                    break
                try:
                    arguments, remaining = _bounded_json(arguments.encode("utf-8"), remaining)
                except UnicodeError:
                    raise _invalid() from None
    template = req.get("chat_template_kwargs", {})
    if not isinstance(template, dict) or template.keys() - {"enable_thinking", "preserve_thinking", "reasoning_effort"}:
        raise _invalid()
    if any(k in template and type(template[k]) is not bool for k in ("enable_thinking", "preserve_thinking")):
        raise _invalid()
    if "reasoning" in req and (not isinstance(req["reasoning"], dict) or req["reasoning"].keys() - {"effort"}):
        raise _invalid()
    return req, limits[0]


def _json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unavailable():
    return FitError("request_fit_unavailable", "The qualified DeepSeek resident or fit settings changed.", 409)


@dataclass(frozen=True)
class NativeWorker:
    incarnation: str
    process: object
    lines: object


@dataclass(frozen=True)
class FitSettings:
    engine: object
    worker: object
    template: object
    tokenizer: object
    model: str
    window: int
    shared: dict
    sampling: dict
    default_effort: str | None
    loop_guard: bool
    collapse_limit: int
    keep_thinking: bool
    think_budget: int
    think_reserve: int
    answer_reserve: bool
    think_end: int | None
    stop: tuple
    eos: tuple
    template_digest: str

    @classmethod
    def read(cls, svc):
        engine = svc.engine
        window = engine.max_context
        if (not svc.template.deepseek or svc.template.qwen or svc.template.glm_dsa or
                not 0 < window <= MAX_CONTEXT or hasattr(engine, "use") or svc.unloaded or svc.stopping or
                svc.reloading() or svc.updater.busy() or (hasattr(engine, "alive") and not engine.alive())):
            raise _unavailable()
        try:
            reserve = max(0, int(os.environ.get("MAYA_GLM_THINK_RESERVE", "1024") or 1024))
        except ValueError:
            raise _unavailable() from None
        worker = engine.fit_worker() if hasattr(engine, "fit_worker") else None
        return cls(engine, worker, svc.template, svc.tok, svc.model, window, copy.deepcopy(svc.shared),
                   copy.deepcopy(svc.sampling_defaults), svc.default_effort, bool(svc.loop_guard),
                   loop_guard.collapse_limit(), deepseek_keep_thinking(), svc.think_budget, reserve,
                   answer_reserve_enabled(), svc.think_end_id,
                   tuple(sorted(svc.stop_ids)), tuple(sorted(svc.eos_ids)),
                   hashlib.sha256(svc.template.source.encode()).hexdigest())

    def check(self, svc):
        current = self.read(svc)
        if current.engine is not self.engine or current.worker is not self.worker or current.template is not self.template or (
                current.tokenizer is not self.tokenizer or current != self):
            raise _unavailable()

    def digest_fields(self):
        return (self.model, self.window, self.shared, self.sampling, self.default_effort, self.loop_guard,
                self.collapse_limit, self.keep_thinking, self.think_budget, self.think_reserve, self.answer_reserve,
                self.think_end, self.stop, self.eos,
                id(self.engine), self.worker.incarnation if self.worker is not None else None, id(self.template), id(self.tokenizer),
                self.template_digest)


@dataclass
class PreparedFit:
    settings: FitSettings
    request: dict
    ids: list[int]
    tools: list | None
    thinking: bool
    output_tokens: int
    hidden_growth: int
    slack: int
    plan: str
    request_sha256: str
    guard: bool
    guard_keys: frozenset
    notes: list

    @property
    def required(self):
        return len(self.ids) + self.output_tokens + self.hidden_growth + self.slack

    def receipt(self):
        return {"format": FORMAT, "plan": self.plan, "request_sha256": self.request_sha256,
                "model": self.settings.model, "template_sha256": self.settings.template_digest,
                "input_tokens": len(self.ids), "output_tokens": self.output_tokens,
                "hidden_growth": self.hidden_growth, "native_slack": self.slack, "required_context": self.required,
                "max_context": self.settings.window, "fits": self.required <= self.settings.window}

    def authorize(self, token):
        if not hmac.compare_digest(token, self.plan):
            raise FitError("request_fit_changed", "The fit receipt does not match this request and resident.", 409)
        if self.required > self.settings.window:
            raise FitError("request_does_not_fit", "The verified request exceeds the resident context.")

    def check_gen(self, svc, prompt, remaining):
        self.settings.check(svc)
        if not 0 < remaining <= self.output_tokens or (
                len(prompt) + remaining + self.slack > min(self.settings.window, self.required)):
            raise FitError("request_fit_violation", "The prepared context no longer permits this generation start.")


def hidden_bound(tok, kwargs, output, think_end, think_restarts):
    """A continuation carries its generated prefix plus only these server-authored tokens."""
    def keep_bound(ids, thinks, attempts):
        if not thinks:
            return attempts * len(ids)
        steers = max(len(tok.encode(loop_guard.keep_steer(i))) for i in range(1, len(loop_guard.KEEP_STEERS) + 1))
        return attempts * (len(ids) + max(steers, int(think_end is not None)))

    blocked = kwargs.get("_blocked") or {}
    growth = 0
    for key, (repeat, ids, thinks) in blocked.items():
        if key == "_keep":
            continue
        # The final STEERS form repeats. Each blocked retry consumes at least
        # one token of the verified total output, including the ending token.
        steer = max(len(tok.encode(loop_guard.block_steer(repeat, key[1], i)))
                    for i in range(1, len(loop_guard.STEERS) + 1)) if thinks else 0
        growth = max(growth, len(ids) + steer)
    growth *= output
    if keep := blocked.get("_keep"):
        growth += keep_bound(keep[0], keep[1], loop_guard.KEEP_MAX)
    if resume := kwargs.get("_think_resume"):
        growth += keep_bound(*resume, think_restarts)
    return growth


def prepare(svc, raw, slack, think_restarts, *, cancel=None):
    work = PreparationWork(cancel)
    work.charge(len(raw))
    req, output = read_request(raw)
    settings = FitSettings.read(svc)
    if req.get("model") != settings.model:
        raise FitError("invalid_request_fit", "Request fit requires the resident model's canonical identifier.")
    req = svc.with_shared(req, "openai", settings.shared)
    work.measure(req)
    svc.check_request(req)
    messages, tools, kwargs = openai_to_messages(req, deepseek=True, pure_tools=True)
    guard = req.get("loop_guard", settings.loop_guard)
    notes = []
    tokenizer = settings.tokenizer
    if hasattr(tokenizer, "with_private_caches"):
        tokenizer = tokenizer.with_private_caches(work.charge)
    ids, _, render_kwargs, guard_keys = svc._prepare_chat_prompt(messages, tools, kwargs, guard,
        settings=settings, notes=notes, tokenizer=tokenizer, work=work)
    thinking = svc._chat_thinking(tools, render_kwargs, kwargs, settings.think_end, tokenizer=tokenizer)
    growth = hidden_bound(tokenizer, kwargs, output, settings.think_end, think_restarts)
    work.charge(len(ids) + len(raw))
    if len(ids) + output + growth + slack > MAX_CONTEXT:
        raise FitError("request_fit_bound_exceeded", "The conservative continuation bound exceeds the supported context range.")
    settings.check(svc)
    raw_digest = hashlib.sha256(raw).hexdigest()
    ids_digest = hashlib.sha256(array.array("I", ids)).hexdigest()
    material = _json((FORMAT, raw_digest, settings.digest_fields(), ids_digest, output, growth, slack))
    plan = hmac.new(svc._request_fit_key, material, hashlib.sha256).hexdigest()
    req = {**req, "_prefill": kwargs.get("_prefill"), "_blocked": kwargs.get("_blocked"),
           "_think_resume": kwargs.get("_think_resume"), "loop_guard": guard}
    return PreparedFit(settings, req, ids, tools, thinking, output, growth, slack, plan, raw_digest, guard, guard_keys, notes)
