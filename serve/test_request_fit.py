"""The DeepSeek request-fit wire through Maya's own renderer and a CPU engine."""
import copy
import hashlib
import http.client
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from serve import frontend, loop_guard
from serve.frontend import ChatTemplate
from serve.request_fit import hidden_bound
from serve.server import CTX_SLACK, Server, Service, make_handler
from serve.test_deepseek_tool_block import call
from serve.test_loop_guard import DeepTok, DS_EOS, agent

TEMPLATE = Path(__file__).resolve().parents[1] / "tools" / "ds4" / "chat_template.jinja"


class ScriptEngine:
    def __init__(self, tok):
        self.tok = tok
        self.max_context = 1 << 20
        self.calls = []
        self.scripts = ["answer" + DS_EOS]
        self.after_first_call = None

    def generate(self, ids, count, sampling, cancel):
        self.calls.append((list(ids), count))
        for token in self.tok.encode(self.scripts[min(len(self.calls), len(self.scripts)) - 1],
                                     parse_special=True)[:count]:
            if cancel.is_set():
                return
            if len(self.calls) == 1 and self.after_first_call is not None:
                callback, self.after_first_call = self.after_first_call, None
                callback()
            yield token


class RequestFitTests(unittest.TestCase):
    def setUp(self):
        tok = DeepTok()
        self.engine = ScriptEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE), "deepseek-fixture")
        self.server = Server(("127.0.0.1", 0), make_handler(self.svc))
        self.server.response_service = self.svc
        worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(lambda: worker.join(timeout=5))
        self.addCleanup(self.server.shutdown)

    def post(self, path, raw, plan=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            headers = {"Content-Type": "application/json"}
            if plan:
                headers["X-Maya-Request-Fit"] = plan
            connection.request("POST", path, raw, headers)
            response = connection.getresponse()
            body = response.read()
            if response.headers.get_content_type() == "text/event-stream":
                return response.status, [
                    b"[DONE]" if chunk == b"data: [DONE]" else json.loads(chunk[6:])
                    for chunk in body.splitlines() if chunk.startswith(b"data: ")]
            return response.status, json.loads(body)
        finally:
            connection.close()

    def request(self, body, output=24):
        body.update(model=self.svc.model, max_tokens=output)
        return json.dumps(body).encode()

    def plan(self, raw):
        status, plan = self.post("/api/request-fit", raw)
        self.assertEqual(status, 200, plan)
        self.assertEqual(plan["format"], "maya-deepseek-fit-v1")
        self.assertEqual(plan["request_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(plan["template_sha256"], hashlib.sha256(self.svc.template.source.encode()).hexdigest())
        self.assertEqual(plan["required_context"], plan["input_tokens"] + plan["output_tokens"] +
                         plan["hidden_growth"] + CTX_SLACK)
        return plan

    def assert_native_bound(self, plan):
        self.assertTrue(self.engine.calls)
        for prompt, allowance in self.engine.calls:
            self.assertGreater(allowance, 0)
            self.assertLessEqual(len(prompt) + allowance + CTX_SLACK, plan["required_context"])

    def test_forced_dsml_uses_the_actual_prefill_without_warming_memos(self):
        body = agent()
        body["messages"][0]["content"] = [{"type": "text", "text": "typed fixture"}]
        body["tools"].append({"type": "function", "function": {"name": "other", "parameters": {}}})
        body["tool_choice"] = {"type": "function", "function": {"name": "bash"}}
        raw = self.request(body)
        with frontend._TOOL_ORDERS_LOCK:
            prior_order = copy.copy(frontend._TOOL_ORDERS)
        counters = dict(self.svc.loop_guard_counts)
        with patch.dict("os.environ", {"MAYA_PROMPT_MEMO": "1"}):
            plan = self.plan(raw)
            self.assertEqual(plan, self.plan(raw))
        self.assertFalse(self.engine.calls)
        self.assertIsNone(getattr(self.svc, "_prompt_memo", None))
        self.assertIsNone(getattr(self.svc.embeddings, "path", None))
        self.assertEqual(counters, self.svc.loop_guard_counts)
        with frontend._TOOL_ORDERS_LOCK:
            self.assertEqual(prior_order, frontend._TOOL_ORDERS)
        status, measured = self.post("/api/tokens", raw)
        self.assertEqual(status, 200)
        self.assertNotEqual(measured["tokens"], plan["input_tokens"])
        # The plan can be recalculated on the same renderer at a new resident size.
        self.engine.max_context = plan["required_context"]
        plan = self.plan(raw)
        status, answer = self.post("/v1/chat/completions", raw, plan["plan"])
        self.assertEqual(status, 200, answer)
        self.assertTrue(self.svc.tok.decode(self.engine.calls[0][0]).endswith(
            '<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n'))
        self.assertEqual(len(self.engine.calls[0][0]), plan["input_tokens"])
        self.assert_native_bound(plan)

    def test_repeated_history_retains_the_guard_and_hides_blocked_execution(self):
        repeated = "fixture repetition"
        body = agent(*[(repeated, "same result")] * loop_guard.TOOL_BLOCK)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        raw = self.request(body, 1200)
        self.engine.scripts = [call(repeated) + DS_EOS, call("different fixture") + DS_EOS]
        counters = dict(self.svc.loop_guard_counts)
        large_output = self.request(body.copy(), 65536)
        too_large = self.plan(large_output)
        self.assertFalse(too_large["fits"])
        status, refusal = self.post("/v1/chat/completions", large_output, too_large["plan"])
        self.assertEqual(status, 400, refusal)
        self.assertEqual(refusal["error"]["code"], "request_does_not_fit")
        self.assertFalse(self.engine.calls)
        plan = self.plan(raw)
        self.assertEqual(counters, self.svc.loop_guard_counts)
        self.assertGreater(plan["hidden_growth"], 0)
        self.engine.max_context = plan["required_context"]
        plan = self.plan(raw)
        status, response = self.post("/v1/chat/completions", raw, plan["plan"])
        self.assertEqual(status, 200, response)
        self.assertEqual(len(self.engine.calls), 2)
        calls = response["choices"][0]["message"]["tool_calls"]
        self.assertEqual([json.loads(x["function"]["arguments"])["command"] for x in calls],
                         ["different fixture"])
        self.assertEqual(1, self.svc.loop_guard_counts["tool_blocked"])
        self.assert_native_bound(plan)

    def test_thinking_stop_restarts_fit_at_the_exact_boundary(self):
        self.svc.shared = {"reasoning_effort": "high"}
        raw = self.request(agent(), 1000)
        self.engine.scripts = ["thinking..." + DS_EOS, "more thought" + DS_EOS, "final answer" + DS_EOS]
        plan = self.plan(raw)
        self.assertGreater(plan["hidden_growth"], 0)
        self.engine.max_context = plan["required_context"] - 1
        under = self.plan(raw)
        self.assertFalse(under["fits"])
        status, response = self.post("/v1/chat/completions", raw, under["plan"])
        self.assertEqual(status, 400, response)
        self.assertFalse(self.engine.calls)
        self.engine.max_context += 1
        plan = self.plan(raw)
        status, response = self.post("/v1/chat/completions", raw, plan["plan"])
        self.assertEqual(status, 200, response)
        self.assertEqual(len(self.engine.calls), 3)
        self.assertIn("final answer", response["choices"][0]["message"]["content"])
        self.assert_native_bound(plan)

    def test_raw_body_and_shared_settings_drift_refuse_before_generation(self):
        raw = self.request(agent())
        plan = self.plan(raw)
        for changed in (raw + b" ", raw):
            if changed == raw:
                self.svc.shared = {"reasoning_effort": "high"}
            status, response = self.post("/v1/chat/completions", changed, plan["plan"])
            self.assertEqual(status, 409, response)
            self.assertFalse(self.engine.calls)

    def test_finishing_on_the_last_reasoning_token_does_not_start_an_extra_call(self):
        raw = self.request(agent(), 1)
        self.engine.scripts = [DS_EOS, "cannot run" + DS_EOS]
        plan = self.plan(raw)
        status, answer = self.post("/v1/chat/completions", raw, plan["plan"])
        self.assertEqual(status, 200, answer)
        self.assertEqual([(plan["input_tokens"], 1)], [(len(p), n) for p, n in self.engine.calls])

    def test_settings_change_between_native_calls_refuses_continuation(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.engine.calls.clear()
                raw = self.request(dict(agent(), stream=stream), 250)
                self.engine.scripts = [DS_EOS, "cannot run" + DS_EOS]
                new_budget = self.svc.think_budget + 1
                self.engine.after_first_call = lambda: setattr(self.svc, "think_budget", new_budget)
                plan = self.plan(raw)
                status, answer = self.post("/v1/chat/completions", raw, plan["plan"])
                if stream:
                    self.assertEqual(status, 200, answer)
                    self.assertEqual(answer.count(b"[DONE]"), 1)
                    answer = answer[-2]
                else:
                    self.assertEqual(status, 409, answer)
                self.assertEqual(answer["error"]["code"], "request_fit_unavailable")
                self.assertEqual(1, len(self.engine.calls))

    def test_a_blocked_call_in_a_batch_is_not_sent_as_an_executable_tool(self):
        repeated = "prior fixture"
        body = agent(*[(repeated, "same result")] * loop_guard.TOOL_BLOCK)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        raw = self.request(body, 1200)
        outer_end = "</｜DSML｜ calls>"
        batch = call("allowed fixture").removesuffix(outer_end) + call(repeated).split("\n", 1)[1]
        self.engine.scripts = [batch + DS_EOS]
        plan = self.plan(raw)
        status, answer = self.post("/v1/chat/completions", raw, plan["plan"])
        self.assertEqual(status, 200, answer)
        calls = answer["choices"][0]["message"]["tool_calls"]
        self.assertEqual(["allowed fixture"], [json.loads(x["function"]["arguments"])["command"] for x in calls])
        self.assertEqual(1, len(self.engine.calls))

    def test_blocked_steer_bound_includes_every_form_and_saturating_repeat(self):
        repeat = loop_guard.ToolRepeat("fixture", loop_guard.TOOL_BLOCK)
        arguments = '{"command":"repeated"}'
        key = (repeat.name, arguments)
        tok = self.svc.tok
        for limit in (1, 31):
            bound = hidden_bound(tok, {"_blocked": {key: (repeat, [1, 2, 3], True)}}, limit, 24, 2)
            self.assertEqual(bound, limit * (3 + max(len(tok.encode(loop_guard.block_steer(repeat, arguments, attempt)))
                                                     for attempt in range(1, len(loop_guard.STEERS) + 3))))

    def test_unsupported_inputs_do_not_produce_a_receipt_or_start_work(self):
        valid = self.request(agent())
        media = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "fixture"}]}]}
        for raw in (self.request(media), valid.replace(b'"max_tokens": 24', b'"max_tokens": 24, "max_tokens": 2'),
                    valid.replace(b'"max_tokens": 24', b'"max_tokens": true')):
            status, answer = self.post("/api/request-fit", raw)
            self.assertEqual(status, 400, answer)
            self.assertEqual(answer["error"]["code"], "invalid_request_fit")
        self.assertFalse(self.engine.calls)
