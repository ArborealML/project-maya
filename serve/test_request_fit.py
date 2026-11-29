"""The DeepSeek request-fit wire through Maya's own renderer and a CPU engine."""
import copy
import io
import itertools
import queue
import socket
import hashlib
import http.client
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve import frontend, loop_guard, request_fit
from serve.frontend import ChatTemplate
from serve.request_fit import hidden_bound
from serve.server import CTX_SLACK, Server, Service, StrataEngine, make_handler
from serve.test_deepseek_tool_block import call
from serve.test_loop_guard import DeepTok, DS_EOS, agent
from serve.test_prompt_memo import make_tokenizer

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

    def test_completed_tool_results_leave_gist_cache_unchanged_during_fit(self):
        body = agent(*[("fixture repeated", f"cached result {i}") for i in range(loop_guard.TOOL_BLOCK)])
        body["chat_template_kwargs"] = {"enable_thinking": False}
        raw = self.request(body, 1200)
        with patch.dict("os.environ", {"MAYA_PROMPT_MEMO": "1"}):
            # Seed one matching result so the proof catches cache hits as well as inserts.
            loop_guard._gist_memo(json.dumps(body["messages"][-1]["content"]))
            before = loop_guard._gist_memo.cache_info()
            plan = self.plan(raw)
            self.assertGreater(plan["hidden_growth"], 0)
            self.assertEqual(before, loop_guard._gist_memo.cache_info())
            status, refusal = self.post("/v1/chat/completions", raw + b" ", plan["plan"])
            self.assertEqual(status, 409, refusal)
            self.assertFalse(self.engine.calls)
            self.assertEqual(before, loop_guard._gist_memo.cache_info())
            status, answer = self.post("/v1/chat/completions", raw, plan["plan"])
            self.assertEqual(status, 200, answer)
            self.assert_native_bound(plan)
            self.assertEqual(before, loop_guard._gist_memo.cache_info())

            status, answer = self.post("/v1/chat/completions", raw)
            self.assertEqual(status, 200, answer)
            self.assertGreater(loop_guard._gist_memo.cache_info().hits, before.hits)

    def test_real_tokenizer_uses_private_caches_for_planning_and_checked_render(self):
        tok = make_tokenizer("deepseek3", [DS_EOS], ["<think>", "</think>"])
        self.svc.tok = tok
        tok.encode("cached first segment " * 150)
        tok.encode("cached later segment " * 150)
        before = (dict(tok._piece_memo), list(tok._seg_cache.items()), tok._seg_tokens)
        body = agent(user="different uncached segment " * 150)
        raw = self.request(body)
        with patch.dict("os.environ", {"MAYA_PROMPT_MEMO": "1"}):
            plan = self.plan(raw)
            self.assertEqual(before, (tok._piece_memo, list(tok._seg_cache.items()), tok._seg_tokens))
            status, refused = self.post("/v1/chat/completions", raw + b" ", plan["plan"])
            self.assertEqual(status, 409, refused)
            self.assertEqual(before, (tok._piece_memo, list(tok._seg_cache.items()), tok._seg_tokens))
        # The cloned view must use the same vocab and split/merge implementation.
        text = "cached first segment " * 150 + "</think> changed literal"
        self.assertEqual(tok.encode(text, parse_special=True), tok.with_private_caches(lambda *_: None).encode(text, parse_special=True))
        self.assertFalse(self.engine.calls)

    def raw_post(self, path, fields, body=b""):
        with socket.create_connection(self.server.server_address, timeout=5) as conn:
            conn.sendall(f"POST {path} HTTP/1.0\r\nHost: localhost\r\n{fields}\r\n\r\n".encode() + body)
            response = http.client.HTTPResponse(conn)
            try:
                response.begin()
                return response.status, json.loads(response.read())
            finally:
                response.close()

    def test_both_fit_legs_refuse_oversized_uploads_before_reading_or_rendering(self):
        with patch.object(self.svc, "_prepare_chat_prompt", wraps=self.svc._prepare_chat_prompt) as render:
            for path, extra in (("/api/request-fit", ""), ("/v1/chat/completions", "\r\nX-Maya-Request-Fit: " + "a"*64)):
                over = request_fit.MAX_BODY_BYTES + 1
                status, answer = self.raw_post(path, f"Content-Length: {over}" + extra)
                self.assertEqual(status, 413, answer)
                self.assertEqual(answer["error"]["code"], "request_fit_body_limit")
                status, answer = self.raw_post(path, "Transfer-Encoding: chunked" + extra, f"{over:x}\r\n".encode())
                self.assertEqual(status, 413, answer)
                self.assertEqual(answer["error"]["code"], "request_fit_body_limit")
            render.assert_not_called()
        self.assertFalse(self.engine.calls)

    def test_both_fit_legs_refuse_deep_wide_and_malformed_json_before_rendering(self):
        nested = "[" * 1600 + "0" + "]" * 1600
        top = b'{"messages":' + nested.encode() + b'}'
        history = agent(("prior", "result"))
        history["messages"][-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(nested)
        deep_argument = self.request(history)
        wide = b'{"messages":[' + b'0,' * (request_fit.MAX_JSON_FIELDS + 1) + b'0]}'
        with patch.object(self.svc, "_prepare_chat_prompt", wraps=self.svc._prepare_chat_prompt) as render:
            for path, header in (("/api/request-fit", None), ("/v1/chat/completions", "b"*64)):
                for raw, code in ((top, "request_fit_shape_limit"), (deep_argument, "request_fit_shape_limit"),
                                  (wide, "request_fit_shape_limit"), (b'{"messages":[}', "invalid_request_fit")):
                    status, answer = self.post(path, raw, header)
                    self.assertEqual(status, 400, answer)
                    self.assertEqual(answer["error"]["code"], code)
            render.assert_not_called()
        self.assertFalse(self.engine.calls)

    def test_fit_shape_allows_large_real_text_and_ignores_quoted_json_delimiters(self):
        raw = self.request(agent(user='turn with "quoted [braces { and commas,]}"\\ ' * 24000))
        plan = self.plan(raw)
        self.assertGreater(plan["input_tokens"], 900_000)
        self.assertFalse(self.engine.calls)

    def test_fit_work_bounds_pair_scans_within_one_real_bpe_piece(self):
        tok = make_tokenizer("deepseek3", [DS_EOS], ["<think>", "</think>"])
        tok.ranks[("a", "a")] = -1
        tok.ids.setdefault("aa", tok.ids["a"])
        self.svc.tok = tok
        self.engine.tok = tok
        short = agent(user="a" * 20)
        short["loop_guard"] = False
        long = agent(user="a" * 6000)
        long["loop_guard"] = False
        piece_lengths = []
        merge = type(tok)._bpe

        def observe(view, piece):
            piece_lengths.append(len(piece))
            return merge(view, piece)

        with patch.object(request_fit, "MAX_PREPARATION_WORK", 120_000), patch.object(type(tok), "_bpe", observe):
            matches = self.plan(self.request(short))
            self.assertTrue(matches["fits"])
            for path, header in (("/api/request-fit", None), ("/v1/chat/completions", matches["plan"])):
                status, answer = self.post(path, self.request(long), header)
                self.assertEqual(status, 400, answer)
                self.assertEqual(answer["error"]["code"], "request_fit_work_limit")
            self.assertGreaterEqual(max(piece_lengths), 6000)
        self.assertFalse(self.engine.calls)

    def test_fit_work_charges_each_reference_template_pass_before_rendering(self):
        history = [{"role": "assistant", "content": "x"}] * 190
        work = request_fit.PreparationWork(None)
        work.remaining = 52_000
        self.svc.template.render(history, _fit_work=work)
        with patch("serve.ds41_encoding.encode_messages") as encode:
            with self.assertRaisesRegex(request_fit.FitError, "preparation work limit"):
                self.svc.template.render(history, _fit_work=work)
            encode.assert_not_called()

    def test_fit_upload_cutoff_ends_both_active_trickles_and_returns_permits(self):
        raw = self.request(agent())
        proof = self.plan(raw)["plan"]
        held = queue.Queue()
        begin = request_fit.Upload.__init__
        stop = threading.Event()

        def observe(upload, *args):
            begin(upload, *args)
            held.put(upload)

        def drip(conn, data):
            while not stop.wait(0.02):
                try:
                    conn.sendall(data)
                except OSError:
                    return

        with patch.object(request_fit, "MAX_UPLOAD_SECONDS", 0.6), patch.object(request_fit.Upload, "__init__", observe), \
                patch.object(self.svc, "_prepare_chat_prompt", wraps=self.svc._prepare_chat_prompt) as render:
            with socket.create_connection(self.server.server_address, timeout=3) as first, \
                 socket.create_connection(self.server.server_address, timeout=3) as second, ThreadPoolExecutor(2) as pool:
                first.sendall(b"POST /api/request-fit HTTP/1.0\r\nHost: localhost\r\nContent-Length: 900\r\n\r\n")
                second.sendall(("POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n"
                                f"X-Maya-Request-Fit: {proof}\r\n\r\n").encode())
                futures = (pool.submit(drip, first, b" "), pool.submit(drip, second, b"1\r\n \r\n"))
                try:
                    held.get(timeout=2)
                    held.get(timeout=2)
                    self.assertEqual(self.post("/api/request-fit", raw)[0], 503)
                    for conn in (first, second):
                        with http.client.HTTPResponse(conn) as response:
                            response.begin()
                            self.assertEqual(response.status, 408)
                            self.assertEqual(json.loads(response.read())["error"]["code"], "request_fit_upload_timeout")
                    render.assert_not_called()
                finally:
                    stop.set()
                    for future in futures:
                        future.result(timeout=2)
        self.assertTrue(self.svc._request_fit_work.acquire(timeout=2))
        self.assertTrue(self.svc._request_fit_work.acquire(timeout=2))
        self.svc._request_fit_work.release()
        self.svc._request_fit_work.release()
        self.assertTrue(self.plan(raw)["fits"])
        self.assertFalse(self.engine.calls)

    def test_fit_admission_bounds_both_legs_and_releases_after_disconnect(self):
        raw = self.request(agent())
        renders = queue.Queue()
        allow = threading.Event()
        original = request_fit.prepare

        def hold(*args, cancel=None, **kwargs):
            renders.put(cancel)
            if not allow.wait(8):
                raise AssertionError("fit fixture was not released")
            return original(*args, cancel=cancel, **kwargs)

        with patch("serve.request_fit.prepare", side_effect=hold), ThreadPoolExecutor(1) as executor:
            with socket.create_connection(self.server.server_address, timeout=5) as disconnected:
                disconnected.sendall(
                    f"POST /api/request-fit HTTP/1.0\r\nHost: localhost\r\nContent-Length: {len(raw)}\r\n\r\n".encode() + raw)
                first_cancel = renders.get(timeout=5)
                second = executor.submit(self.post, "/api/request-fit", raw)
                renders.get(timeout=5)
                for path, header in (("/api/request-fit", None), ("/v1/chat/completions", "b"*64)):
                    status, answer = self.post(path, raw, header)
                    self.assertEqual(status, 503, answer)
                    self.assertEqual(answer["error"]["code"], "request_fit_busy")
                disconnected.shutdown(socket.SHUT_RDWR)
                self.assertTrue(first_cancel.wait(5))
                allow.set()
                self.assertEqual(second.result(timeout=5)[0], 200)
            # No permit leaks when the cancelled worker unwinds. Two can still enter.
            self.assertTrue(self.svc._request_fit_work.acquire(timeout=5))
            self.assertTrue(self.svc._request_fit_work.acquire(timeout=5))
            self.svc._request_fit_work.release()
            self.svc._request_fit_work.release()
        self.assertTrue(self.plan(raw)["fits"])

    def test_fit_worker_is_rechecked_after_serializing_gen_even_with_multiple_places(self):
        for places in (0, 2):
            with self.subTest(places=places):
                engine = StrataEngine.__new__(StrataEngine)
                engine.multi = places
                engine.ended = False
                engine._routes, engine._routes_lock = {}, threading.Lock()
                engine._rids, engine._tls = itertools.count(1), threading.local()
                engine.lines = queue.Queue()
                engine._parse_done = lambda _: None
                engine._ended_itself = lambda *_: None
                first_pipe = io.StringIO()
                engine.proc = SimpleNamespace(stdin=first_pipe, poll=lambda: None)
                engine._publish_fit_worker()
                original = engine.fit_worker()
                engine_ref = engine

                class RecordingPipe(io.StringIO):
                    def write(self, line):
                        if places:
                            rid = int(next(field[4:] for field in line.split() if field.startswith("rid=")))
                            engine_ref._routes[rid].put(f"T {rid} 2")
                            engine_ref._routes[rid].put(f"DONE {rid} 1")
                        else:
                            engine_ref.lines.put("T 2")
                            engine_ref.lines.put("DONE 1")
                        return super().write(line)

                replacement_pipe = RecordingPipe()

                class ReplaceDuringSerialization:
                    def __int__(self):
                        engine_ref.proc = SimpleNamespace(stdin=replacement_pipe, poll=lambda: None)
                        engine_ref.lines = queue.Queue()
                        engine_ref._publish_fit_worker()
                        return 1

                with self.assertRaisesRegex(request_fit.FitError, "replaced or retired"):
                    list(engine.generate([ReplaceDuringSerialization()], 1, {}, threading.Event(), fit_worker=original))
                self.assertEqual(first_pipe.getvalue(), "")
                self.assertEqual(replacement_pipe.getvalue(), "")
                self.assertEqual(engine._routes, {})
                current = engine.fit_worker()
                self.assertNotEqual(current.incarnation, original.incarnation)
                self.assertEqual(list(engine.generate([1], 1, {}, threading.Event(), fit_worker=current)), [2])
                self.assertTrue(replacement_pipe.getvalue().startswith("GEN 1"))

    def test_closing_fitted_serial_generation_after_replacement_only_drains_original_worker(self):
        for old_terminal in ("eof", "error", "stall"):
            with self.subTest(terminal=old_terminal):
                engine = StrataEngine.__new__(StrataEngine)
                engine.multi = 0
                engine.can_stop = True
                engine.ended = False
                engine._parse_done = lambda _: None
                engine._ended_itself = lambda *_: None
                original_pipe, replacement_pipe = io.StringIO(), io.StringIO()
                destroyed = []
                engine.proc = SimpleNamespace(stdin=original_pipe, poll=lambda: None, wait=lambda **_: None,
                                              kill=lambda: destroyed.append("original"))
                original_lines = queue.Queue()
                original_lines.put("T 2")
                engine.lines = original_lines
                engine._publish_fit_worker()
                original = engine.fit_worker()
                tokens = engine.generate([1], 2, {}, threading.Event(), fit_worker=original)
                self.assertEqual(next(tokens), 2)
                self.assertEqual(original_pipe.getvalue(), "GEN 2 1\n")
                engine.proc = SimpleNamespace(stdin=replacement_pipe, poll=lambda: None, wait=lambda **_: None,
                                              kill=lambda: destroyed.append("replacement"))
                engine.lines = queue.Queue()
                engine.lines.put("T 3")
                engine.lines.put("DONE 1")
                engine._publish_fit_worker()
                replacement = engine.fit_worker()
                if old_terminal == "eof":
                    original_lines.put(None)
                if old_terminal == "error":
                    original_lines.put("ERR old error")
                    original_lines.put("DONE 1")
                with patch("serve.server.ENGINE_STALL_S", 1), patch.object(engine, "_stall_check", return_value="old worker stalled") as stall:
                    if old_terminal == "stall":
                        with patch.object(original_lines, "get", side_effect=queue.Empty):
                            tokens.close()
                        stall.assert_called_once()
                        self.assertIs(stall.call_args.kwargs["fit_worker"], original)
                    else:
                        tokens.close()
                self.assertEqual(original_pipe.getvalue(), "GEN 2 1\nSTOP\n")
                self.assertEqual(replacement_pipe.getvalue(), "")
                self.assertEqual(destroyed, ["original"] if old_terminal == "stall" else [])
                self.assertIs(engine.fit_worker(), replacement)
                with replacement.lines.mutex:
                    self.assertEqual(list(replacement.lines.queue), ["T 3", "DONE 1"])
                self.assertEqual(list(engine.generate([1], 1, {}, threading.Event(), fit_worker=replacement)), [3])
