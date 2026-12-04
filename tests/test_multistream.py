"""Multi-stream (bitwidth-suite-v1) tests with a fake OpenAI-compatible SSE server on loopback."""
import contextlib
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from bitwidth_bench import cli, core, ms_client

FIX = Path(__file__).parent / "fixtures"
RAW = [str(FIX / "llama-bench-pp.json"), str(FIX / "llama-bench-tg.json")]
SUITE_V1_SHA256 = "d227aeaeac30e27db706792f1c613f195f894bb14c8f5aaf86972c2fe3d59f60"


class FakeServer(BaseHTTPRequestHandler):
    token_delay = 0.001
    requests = []
    lock = threading.Lock()

    def log_message(self, *a):  # quiet
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        self._json(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/tokenize":
            words = (body.get("content") or body.get("prompt") or "").split()
            return self._json(200, {"tokens": [hash(w) % 30000 for w in words]})
        if self.path != "/v1/completions":
            return self._json(404, {})
        with FakeServer.lock:
            FakeServer.requests.append(body)
        n = int(body.get("max_tokens") or 1)
        p = body.get("prompt")
        n_in = len(p) if isinstance(p, list) else len(str(p).split())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.005)  # "prefill"
        for i in range(n):
            ev = {"choices": [{"text": "x", "index": 0}]}
            self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(self.token_delay)
        u = {"choices": [], "usage": {"prompt_tokens": n_in, "completion_tokens": n}}
        self.wfile.write(b"data: " + json.dumps(u).encode() + b"\n\ndata: [DONE]\n\n")
        self.wfile.flush()


@contextlib.contextmanager
def fake_server():
    FakeServer.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


SMALL = dict(prompt_tokens=16, gen_tokens=8, rounds=2, ttft_min_samples=6, warmup=[1], idle_s=0, round_timeout_s=30)


class SuiteV1Tests(unittest.TestCase):
    def test_manifest_pinned_and_superset_of_v0(self):
        p = Path(core.__file__).parent / "suite-v1.json"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), SUITE_V1_SHA256)
        api_dir = os.environ.get("BITWIDTH_API_DIR")
        if api_dir:
            self.assertEqual((Path(api_dir) / "src" / "bench" / "suite-v1.json").read_bytes(), p.read_bytes())
        v0, v1 = core.load_suite("bitwidth-suite-v0"), core.load_suite("bitwidth-suite-v1")
        self.assertEqual(v1["models"], v0["models"])
        self.assertEqual(v1["commands"], v0["commands"])
        self.assertEqual(v1["llama_cpp_pin"], v0["llama_cpp_pin"])
        self.assertEqual(v1["compatible_with"], ["bitwidth-suite-v0"])
        self.assertEqual(v1["concurrency"]["levels"], [1, 2, 4, 8, 10])
        self.assertEqual((v1["concurrency"]["prompt_tokens"], v1["concurrency"]["gen_tokens"], v1["concurrency"]["rounds"]), (512, 256, 5))
        self.assertIn("--parallel 10", v1["server"]["command"])
        self.assertIsNone(v0["concurrency"])

    def test_parse_streams(self):
        c = {"levels": [1, 2, 4, 8, 10]}
        self.assertEqual(cli.parse_streams(None, c), [1, 2, 4, 8, 10])
        self.assertEqual(cli.parse_streams("8,1", c), [1, 8])
        for bad in ("3", "2,4", "x", "1,16"):
            with self.assertRaises(core.BenchFailure):
                cli.parse_streams(bad, c)


class SummaryTests(unittest.TestCase):
    def _req(self, t_send, t_first, t_end, n_out=257, n_in=512):
        return {"t_send": t_send, "t_first": t_first, "t_end": t_end, "n_in": n_in, "n_out": n_out, "chunks": n_out,
                "ok": True, "gaps_ms": [10.0, 20.0]}

    def test_level_math(self):
        # two streams, each 256 decode steps in 2.56 s -> 100 tok/s per stream, 200 aggregate.
        r = [[self._req(0, 0.5, 3.06), self._req(0, 1.0, 3.56)] for _ in range(5)]
        lvl = {"streams": 2, "status": "complete", "rounds": r, "topup_ttft_s": [0.5] * 10, "power": [100, 200, None]}
        s = ms_client.summarize_level(lvl, 20)
        self.assertAlmostEqual(s["agg_decode_tok_s"]["median"], 200.0, places=2)
        self.assertAlmostEqual(s["per_stream_decode_tok_s"]["median"], 100.0, places=2)
        self.assertAlmostEqual(s["prefill_tok_s"], 1024.0, places=2)   # 2 x 512 tokens by t_first max 1.0
        self.assertAlmostEqual(s["e2e_tok_s"], 514 / 3.56, places=2)
        self.assertEqual(s["ttft_s"]["samples"], 20)
        self.assertAlmostEqual(s["ttft_s"]["p50"], 0.5)
        self.assertIsNotNone(s["ttft_s"]["p95"])
        self.assertEqual(s["power"], {"avg_w": 150.0, "peak_w": 200.0, "samples": 2})
        self.assertEqual(s["itl_ms"], {"p50": 15.0, "p95": 20.0})

    def test_p95_withheld_below_min_samples(self):
        lvl = {"streams": 1, "status": "complete", "rounds": [[self._req(0, 0.1, 1.0)]], "topup_ttft_s": []}
        self.assertIsNone(ms_client.summarize_level(lvl, 20)["ttft_s"]["p95"])

    def test_failed_level_is_null_not_estimated(self):
        s = ms_client.summarize_level({"streams": 8, "status": "failed", "rounds": []}, 20)
        self.assertEqual(s["status"], "failed")
        self.assertIsNone(s["agg_decode_tok_s"])
        self.assertIsNone(s["ttft_s"])

    def test_percentile(self):
        self.assertEqual(ms_client.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertIsNone(ms_client.percentile([], 50))


class ClientTests(unittest.TestCase):
    def test_endpoint_loopback_rule(self):
        ms_client.Endpoint("http://127.0.0.1:8000")
        with self.assertRaises(core.BenchFailure):
            ms_client.Endpoint("http://example.org:8000")
        ep = ms_client.Endpoint("http://example.org:8000/v1", allow_remote=True)
        self.assertEqual(ep.prefix, "")

    def test_measure_against_fake_server(self):
        with fake_server() as url:
            ep = ms_client.Endpoint(url)
            dump = ms_client.measure(ep, model="m", levels=[1, 2], **SMALL)
        self.assertEqual(dump["prompt_mode"], "token_ids")
        self.assertEqual([l["streams"] for l in dump["levels"]], [1, 2])
        for l in dump["levels"]:
            self.assertEqual(l["status"], "complete")
            self.assertEqual(len(l["rounds"]), 2)
            self.assertTrue(all(len(r) == l["streams"] for r in l["rounds"]))
        # TTFT top-up: 1 stream x 2 rounds = 2 samples -> 4 one-token requests to reach 6.
        self.assertEqual(len(dump["levels"][0]["topup_ttft_s"]), 4)
        self.assertEqual(len(dump["levels"][1]["topup_ttft_s"]), 2)
        bodies = [b for b in FakeServer.requests if b["max_tokens"] == 8]
        self.assertTrue(all(len(b["prompt"]) == 16 for b in bodies))
        self.assertEqual(len({tuple(b["prompt"]) for b in bodies}), len(bodies), "every prompt is unique")
        self.assertTrue(all(b["ignore_eos"] and b["cache_prompt"] is False and b["temperature"] == 0 and b["stream"] for b in bodies))
        s = ms_client.summarize(dump)
        l1, l2 = s["levels"]
        self.assertGreater(l2["agg_decode_tok_s"]["median"], 0)
        self.assertEqual(l1["ttft_s"]["samples"], 6)

    def test_wrong_token_count_fails_level(self):
        class Short(FakeServer):
            pass
        with fake_server() as url, mock.patch.object(ms_client, "round_valid", return_value=False):
            dump = ms_client.measure(ms_client.Endpoint(url), model=None, levels=[1], **SMALL)
        self.assertEqual(dump["levels"][0]["status"], "failed")
        self.assertEqual(dump["levels"][0]["failed_rounds"], 2)


class CliTests(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def _dump(self, d):
        with fake_server() as url:
            dump = ms_client.measure(ms_client.Endpoint(url), model=None, levels=[1, 2, 4, 8, 10], **SMALL)
        dump["server"] = {"build_commit": "b1b770d", "build_number": 12359}
        p = Path(d) / "http.json"
        p.write_text(json.dumps(dump))
        return p

    def test_v1_from_raw_needs_http(self):
        code, _, err = self._run(["run", "--suite", "bitwidth-suite-v1", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW, "--no-gpu-query"])
        self.assertNotEqual(code, 0)
        self.assertIn("--from-raw-http", err)

    def test_v1_from_raw_record(self):
        with tempfile.TemporaryDirectory() as d:
            http = self._dump(d)
            out = Path(d) / "r.json"
            code, _, err = self._run(["run", "--suite", "bitwidth-suite-v1", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW,
                                      "--from-raw-http", str(http), "--no-gpu-query", "--out", str(out)])
            self.assertEqual(code, 0, err)
            doc = json.loads(out.read_text())
        rec = doc["results"][0]
        self.assertEqual(doc["suite_version"], "bitwidth-suite-v1")
        self.assertEqual(rec["community"]["suite_version"], "bitwidth-suite-v1")
        c = rec["concurrency"]
        self.assertEqual([l["streams"] for l in c["levels"]], [1, 2, 4, 8, 10])
        self.assertTrue(c["server"]["pinned"])
        self.assertNotIn("partial", c)
        self.assertIn("--parallel 10", c["server"]["command"])
        self.assertIn("http_load", rec["raw"])
        self.assertTrue(rec["raw"]["llama_bench"])
        text = json.dumps(rec)
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("gaps_ms", text)

    def test_skip_streams_is_v0_record(self):
        code, out, err = self._run(["run", "--suite", "bitwidth-suite-v1", "--skip-streams", "--model", "qwen3.5-9b-q4_k_m",
                                    "--from-raw", *RAW, "--no-gpu-query"])
        self.assertEqual(code, 0, err)
        rec = json.loads(out)["results"][0]
        self.assertEqual(rec["community"]["suite_version"], "bitwidth-suite-v0")
        self.assertNotIn("concurrency", rec)

    def test_serve_bench_packet_and_submit_refusal(self):
        with fake_server() as url, tempfile.TemporaryDirectory() as d:
            out = Path(d) / "lab.json"
            with mock.patch.object(cli, "_measure_kwargs", lambda conc, levels: dict(levels=levels, **SMALL)):
                code, _, err = self._run(["serve-bench", "--base-url", url, "--served-model", "m", "--runtime", "vLLM",
                                          "--streams", "1,2", "--no-gpu-query", "--out", str(out)])
            self.assertEqual(code, 0, err)
            rec = json.loads(out.read_text())
            self.assertEqual(rec["community"]["kind"], "serve-bench")
            self.assertTrue(rec["concurrency"]["partial"])
            self.assertNotIn(url.split("//")[1], out.read_text())
            os.environ["BITWIDTH_BENCH_TOKEN"] = "x"
            try:
                code, _, err = self._run(["submit", str(out)])
            finally:
                del os.environ["BITWIDTH_BENCH_TOKEN"]
            self.assertNotEqual(code, 0)
            self.assertIn("cannot be submitted", err)

    def test_v1_dry_run_prints_server_plan(self):
        with tempfile.TemporaryDirectory() as d:
            suite = core.load_suite("bitwidth-suite-v1")
            m = suite["models"][0]
            good = b"hello"
            (Path(d) / m["file"]).write_bytes(good)
            fake = Path(d) / "llama-bench"
            fake.write_text("#!/bin/sh\nexit 1\n")
            fake.chmod(0o755)
            srv = Path(d) / "llama-server"
            srv.write_text("#!/bin/sh\nexit 1\n")
            srv.chmod(0o755)
            with mock.patch.object(cli, "verify_model", lambda *a, **k: None):
                code, out, err = self._run(["run", "--suite", "bitwidth-suite-v1", "--model", m["key"], "--model-dir", d,
                                            "--llama-bench", str(fake), "--llama-server", str(srv), "--no-gpu-query", "--dry-run"])
            self.assertEqual(code, 0, err)
            self.assertIn("--parallel 10", out)
            self.assertIn("llama-server was not started", out)

    def test_missing_llama_server(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "llama-bench"
            fake.write_text("#!/bin/sh\nexit 1\n")
            fake.chmod(0o755)
            with mock.patch("shutil.which", return_value=None):
                code, _, err = self._run(["run", "--suite", "bitwidth-suite-v1", "--model", "qwen3.5-9b-q4_k_m", "--model-dir", d,
                                          "--llama-bench", str(fake), "--no-gpu-query"])
            self.assertEqual(code, 4)
            self.assertIn("--skip-streams", err)

    def test_server_build_parse(self):
        b = core.server_build("x", run=lambda argv: "version: 12359 (b1b770d9)\nbuilt with cc")
        self.assertEqual(b, {"build_number": 12359, "build_commit": "b1b770d9"})
        b = core.server_build("x", run=lambda argv: "version: 1.0.0-dev (build 1, commit b1b770d)\nbuilt with GNU 16.2.1 for Linux x86_64")
        self.assertEqual(b, {"build_number": 1, "build_commit": "b1b770d"})
        self.assertEqual(core.server_build("x", run=lambda argv: "no version here"), {"build_number": None, "build_commit": None})

    def _dump_shape(self, d, prompt_tokens, gen_tokens):
        with fake_server() as url:
            dump = ms_client.measure(ms_client.Endpoint(url), model=None, levels=[1, 2, 4, 8, 10],
                                     **{**SMALL, "prompt_tokens": prompt_tokens, "gen_tokens": gen_tokens})
        dump["server"] = {"build_commit": "b1b770d", "build_number": 12359}
        p = Path(d) / f"http-{prompt_tokens}-{gen_tokens}.json"
        p.write_text(json.dumps(dump))
        return p

    def _v1_from_raw(self, d, http, *extra):
        out = Path(d) / "r.json"
        code, _, err = self._run(["run", "--suite", "bitwidth-suite-v1", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW,
                                  "--from-raw-http", str(http), "--no-gpu-query", "--out", str(out), *extra])
        return code, (json.loads(out.read_text()) if out.exists() else None), err

    def test_shape_flag_defaults_to_suite(self):
        a = cli.parser().parse_args(["run"])
        self.assertEqual(a.shape, "suite")
        self.assertEqual(cli.parser().parse_args(["serve-bench", "--base-url", "http://127.0.0.1:1", "--runtime", "vLLM"]).shape, "suite")
        conc = {"prompt_tokens": 512, "gen_tokens": 256}
        self.assertEqual(cli.apply_shape(conc, "suite"), (conc, False))
        self.assertEqual(cli.apply_shape(conc, "sparkrun"), ({"prompt_tokens": 2048, "gen_tokens": 128}, True))
        self.assertEqual(conc, {"prompt_tokens": 512, "gen_tokens": 256})
        argv = "llama-server -m m.gguf --parallel 10 --kv-unified --kv-unified-per-slot 1024".split()
        self.assertEqual(cli.server_argv_for_shape(argv, False), argv)
        self.assertIn("--kv-unified-per-slot 2560", " ".join(cli.server_argv_for_shape(argv, True)))

    def test_official_shape_record_is_not_labeled_non_suite(self):
        with tempfile.TemporaryDirectory() as d:
            code, doc, err = self._v1_from_raw(d, self._dump_shape(d, 512, 256))
            self.assertEqual(code, 0, err)
        rec = doc["results"][0]
        self.assertNotIn("kind", rec["community"])
        self.assertEqual(rec["concurrency"]["shape"]["prompt_tokens"], 512)

    def test_sparkrun_shape_record_is_labeled_non_suite_and_submit_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            code, doc, err = self._v1_from_raw(d, self._dump_shape(d, 2048, 128), "--shape", "sparkrun")
            self.assertEqual(code, 0, err)
            rec = doc["results"][0]
            self.assertEqual(rec["community"]["kind"], "non-suite")
            self.assertIn("Non-suite", rec["community"]["description"])
            self.assertEqual(rec["concurrency"]["shape"]["prompt_tokens"], 2048)
            self.assertEqual(rec["concurrency"]["shape"]["gen_tokens"], 128)
            self.assertIn("--kv-unified-per-slot 2560", rec["concurrency"]["server"]["command"])
            self.assertIn("Non-suite (sparkrun-style shape)", err)
            out = Path(d) / "r.json"
            os.environ["BITWIDTH_BENCH_TOKEN"] = "x"
            try:
                code, _, err = self._run(["submit", str(out)])
            finally:
                del os.environ["BITWIDTH_BENCH_TOKEN"]
            self.assertNotEqual(code, 0)
            self.assertIn("labeled non-suite", err)

    def test_sparkrun_dump_without_flag_is_still_non_suite(self):
        with tempfile.TemporaryDirectory() as d:
            code, doc, err = self._v1_from_raw(d, self._dump_shape(d, 2048, 128))
            self.assertEqual(code, 0, err)
        self.assertEqual(doc["results"][0]["community"]["kind"], "non-suite")

    def test_shape_flag_must_match_saved_dump(self):
        with tempfile.TemporaryDirectory() as d:
            code, _, err = self._v1_from_raw(d, self._dump_shape(d, 512, 256), "--shape", "sparkrun")
        self.assertNotEqual(code, 0)
        self.assertIn("pass the matching --shape", err)

    def test_shape_on_v0_suite_is_refused(self):
        code, _, err = self._run(["run", "--suite", "bitwidth-suite-v0", "--shape", "sparkrun", "--model", "qwen3.5-9b-q4_k_m",
                                  "--from-raw", *RAW, "--no-gpu-query"])
        self.assertNotEqual(code, 0)
        self.assertIn("--shape sparkrun needs", err)

    def test_serve_bench_sparkrun_shape_note(self):
        with fake_server() as url, tempfile.TemporaryDirectory() as d:
            out = Path(d) / "lab.json"
            with mock.patch.object(cli, "_measure_kwargs", lambda conc, levels: dict(levels=levels, **SMALL)):
                code, _, err = self._run(["serve-bench", "--base-url", url, "--served-model", "m", "--runtime", "vLLM",
                                          "--shape", "sparkrun", "--no-gpu-query", "--out", str(out)])
            self.assertEqual(code, 0, err)
            rec = json.loads(out.read_text())
        self.assertEqual(rec["community"]["kind"], "serve-bench")
        self.assertIn("2048-token prompts and 128 generated tokens", rec["community"]["description"])

    def test_power_window(self):
        s = core.PowerSampler()
        s.feed("100, 5")
        s.feed("200, 6")
        s.times = [10.0, 20.0]
        self.assertEqual(s.window(15, 25), [200.0])


if __name__ == "__main__":
    unittest.main()
