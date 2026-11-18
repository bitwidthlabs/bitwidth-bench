import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from bitwidth_bench import cli, core
from bitwidth_bench.redact import Redactor

FIX = Path(__file__).parent / "fixtures"
RAW = [str(FIX / "llama-bench-pp.json"), str(FIX / "llama-bench-tg.json")]


class SuiteTests(unittest.TestCase):
    def test_suite_pins(self):
        s = core.load_suite("bitwidth-suite-v0")
        self.assertEqual(s["manifest"]["suite_id"], "bitwidth-suite-v0")
        keys = {m["key"]: m for m in s["models"]}
        self.assertEqual(keys["qwen3.5-9b-q4_k_m"]["sha256"], "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8")
        self.assertEqual(keys["qwen3.8-27b-ud-q4_k_m"]["sha256"], "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529")
        self.assertEqual(keys["qwen3.5-9b-q4_k_m"]["size_bytes"], 5680522464)
        self.assertEqual(keys["qwen3.8-27b-ud-q4_k_m"]["size_bytes"], 16564259744)
        self.assertTrue(s["llama_cpp_pin"]["commit"].startswith("b1b770d9"))
        cmds = core.suite_commands(s, "X.gguf")
        self.assertEqual(" ".join(cmds[0]), "llama-bench -m X.gguf -o json -r 3 -fa on -ngl 99 -ctk f16 -ctv f16 -p 512,4096 -n 0 -d 0")
        self.assertEqual(" ".join(cmds[1]), "llama-bench -m X.gguf -o json -r 3 -fa on -ngl 99 -ctk f16 -ctv f16 -p 0 -n 128 -d 0,8192")

    def test_unknown_suite(self):
        with self.assertRaises(core.BenchFailure):
            core.load_suite("nope")


class VerifyTests(unittest.TestCase):
    def test_refuses_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            p.write_bytes(b"hello")
            good = {"size_bytes": 5, "sha256": hashlib.sha256(b"hello").hexdigest()}
            core.verify_model(p, good)
            with self.assertRaises(core.BenchFailure) as e:
                core.verify_model(p, {"size_bytes": 5, "sha256": "0" * 64})
            self.assertEqual(e.exception.code, 3)
            with self.assertRaises(core.BenchFailure):
                core.verify_model(p, {"size_bytes": 6, "sha256": good["sha256"]})

    def test_download_mismatch_deletes(self):
        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        data = b"payload"
        model = {"file": "x.gguf", "url": "https://huggingface.co/x", "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as d:
            out = core.download_model(model, Path(d), opener=lambda *a, **k: Resp(data))
            self.assertEqual(out.read_bytes(), data)
            out.unlink()
            bad = dict(model, sha256="1" * 64)
            with self.assertRaises(core.BenchFailure):
                core.download_model(bad, Path(d), opener=lambda *a, **k: Resp(data))
            self.assertEqual(list(Path(d).iterdir()), [])


class RedactTests(unittest.TestCase):
    def test_strips(self):
        r = Redactor(identifiers=["myhost", "alice"], paths=["/srv/models"])
        s = r.text("/home/alice/m/Qwen3.5-9B-Q4_K_M.gguf on myhost.local 203.0.113.20 C:\\Users\\alice\\x.txt a@b.io ~/x/y /srv/models/z")
        self.assertNotIn("alice", s)
        self.assertNotIn("myhost", s)
        self.assertNotIn("203.0.113", s)
        self.assertNotIn("Users", s)
        self.assertNotIn("a@b.io", s)
        self.assertNotIn("/srv", s)
        self.assertIn("Qwen3.5-9B-Q4_K_M.gguf", s)

    def test_deep_model_filename(self):
        r = Redactor(identifiers=[])
        out = r.deep({"model_filename": "/home/u/x/Qwen.gguf", "n": [1, "/home/u/a/b"]})
        self.assertEqual(out["model_filename"], "Qwen.gguf")
        self.assertEqual(out["n"][1], "[path]")


class ParseTests(unittest.TestCase):
    def test_test_keys(self):
        self.assertEqual(core.test_key({"n_prompt": 512, "n_gen": 0, "n_depth": 0}), "pp512")
        self.assertEqual(core.test_key({"n_prompt": 0, "n_gen": 128, "n_depth": 8192}), "tg128_d8192")

    def test_pinned_by_commit_not_version(self):
        pin = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
        self.assertEqual(core.extract_commit({"build_commit": "B1B770D"}), "b1b770d")
        self.assertEqual(core.extract_commit({"build_commit": "", "version": "1.0.0-dev (build 1, commit b1b770d)"}), "b1b770d")
        self.assertTrue(core.is_pinned("b1b770d", pin))
        self.assertTrue(core.is_pinned("b1b770d9", pin))
        self.assertFalse(core.is_pinned("b1b770", pin))  # too short
        self.assertFalse(core.is_pinned("deadbee", pin))
        self.assertFalse(core.is_pinned(None, pin))
        self.assertIsNone(core.extract_commit({"version": "v1.0.0"}))  # a tag alone is not a commit

    def test_missing_test(self):
        s = core.load_suite()
        with self.assertRaises(core.BenchFailure):
            core.perf_rows([json.loads(Path(RAW[0]).read_text())], s)

    def test_nvidia_info_parsing(self):
        def run(argv):
            if "--query-gpu=name,memory.total,driver_version,power.limit" in argv:
                return "NVIDIA GB10, [N/A], 580.95.05, [N/A]\n"
            if "--query-gpu=name" in argv:
                return "NVIDIA GB10\n"
            return "| NVIDIA-SMI 580.95.05   Driver Version: 580.95.05   CUDA Version: 13.0 |"
        info = core.nvidia_info(0, run=run)
        self.assertEqual(info["gpu"], "NVIDIA GB10")
        self.assertIsNone(info["vram_total_mib"])
        self.assertIsNone(info["power_limit_w"])
        self.assertEqual(info["cuda"], "13.0")

    def test_sampler_summary(self):
        s = core.PowerSampler()
        for line in ["300.5, 20000", "[N/A], 21000", "320.0, 20500"]:
            s.feed(line)
        p, m = s.summary(350.0, 24576)
        self.assertEqual(p["peak_w"], 320.0)
        self.assertEqual(p["samples"], 2)
        self.assertEqual(m["vram_used_mib_peak"], 21000)
        empty = core.PowerSampler()
        self.assertEqual(empty.summary(None, None), (None, None))


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(argv)
        return code, buf.getvalue()

    def test_dry_run_from_raw(self):
        code, out = self.run_cli(["run", "--suite", "bitwidth-suite-v0", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW,
                                  "--no-gpu-query", "--dry-run", "--description", "stock, see https://x.example /home/me/a"])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        rec = doc["results"][0]
        self.assertEqual(rec["schema"], "benchlab.v1")
        self.assertEqual(rec["community"]["suite_version"], "bitwidth-suite-v0")
        self.assertEqual([p["test"] for p in rec["perf"]], ["pp512", "pp4096", "tg128", "tg128_d8192"])
        self.assertEqual(rec["hardware"]["gpu"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(rec["hardware"]["backend"], "CUDA")
        flat = json.dumps(rec)
        self.assertNotIn("/home/", flat)
        self.assertNotIn("testuser", flat)
        self.assertNotIn("x.example", flat)
        self.assertIn('"model_filename": "Qwen3.5-9B-Q4_K_M.gguf"', flat)
        self.assertNotIn("trust_label", flat)
        self.assertNotIn("hardware_id", flat)

    def test_run_out_then_submit_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "result.json")
            code, _ = self.run_cli(["run", "--suite", "bitwidth-suite-v0", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW, "--no-gpu-query", "--out", out])
            self.assertEqual(code, 0)
            code, text = self.run_cli(["submit", out, "--dry-run", "--api", "https://example.invalid/backend"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(text)["would_post_to"], "https://example.invalid/backend/bench/submit")

    def test_submit_needs_token(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            self.run_cli(["run", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW, "--no-gpu-query", "--out", out])
            with mock.patch.dict(os.environ, {"BITWIDTH_BENCH_TOKEN": ""}):
                code, _ = self.run_cli(["submit", out])
            self.assertEqual(code, 2)

    def test_submit_posts_bearer_without_printing_token(self):
        seen = {}

        class Resp:
            status = 201

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"result": {"id": "abc", "trust_label": "community"}}).encode()

        def opener(req, timeout=0):
            seen["auth"] = req.get_header("Authorization")
            seen["url"] = req.full_url
            return Resp()

        rec = json.loads(self.run_cli(["run", "--model", "qwen3.5-9b-q4_k_m", "--from-raw", *RAW, "--no-gpu-query", "--dry-run"])[1])["results"][0]
        status, payload = cli.post_json("https://example.invalid/backend/bench/submit", "bwbench_secretvalue", rec, opener=opener)
        self.assertEqual(status, 201)
        self.assertEqual(seen["auth"], "Bearer bwbench_secretvalue")

    def test_missing_llama_bench(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(core.BenchFailure) as e:
                core.find_llama_bench(None)
        self.assertEqual(e.exception.code, 4)


if __name__ == "__main__":
    unittest.main()
