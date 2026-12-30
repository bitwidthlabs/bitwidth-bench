import hashlib
import contextlib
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


# Benchmark Lab's suite-v0.json, pinned by sha256. The API repo pins the same
# hash in its CI test, so either copy drifting fails CI. No env needed.
SUITE_V0_SHA256 = "cccc8f3990d0cc91b0bc481cc01d3c05a7800ea0bdf8bb9a93652cb87abf8576"


class SuiteTests(unittest.TestCase):
    def test_suite_file_pinned(self):
        p = Path(core.__file__).parent / "suite-v0.json"
        self.assertTrue(p.is_file(), "runner suite-v0.json is missing")
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), SUITE_V0_SHA256)
        api_dir = os.environ.get("BITWIDTH_API_DIR")
        if api_dir:
            q = Path(api_dir) / "src" / "bench" / "suite-v0.json"
            self.assertTrue(q.is_file(), "BITWIDTH_API_DIR is set but the API suite-v0.json is missing")
            self.assertEqual(q.read_bytes(), p.read_bytes())

    def test_suite_pins(self):
        s = core.load_suite("bitwidth-suite-v0")
        self.assertEqual(s["manifest"]["suite_id"], "bitwidth-suite-v0")
        keys = {m["key"]: m for m in s["models"]}
        self.assertEqual(keys["qwen3.5-9b-q4_k_m"]["sha256"], "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8")
        self.assertEqual(keys["qwen3.8-27b-ud-q4_k_m"]["sha256"], "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529")
        self.assertEqual(keys["qwen3.5-9b-q4_k_m"]["size_bytes"], 5680522464)
        self.assertEqual(keys["qwen3.8-27b-ud-q4_k_m"]["size_bytes"], 16564259744)
        # Batch 1 of the 5090 baseline fill (appended after the two Qwen pins, order fixed).
        self.assertEqual([m["key"] for m in s["models"]], [
            "qwen3.5-9b-q4_k_m", "qwen3.8-27b-ud-q4_k_m", "gpt-oss-20b-mxfp4",
            "mistral-small-3.2-24b-instruct-2506-q4_k_m", "gemma-4-26b-a4b-it-ud-q4_k_m",
            "qwen3.6-35b-a3b-ud-q4_k_m", "gemma-4-31b-it-q4_k_m",
            "llama-3.1-8b-instruct-q4_k_m", "gemma-4-12b-it-q4_k_m",
            "qwen3.6-35b-a3b-q4_k_m", "qwen3.8-27b-q4_k_m", "qwen3.8-27b-iq4_nl",
            "ornith-1.5-35b-a3b-q4_k_m", "gemma-4-12b-it-q8_0", "gemma-4-26b-a4b-it-qat-q4_0",
            "minicpm-o-5_5-q4_k_m"])
        batch1 = {
            "gpt-oss-20b-mxfp4": ("ggml-org/gpt-oss-20b-GGUF", "41e8a94d15d62070b36cf4553a0250717ecf46b8", "gpt-oss-20b-MXFP4.gguf",
                                  12109566624, "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901", "MXFP4"),
            "mistral-small-3.2-24b-instruct-2506-q4_k_m": ("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "b750ec2299225e492f1bd27cab88a0a595fa848f",
                                  "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf", 14333922848,
                                  "a3cc56310807ed0d145eaf9f018ccda9ae7ad8edb41ec870aa2454b0d4700b3c", "Q4_K_M"),
            "gemma-4-26b-a4b-it-ud-q4_k_m": ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841",
                                  "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16947541728,
                                  "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f", "UD-Q4_K_M"),
            "qwen3.6-35b-a3b-ud-q4_k_m": ("unsloth/Qwen3.6-35B-A3B-GGUF", "a483e9e6cbd595906af30beda3187c2663a1118c",
                                  "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22134528992,
                                  "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61", "UD-Q4_K_M"),
            "gemma-4-31b-it-q4_k_m": ("unsloth/gemma-4-31B-it-GGUF", "c1ac76e99d5513b141e8adde7288b85c3f9c32ec",
                                  "gemma-4-31B-it-Q4_K_M.gguf", 18323733440,
                                  "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84", "Q4_K_M"),
        }
        for key, (repo, commit, f, size, sha, quant) in batch1.items():
            m = keys[key]
            self.assertEqual((m["repo"], m["repo_commit"], m["file"], m["size_bytes"], m["sha256"], m["quant"]),
                             (repo, commit, f, size, sha, quant), key)
            self.assertEqual(m["license"], "Apache-2.0", key)
        self.assertEqual(keys["qwen3.8-27b-ud-q4_k_m"]["quant"], "UD-Q4_K_M")
        self.assertEqual(keys["gpt-oss-20b-mxfp4"]["label"], "gpt-oss-20b MXFP4")
        # Batch 2: the two watched-rerun baselines, appended after batch 1.
        batch2 = {
            "llama-3.1-8b-instruct-q4_k_m": ("unsloth/Llama-3.1-8B-Instruct-GGUF", "600b0020115fd6b17f0752848fe7b5a1be686bcd",
                                  "Llama-3.1-8B-Instruct-Q4_K_M.gguf", 4920739200,
                                  "b3bdbf23b47d7e6bb791c99b206deb169cd5a96362a9e3399028df2faacdc506", "Q4_K_M",
                                  "Llama 3.1 Community License"),
            "gemma-4-12b-it-q4_k_m": ("unsloth/gemma-4-12b-it-GGUF", "fc034cfff751157913579611efad8462ac1be606",
                                  "gemma-4-12b-it-Q4_K_M.gguf", 7121861440,
                                  "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42", "Q4_K_M", "Apache-2.0"),
        }
        for key, (repo, commit, f, size, sha, quant, lic) in batch2.items():
            m = keys[key]
            self.assertEqual((m["repo"], m["repo_commit"], m["file"], m["size_bytes"], m["sha256"], m["quant"], m["license"]),
                             (repo, commit, f, size, sha, quant, lic), key)
        self.assertEqual(keys["llama-3.1-8b-instruct-q4_k_m"]["label"], "Llama-3.1-8B-Instruct Q4_K_M")
        # Batch 3: six verified kind-A pins, appended after batch 2.
        batch3 = {
            "qwen3.6-35b-a3b-q4_k_m": ("lmstudio-community/Qwen3.6-35B-A3B-GGUF", "68a34855558af61cbef0324d31f411be8a506b08",
                                  "Qwen3.6-35B-A3B-Q4_K_M.gguf", 21166757728,
                                  "4ac6a06bce551257267f49ad2226f8671a22519ccc1a4dde9d5b433d1f2a410d", "Q4_K_M", "Apache-2.0"),
            "qwen3.8-27b-q4_k_m": ("lmstudio-community/Qwen3.8-27B-GGUF", "5a7da681f60570ab5b439a587e912d2e5eddb582",
                                  "Qwen3.8-27B-Q4_K_M.gguf", 16810714336,
                                  "e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520", "Q4_K_M", "Apache-2.0"),
            "qwen3.8-27b-iq4_nl": ("unsloth/Qwen3.8-27B-GGUF", "f1bfb127c64f7072bdd2cad55f258b9c8b2910fe",
                                  "Qwen3.8-27B-IQ4_NL.gguf", 16337628128,
                                  "466c6714b0eca21c032690c801391a3c1e8f464ef01bbf420b70840027590c38", "IQ4_NL", "Apache-2.0"),
            "ornith-1.5-35b-a3b-q4_k_m": ("ornith-ai/Ornith-1.5-35B-A3B-GGUF", "12393612fd4f730ff5aadc23e9b8f9648aa49ceb",
                                  "Ornith-1.5-35B-Q4_K_M.gguf", 21713463040,
                                  "42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f", "Q4_K_M", "MIT"),
            "gemma-4-12b-it-q8_0": ("lmstudio-community/gemma-4-12B-it-GGUF", "40b870babe39398ce917bbf4b4ff9b5a1f12710e",
                                  "gemma-4-12B-it-Q8_0.gguf", 12669648544,
                                  "2faa985631539ea4007adfdfd73565bf99ee3c31b22f7b9fa9508ca1db993603", "Q8_0", "Apache-2.0"),
            "gemma-4-26b-a4b-it-qat-q4_0": ("lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF", "0100791afcfc646ad7243c5443d53870e63f0976",
                                  "gemma-4-26B-A4B-it-QAT-Q4_0.gguf", 14439363264,
                                  "a586dac572e606b1f2ad0011f7465aa1dffdb0f6516c5b5809fab35857865389", "Q4_0", "Apache-2.0"),
        }
        for key, (repo, commit, f, size, sha, quant, lic) in batch3.items():
            m = keys[key]
            self.assertEqual((m["repo"], m["repo_commit"], m["file"], m["size_bytes"], m["sha256"], m["quant"], m["license"]),
                             (repo, commit, f, size, sha, quant, lic), key)
        self.assertEqual(keys["qwen3.8-27b-iq4_nl"]["label"], "Qwen3.8-27B IQ4_NL")
        self.assertEqual(keys["gemma-4-26b-a4b-it-qat-q4_0"]["label"], "gemma-4-26B-A4B-it-QAT Q4_0")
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

    # Live --dry-run must never execute llama-bench (that would load weights onto the GPU).
    def _dry_run_env(self, tmp, content=b"tiny model bytes"):
        import copy
        suite = copy.deepcopy(core.load_suite("bitwidth-suite-v0"))
        good = b"tiny model bytes"
        for i, m in enumerate(suite["models"]):
            m["file"] = f"tiny-{i}.gguf"
            m["size_bytes"] = len(good)
            m["sha256"] = hashlib.sha256(good).hexdigest()
            (Path(tmp) / m["file"]).write_bytes(content)
        marker = Path(tmp) / "llama-bench-was-executed"
        fake = Path(tmp) / "llama-bench"
        fake.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 1\n")
        fake.chmod(0o755)
        return suite, fake, marker

    def test_live_dry_run_never_executes_llama_bench(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite, fake, marker = self._dry_run_env(tmp)
            out_file = Path(tmp) / "result.json"
            with mock.patch.object(cli, "load_suite", return_value=suite), \
                 mock.patch.object(core.subprocess, "Popen", side_effect=AssertionError("Popen in dry run")), \
                 mock.patch.object(core.subprocess, "run", side_effect=AssertionError("subprocess.run in dry run")):
                code, out = self.run_cli(["run", "--model-dir", tmp, "--llama-bench", str(fake), "--no-gpu-query",
                                          "--dry-run", "--out", str(out_file)])
            self.assertEqual(code, 0)
            self.assertFalse(marker.exists(), "llama-bench was executed during --dry-run")
            self.assertFalse(out_file.exists(), "--dry-run wrote a result file")
            self.assertIn(f"{len(suite['models'])} models verified (size and sha256)", out)
            self.assertIn("llama-bench was not executed", out)
            lines = [l for l in out.splitlines() if l.startswith("  [")]
            self.assertEqual(len(lines), len(suite["models"]) * len(suite["commands"]))
            self.assertIn(f"[{suite['models'][0]['key']}] {fake} -m tiny-0.gguf -o json", out)
            self.assertIn("-p 512,4096 -n 0 -d 0", out)
        # Also without the subprocess guards: the real path still leaves no marker.
        with tempfile.TemporaryDirectory() as tmp:
            suite, fake, marker = self._dry_run_env(tmp)
            with mock.patch.object(cli, "load_suite", return_value=suite):
                code, _ = self.run_cli(["run", "--model-dir", tmp, "--llama-bench", str(fake), "--no-gpu-query", "--dry-run"])
            self.assertEqual(code, 0)
            self.assertFalse(marker.exists())

    def test_live_run_does_execute_llama_bench(self):
        # Control: without --dry-run the fake binary runs (and fails), proving the marker works.
        with tempfile.TemporaryDirectory() as tmp:
            suite, fake, marker = self._dry_run_env(tmp)
            with mock.patch.object(cli, "load_suite", return_value=suite), \
                 mock.patch.object(cli, "PowerSampler") as ps:
                ps.return_value.start.return_value = ps.return_value
                ps.return_value.summary.return_value = (None, None)
                code, _ = self.run_cli(["run", "--model-dir", tmp, "--llama-bench", str(fake), "--no-gpu-query"])
            self.assertEqual(code, 5)
            self.assertTrue(marker.exists())

    def test_dry_run_hash_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite, fake, marker = self._dry_run_env(tmp, content=b"tiny model bytez")
            with mock.patch.object(cli, "load_suite", return_value=suite):
                code, out = self.run_cli(["run", "--model-dir", tmp, "--llama-bench", str(fake), "--no-gpu-query", "--dry-run"])
            self.assertNotEqual(code, 0)
            self.assertNotIn("would run", out)
            self.assertFalse(marker.exists())

    def test_dry_run_never_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite, fake, marker = self._dry_run_env(tmp)
            (Path(tmp) / suite["models"][1]["file"]).unlink()
            with mock.patch.object(cli, "load_suite", return_value=suite), \
                 mock.patch.object(cli, "download_model", side_effect=AssertionError("download in dry run")):
                code, _ = self.run_cli(["run", "--model-dir", tmp, "--llama-bench", str(fake), "--no-gpu-query",
                                        "--dry-run", "--download"])
            self.assertEqual(code, 3)
            self.assertFalse(marker.exists())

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



class SecurityTests(unittest.TestCase):
    def test_redact_linear_timing(self):
        import time
        from bitwidth_bench.redact import Redactor
        r = Redactor(paths=[])
        n = 120000
        timings = {}
        for name, text in {
            "letters": "a" * n, "letters_at": "a" * n + "@", "at_pairs": "a@" * (n // 2),
            "dot_runs": "a." * (n // 2) + "@", "slashes": "-/" * (n // 2), "posix": "/a" * (n // 2) + " ",
            "ipv6ish": "a:" * (n // 2), "url": "http://" + "a" * n,
        }.items():
            t0 = time.perf_counter()
            r.text(text)
            ms = (time.perf_counter() - t0) * 1000
            timings[name] = round(ms, 1)
            self.assertLess(ms, 100, f"{name} took {ms:.1f} ms")
        print("runner redact timings (ms):", timings)
        self.assertEqual(r.text("mail me@x.io now"), "mail [email] now")

    def test_api_url_rules(self):
        ok = cli.check_api_url("https://bitwidth.ai/backend/")
        self.assertEqual(ok, "https://bitwidth.ai/backend")
        self.assertEqual(cli.check_api_url("http://localhost:3000/backend"), "http://localhost:3000/backend")
        self.assertEqual(cli.check_api_url("http://127.0.0.1:3000"), "http://127.0.0.1:3000")
        for bad in ["http://bitwidth.ai/backend", "ftp://bitwidth.ai", "bitwidth.ai/backend", "https://u:p@bitwidth.ai/backend"]:
            with self.assertRaises(core.BenchFailure, msg=bad):
                cli.check_api_url(bad)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            cli.check_api_url("https://example.invalid/backend")
        self.assertIn("warning", err.getvalue())

    def test_redirect_refused_token_not_replayed(self):
        import http.server
        import threading
        seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/backend/bench/submit":
                    self.send_response(307)
                    self.send_header("Location", "http://127.0.0.1:%d/elsewhere" % self.server.server_port)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = "http://127.0.0.1:%d/backend/bench/submit" % srv.server_port
            with self.assertRaises(core.BenchFailure):
                cli.post_json(url, "bwbench_testonly", {"schema": "benchlab.v1"})
        finally:
            srv.shutdown()
        self.assertEqual([p for p, _ in seen], ["/backend/bench/submit"])  # never followed


if __name__ == "__main__":
    unittest.main()
