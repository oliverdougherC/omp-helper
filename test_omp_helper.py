"""Exercise the CLI with temporary configs and a changing OpenAI-compatible server."""

import io
import json
import os
import stat
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import omp_helper as helper


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.completions.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(
            b'data: {"id":"x","object":"chat.completion.chunk","choices":'
            b'[{"index":0,"delta":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}'
            b"\n\ndata: [DONE]\n\n"
        )

    def do_GET(self):
        server = self.server
        server.calls.append((self.path, self.headers.get("Authorization")))
        if self.path != server.route:
            self.send_error(404)
            return
        if server.status == 302:
            self.send_response(302)
            self.send_header("Location", "/somewhere-else")
            self.end_headers()
            return
        if server.status != 200:
            self.send_error(server.status)
            return
        data = json.dumps({"data": server.models}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class HelperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "models.yml"
        self.enter_patch(patch("omp_helper.agent_dir", return_value=self.root))
        self.enter_patch(patch("sys.stdin.isatty", return_value=False))
        self.enter_patch(
            patch.dict(
                os.environ,
                PI_CODING_AGENT_DIR=str(self.root),
                OMP_PROFILE="",
                PI_PROFILE="",
                OMP_TEST_SECRET="secret-from-environment",
                NO_PROXY="127.0.0.1",
            )
        )
        self.server.calls = []
        self.server.completions = []
        self.server.route = "/v1/models"
        self.server.status = 200
        self.server.models = [{"id": "old-model", "max_model_len": 1048576}]
        self.add = ["add", "--id", "demo", "--base-url", self.url, "--engine", "sglang"]

    def enter_patch(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def run_cli(self, *args, code=0):
        stream = io.StringIO()
        with redirect_stderr(stream), redirect_stdout(stream):
            result = helper.main(args)
        self.assertEqual(result, code, stream.getvalue())
        self.assertNotIn("secret-from-environment", stream.getvalue())
        return stream.getvalue()

    def provider(self):
        return helper.load_config(self.path)["providers"]["demo"]

    def test_live_uses_env_and_never_pins_a_list(self):
        self.run_cli(*self.add, "--auth-env", "OMP_TEST_SECRET", "--discover")
        self.assertEqual(self.server.calls, [("/v1/models", "Bearer secret-from-environment")])
        self.assertEqual(
            self.provider(),
            {
                "baseUrl": self.url + "/v1",
                "apiKey": "OMP_TEST_SECRET",
                "type": "sglang",
                "api": "openai-completions",
                "discovery": {"type": "openai-models-list"},
                "modelOverrides": {"*": {"maxTokens": 262144}},
            },
        )
        self.assertIn("Live / F5", self.run_cli("list"))
        self.assertNotIn("secret-from-environment", self.path.read_text())
        self.server.models = [{"id": "replacement"}]
        self.assertIn("replacement", self.run_cli("probe", "demo"))
        self.run_cli("doctor", "--no-cross-check", "--probe")
        self.assertNotIn("replacement", self.path.read_text())

    def test_missing_env_never_sent(self):
        os.environ.pop("OMP_TEST_SECRET")
        self.run_cli(*self.add, "--auth-env", "OMP_TEST_SECRET", code=1)
        self.assertFalse(self.path.exists())
        self.run_cli(*self.add, "--auth-env", "OMP_TEST_SECRET", "--no-probe")
        self.assertIn("unset", self.run_cli("probe", "demo", code=1))
        self.assertFalse(self.server.calls)

    def test_direct_url_and_bare_path_detection(self):
        self.server.route = "/api/models"
        self.run_cli(*self.add, "--base-url", self.url + "/api/models")
        self.assertFalse(self.provider()["discovery"]["injectV1"])
        self.assertEqual(self.provider()["baseUrl"], self.url + "/api")
        self.run_cli("probe", "demo")
        self.assertEqual([p for p, _ in self.server.calls], ["/api/models", "/api/models"])

    def test_no_redirect_or_second_request_on_auth_failure(self):
        for status in [302, 401, 403]:
            self.server.status = status
            self.assertIn(str(status), self.run_cli(*self.add, "--auth-env", "OMP_TEST_SECRET", code=1))
            self.assertFalse(self.path.exists())
        self.assertEqual(len(self.server.calls), 3)

    def test_dry_run_and_invalid_url(self):
        self.run_cli(*self.add, "--dry-run")
        self.run_cli(*self.add, "--base-url", "https://user:pass@example.org", code=1)
        self.assertFalse(self.path.exists())

    def test_fixed_defaults_and_limits(self):
        self.server.models += [
            {"id": "small", "context_length": 8192},
            {"id": "server", "max_output_tokens": 6000},
            {"id": "nested", "limits": {"max_input_tokens": 12000, "max_output_tokens": 4000}},
        ]
        self.run_cli(*self.add, "--static")
        p = self.provider()
        self.assertNotIn("discovery", p)
        self.assertEqual([m["maxTokens"] for m in p["models"]], [262144, 8192, 6000, 4000])
        self.assertEqual(p["models"][3]["contextWindow"], 16000)

    def test_manual_defaults_and_flags(self):
        self.run_cli(*self.add, "--model", "demo-id", "--vision", "--thinking", "low", "high")
        m = self.provider()["models"][0]
        self.assertTrue(m["reasoning"])
        self.assertIn("image", m["input"])
        self.assertEqual(m["maxTokens"], 262144)
        self.assertFalse(self.server.calls)
        self.run_cli(*self.add, "--overwrite", "--model", "manual", "--context", "1m", "--max-tokens", "64k")
        self.assertEqual(self.provider()["models"][0]["maxTokens"], 65536)

    def test_live_fills_only_missing_limits(self):
        self.server.models += [
            {"id": "capped", "max_output_tokens": 4096},
            {"id": "short", "max_model_len": 32000},
        ]
        self.run_cli(*self.add, "--fill-limits")
        p = self.provider()
        self.assertNotIn("models", p)
        self.assertEqual(
            p["modelOverrides"], {"old-model": {"maxTokens": 262144}, "short": {"maxTokens": 32000}}
        )

    def test_live_default_with_small_models_and_offline(self):
        self.server.models += [
            {"id": "small", "max_model_len": 8192},
            {"id": "capped", "max_output_tokens": 4096},
        ]
        self.run_cli(*self.add)
        self.assertEqual(
            self.provider()["modelOverrides"],
            {"*": {"maxTokens": 262144}, "small": {"maxTokens": 8192}, "capped": {"maxTokens": 4096}},
        )
        self.run_cli(*self.add, "--overwrite", "--no-probe", "--max-tokens", "64k")
        self.assertEqual(self.provider()["modelOverrides"], {"*": {"maxTokens": 65536}})
        self.run_cli(*self.add, "--overwrite", "--server-limits")
        self.assertNotIn("modelOverrides", self.provider())

    def test_live_thinking_edit_and_reset(self):
        self.run_cli(*self.add, "--thinking", "high", "low", "high", "--default-thinking", "low", "--vision")
        policy = self.provider()["modelOverrides"]["*"]
        self.assertEqual(
            policy["thinking"], {"mode": "effort", "efforts": ["low", "high"], "defaultLevel": "low"}
        )
        self.assertTrue(policy["reasoning"])
        self.assertTrue(policy["compat"]["supportsReasoningEffort"])
        self.assertIn("image", policy["input"])
        self.run_cli("edit", "demo", "--no-reasoning", "--max-tokens", "32k")
        policy = self.provider()["modelOverrides"]["*"]
        self.assertNotIn("thinking", policy)
        self.assertFalse(policy["reasoning"])
        self.assertEqual(policy["maxTokens"], 32768)
        self.run_cli("edit", "demo", "--auto-thinking")
        self.assertNotIn("reasoning", self.provider()["modelOverrides"]["*"])
        self.run_cli("edit", "demo", "--thinking", "low", "--default-thinking", "max", code=1)
        self.assertNotIn("models", self.provider())

    def test_reasoning_metadata_fixed_and_live(self):
        self.server.models = [
            {
                "id": "a",
                "metadata": {
                    "supported_reasoning_levels": [{"effort": "HIGH"}, "none", "low", "low"],
                    "default_reasoning_level": "high",
                    "reasoning_effort_map": {"medium": "high"},
                },
            },
            {
                "id": "b",
                "reasoning": {
                    "supported_efforts": ["xhigh", "high"],
                    "mandatory": True,
                    "default_effort": "high",
                },
            },
            {
                "id": "c",
                "reasoning": True,
                "metadata": {"reasoning": False, "supported_reasoning_levels": ["low"]},
            },
            {"id": "d", "thinking": {"mode": "budget", "efforts": ["low", "max"], "supportsDisplay": True}},
        ]
        self.run_cli(*self.add)
        self.assertEqual(self.provider()["modelOverrides"], {"*": {"maxTokens": 262144}})
        self.assertIn("xhigh", self.run_cli("probe", "demo"))
        self.run_cli(*self.add, "--overwrite", "--static")
        a, b, c, d = self.provider()["models"]
        self.assertEqual(a["thinking"]["efforts"], ["low", "high"])
        self.assertEqual(a["thinking"]["defaultLevel"], "high")
        self.assertEqual(a["thinking"]["effortMap"], {"medium": "high"})
        self.assertEqual(a["compat"]["reasoningDisableMode"], "none-effort")
        self.assertTrue(b["thinking"]["requiresEffort"])
        self.assertFalse(c["reasoning"])
        self.assertNotIn("thinking", c)
        self.assertEqual(d["thinking"]["mode"], "budget")
        self.assertTrue(d["thinking"]["supportsDisplay"])

    def test_migration_keeps_specific_overrides_and_custom_default(self):
        self.run_cli(*self.add, "--max-tokens", "32k")
        self.run_cli("migrate", "demo", "--thinking", "medium", "low")
        self.assertEqual(self.provider()["modelOverrides"]["*"]["maxTokens"], 32768)
        self.run_cli("edit", "demo", "--target", "old-model", "--thinking", "high")
        self.assertEqual(self.provider()["modelOverrides"]["old-model"]["thinking"]["efforts"], ["high"])
        self.assertNotIn("models", self.provider())

    def test_invalid_thinking_and_discovery(self):
        self.path.write_text(
            "providers: {demo: {api: openai-completions, discovery: {type: bogus}, "
            "modelOverrides: {x: {thinking: {mode: effort, efforts: [bad]}}}}}"
        )
        output = self.run_cli("doctor", "--no-cross-check", code=1)
        self.assertIn("discovery", output.lower())
        self.assertIn("thinking", output.lower())

    def test_convert_edit_and_backup(self):
        self.run_cli(*self.add, "--model", "old-model", "--no-developer-role")
        before = self.path.read_bytes()
        self.run_cli("migrate", "demo", "--keep-overrides")
        self.assertEqual(next(self.root.glob("models.yml.bak-*")).read_bytes(), before)
        self.assertNotIn("models", self.provider())
        self.assertEqual(self.provider()["modelOverrides"]["old-model"]["maxTokens"], 262144)
        self.run_cli("edit", "demo", "--auth-env", "OMP_TEST_SECRET")
        self.assertNotIn("auth", self.provider())
        self.assertFalse(self.provider()["compat"]["supportsDeveloperRole"])
        self.assertEqual(self.server.calls[-1][1], "Bearer secret-from-environment")
        self.run_cli("edit", "demo", "--base-url", self.url + "/other", code=1)
        self.assertEqual(len(list(self.root.glob("models.yml.bak-*"))), 2)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_convert_drops_stale_entries(self):
        self.run_cli(*self.add, "--model", "vanished")
        self.run_cli("migrate", "demo")
        self.assertNotIn("vanished", self.path.read_text())
        self.assertEqual(self.provider()["discovery"]["type"], "openai-models-list")

    def test_doctor_detects_replaced_ids_with_equal_counts(self):
        self.run_cli(*self.add)
        with (
            patch("omp_helper.omp_binary", return_value="omp"),
            patch("omp_helper.omp_catalog", return_value={("demo", "another-model")}),
        ):
            self.assertIn("press F5", self.run_cli("doctor", "--probe", code=1))

    def test_no_clobber_on_concurrent_edits_or_failed_probes(self):
        self.run_cli(*self.add)
        original = helper.load_config(self.path)
        self.server.status = 401
        self.run_cli("edit", "demo", "--auth-env", "OMP_TEST_SECRET", code=1)
        self.assertEqual(original, helper.load_config(self.path))
        self.path.write_text("providers: {}")
        with self.assertRaises(helper.ConfigError):
            helper.save_config(self.path, {"providers": {}}, original)
        self.assertEqual("providers: {}", self.path.read_text())

    def test_broken_config_and_duplicate_keys(self):
        for text in ["providers: [", "providers: []", "providers: {x: {}, x: {}}", "false"]:
            self.path.write_text(text)
            self.run_cli(*self.add, code=1)
            self.assertEqual(self.path.read_text(), text)

    def test_yaml_12_and_unrelated_settings(self):
        self.path.write_text(
            "providers:\n  existing:\n    modelOverrides:\n      x:\n"
            "        thinking:\n          effortMap: {off: none}\n"
        )
        self.run_cli(*self.add)
        cfg = helper.load_config(self.path)
        self.assertEqual(
            cfg["providers"]["existing"]["modelOverrides"]["x"]["thinking"]["effortMap"], {"off": "none"}
        )

    def test_export_import_and_conflict(self):
        self.run_cli(*self.add)
        dest = str(self.root / "export.yml")
        self.run_cli("export", dest)
        self.run_cli("import", dest, code=1)
        self.run_cli("remove", "demo")
        self.run_cli("import", dest)
        self.assertEqual(self.provider()["auth"], "none")

    def test_menu_add_cancel_and_continue(self):
        prompts = [
            "a",
            ":q",
            "a",
            "demo",
            "bad-url",
            self.url,
            "invalid-key!",
            "",
            "sglang",
            "",
            "",
            "1",
            "x",
            "n",
            "q",
        ]
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=prompts):
            self.assertIn("Cancelled", self.run_cli())
        self.assertEqual(self.provider()["type"], "sglang")
        self.assertNotIn("models", self.provider())

    def test_guided_thinking_edits_leave_existing_limits_alone(self):
        self.server.models = [{"id": "tiny", "max_output_tokens": 4096, "max_model_len": 8192}]
        for flag in ("--server-limits", "--static"):
            self.run_cli(*self.add, "--overwrite", flag)
            prompts = ["defaults", "", "low high", "", ""]
            with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=prompts):
                self.run_cli("edit", "demo")
            p = self.provider()
            if flag == "--static":
                self.assertEqual(p["models"][0]["maxTokens"], 4096)
                self.assertEqual(p["models"][0]["thinking"]["efforts"], ["low", "high"])
            else:
                self.assertNotIn("maxTokens", p["modelOverrides"]["*"])
                self.assertEqual(p["modelOverrides"]["*"]["thinking"]["efforts"], ["low", "high"])

    def test_never_prompt_with_credentials_in_url(self):
        self.path.write_text(
            "providers: {demo: {baseUrl: 'http://user:private-value@localhost/v1?token=test-token'}}"
        )
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["url", ":q"]) as ask,
        ):
            output = self.run_cli("edit", "demo", code=130)
        for secret in ("private-value", "test-token"):
            self.assertNotIn(secret, str(ask.call_args_list) + output)

    def test_model_ids_are_data(self):
        self.server.models = [{"id": "untrusted; $(echo injected)"}]
        output = self.run_cli(*self.add, "--static")
        self.assertNotIn("omp --model", output)

    def test_broken_model_inputs_are_reported(self):
        self.path.write_text(
            "providers: {demo: {baseUrl: 'https://example.org/v1', auth: none, "
            "api: openai-completions, models: [{id: test, input: 7}]}}"
        )
        self.assertIn("input", self.run_cli("edit", "demo", "--engine", "vllm", code=1))

    def test_target_inherits_limits_safely(self):
        self.run_cli(*self.add)
        self.run_cli("edit", "demo", "--target", "old-model", "--context", "8192")
        self.assertEqual(self.provider()["modelOverrides"]["old-model"]["maxTokens"], 8192)
        self.server.models = [{"id": "other", "max_model_len": 4096}]
        self.assertIn(
            "context", self.run_cli("edit", "demo", "--target", "other", "--max-tokens", "32k", code=1)
        )
        self.assertNotIn("other", self.provider()["modelOverrides"])
        self.run_cli("edit", "demo", "--target", "other*", "--max-tokens", "32k")
        self.assertEqual(self.provider()["modelOverrides"]["other"]["maxTokens"], 4096)
        self.run_cli("edit", "demo", "--no-probe", "--target", "offline-model", "--context", "16k")
        self.assertEqual(self.provider()["modelOverrides"]["offline-model"]["maxTokens"], 16384)

    def test_guided_live_settings(self):
        prompts = ["a", "demo", self.url, "", "sglang", "custom", "", "high low", "high", "", "q"]
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=prompts):
            self.run_cli("--plain")
        policy = self.provider()["modelOverrides"]["*"]
        self.assertEqual(policy["thinking"]["defaultLevel"], "high")
        self.assertEqual(policy["maxTokens"], 262144)
        self.assertNotIn("models", self.provider())

    def test_legacy_reasoning_and_level_flags(self):
        self.run_cli(*self.add, "--model", "manual", "--reasoning", "--thinking", "high", "low")
        self.assertEqual(self.provider()["models"][0]["thinking"]["efforts"], ["low", "high"])

    def test_invalid_warning_from_registry(self):
        result = subprocess.CompletedProcess([], 0, '{"models":[]}', "Warning: models.yml validation failed")
        with (
            patch("omp_helper.omp_binary", return_value=Path("omp")),
            patch("omp_helper.run_capture", return_value=result),
        ):
            self.assertIn("rejected", self.run_cli("refresh", code=1))

    @unittest.skipUnless(os.getenv("OMP_INTEGRATION") == "1", "opt in to real OMP requests")
    def test_omp_sends_sglang_high_and_off(self):
        binary = helper.omp_binary()
        self.assertIsNotNone(binary)
        result = helper.run_capture([str(binary), "config", "path"], 10)
        self.assertEqual(Path(result.stdout.strip()).resolve(), self.root.resolve())
        self.server.models = [
            {"id": "test-a", "supported_reasoning_levels": ["low", "high"], "max_model_len": 524288}
        ]
        self.run_cli(*self.add, "--thinking", "low", "high")
        for level in ["high", "off"]:
            cmd = [
                str(binary),
                "--no-tools",
                "--no-session",
                "--no-skills",
                "--no-rules",
                "--no-context-files",
                "--no-extensions",
                "--no-title",
                "--offline",
                "--max-time",
                "10",
                "--model",
                "demo/test-a",
                "--thinking",
                level,
                "-p",
                "Reply OK",
            ]
            result = subprocess.run(cmd, check=False, cwd=self.root, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            body = self.server.completions[-1]
            self.assertEqual(body["max_completion_tokens"], 262144)
            kwargs = body["chat_template_kwargs"]
            self.assertEqual(kwargs["enable_thinking"], level == "high")
            self.assertEqual(kwargs.get("reasoning_effort"), "high" if level == "high" else None)
        self.assertEqual(len(self.server.completions), 2)

    @unittest.skipUnless(os.getenv("OMP_INTEGRATION") == "1", "opt in to real OMP refresh")
    def test_omp_refresh_replaces_models_without_rewriting_yaml(self):
        # Verify profile isolation before invoking online refresh.
        binary = helper.omp_binary()
        self.assertIsNotNone(binary)
        result = helper.run_capture([str(binary), "config", "path"], 10)
        self.assertEqual(Path(result.stdout.strip()).resolve(), self.root.resolve())
        self.run_cli(*self.add, "--keyless")
        self.run_cli(*self.add, "--id", "gateway", "--auth-env", "OMP_TEST_SECRET", "--fill-limits")
        saved = self.path.read_bytes()
        self.assertIn("old-model", self.run_cli("refresh"))
        self.server.models = [{"id": "replacement", "max_model_len": 524288}]
        updated = self.run_cli("refresh")
        self.assertEqual(updated.count("replacement"), 2, updated)
        self.assertNotIn("old-model", updated)
        self.assertEqual(self.path.read_bytes(), saved)
        self.server.models = [
            {"id": "org/new", "max_model_len": 1048576, "supported_reasoning_levels": ["none", "high", "low"]}
        ]
        rows = helper.catalog_models(refresh=True)
        row = next(m for m in rows if m["provider"] == "demo" and m["id"] == "org/new")
        self.assertEqual(row["maxTokens"], 262144)
        self.assertEqual(row["thinking"], ["low", "high"])
        self.assertEqual(row["compat"]["reasoningDisableMode"], "none-effort")
        self.run_cli("edit", "demo", "--thinking", "medium", "max")
        row = next(m for m in helper.catalog_models(refresh=True) if m["provider"] == "demo")
        self.assertEqual(row["thinking"], ["medium", "max"])


if __name__ == "__main__":
    unittest.main()
