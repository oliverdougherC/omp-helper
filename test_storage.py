"""Config handling. All paths and environment values belong to the fixture."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import omp_helper as helper


class ConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "models.yml"

    def save(self, original, cfg):
        with redirect_stdout(io.StringIO()):
            helper.save_config(self.path, cfg, original)

    def test_omp_active_path_is_authoritative(self):
        folder = self.root / "My profile"
        with patch("omp_helper.omp_binary", return_value=Path("omp")), patch("omp_helper.run_capture") as run:
            run.return_value = CompletedProcess([], 0, f"{folder}\r\n")
            self.assertEqual(helper.agent_dir(), folder)
            for bad in (
                None,
                CompletedProcess([], 1, ""),
                CompletedProcess([], 0, "warning\n" + str(folder)),
            ):
                run.return_value = bad
                with self.assertRaises(helper.ConfigError):
                    helper.agent_dir()

    def test_offline_profile_and_custom_config_directory(self):
        variables = {"PI_CONFIG_DIR": ".test", "PI_PROFILE": "work", "PI_CODING_AGENT_DIR": str(self.root)}
        with (
            patch.dict(os.environ, variables, clear=True),
            patch("omp_helper.omp_binary", return_value=None),
            patch("pathlib.Path.home", return_value=self.root),
        ):
            self.assertEqual(helper.agent_dir(), self.root / ".test" / "profiles" / "work" / "agent")
            os.environ["OMP_PROFILE"] = ""
            self.assertEqual(helper.agent_dir(), self.root)
            del os.environ["PI_CODING_AGENT_DIR"]
            self.assertEqual(helper.agent_dir(), self.root / ".test" / "agent")
            os.environ["OMP_PROFILE"] = "../bad"
            with self.assertRaises(helper.ConfigError):
                helper.agent_dir()

    def test_do_not_shadow_legacy_files(self):
        with patch("omp_helper.agent_dir", return_value=self.root):
            self.assertEqual(helper.models_yml_path(), self.path)
            (self.root / "models.json").write_text("{}")
            with self.assertRaisesRegex(helper.ConfigError, "models.json"):
                helper.models_yml_path()
            alternate = self.root / "models.yaml"
            alternate.touch()
            self.assertEqual(helper.models_yml_path(), alternate)
            self.path.touch()
            self.assertEqual(helper.models_yml_path(), self.path)

    def test_yaml_scalar_round_trip(self):
        self.path.write_text(
            "settings: [on, no, 2026-03-20, 1:30, 012, 0o10, 1e3, false]\n"
            "providers: {off: {modelOverrides: {'*': {maxTokens: 262144}}}}\n"
        )
        original = helper.load_config(self.path)
        self.assertEqual(original["settings"], ["on", "no", "2026-03-20", "1:30", 12, 8, 1000, False])
        cfg = {**original, "providers": {**original["providers"], "1e3": {"apiKey": "0o765", "name": "09"}}}
        self.save(original, cfg)
        self.assertEqual(helper.load_config(self.path), cfg)
        self.assertIn("'1e3':", self.path.read_text())

    def test_invalid_config_no_overwrite_or_secret_in_error(self):
        for content in [
            b'providers: {"bad\\nname": {}}',
            b"providers: {a: {apiKey: secret, duplicate: [}}",
            b"providers: {a: {apiKey: secret\x81}}",
            b"providers: {a: {apiKey: !!bool secret}}",
            b"providers: {a: {apiKey: !!float ''}}",
            b"providers: {a: {modelOverrides: {1: {}, 01: {}}}}",
            b"providers: &a {demo: *a}",
        ]:
            with self.subTest(content=content):
                self.path.write_bytes(content)
                with (
                    patch("locale.getpreferredencoding", return_value="cp1252"),
                    self.assertRaises(helper.ConfigError) as exc,
                ):
                    helper.load_config(self.path)
                self.assertNotIn("secret", str(exc.exception))
                self.assertEqual(self.path.read_bytes(), content)

    def test_wildcard_order_is_significant_for_edits_and_conflicts(self):
        broad = "'*': {maxTokens: 1000}"
        narrow = "'gpt*': {maxTokens: 500}"
        template = "providers:\n  demo:\n    modelOverrides:\n      {}\n      {}\n"
        self.path.write_text(template.format(broad, narrow))
        original = helper.load_config(self.path)
        self.path.write_text(template.format(narrow, broad))
        updated = helper.load_config(self.path)
        with self.assertRaisesRegex(helper.ConfigError, "changed while editing"):
            self.save(original, {**original, "flag": True})
        self.save(updated, original)
        providers = helper.load_config(self.path)["providers"]
        self.assertEqual(list(providers["demo"]["modelOverrides"]), ["*", "gpt*"])

    def test_utf8_bom_legacy_encoding_and_backup(self):
        for encoding in ("utf-8-sig", "cp1252"):
            before = "providers: {café: {}}\r\n".encode(encoding)
            self.path.write_bytes(before)
            with patch("locale.getpreferredencoding", return_value="cp1252"):
                cfg = helper.load_config(self.path)
                self.save(cfg, {**cfg, "flag": True})
            self.assertIn("café", self.path.read_text(encoding="utf-8"))
            self.assertNotIn(b"\r\n", self.path.read_bytes())
            self.assertIn(before, [p.read_bytes() for p in self.root.glob("models.yml.bak-*")])

    def test_atomic_replace_failure_preserves_config(self):
        self.path.write_bytes(b"providers: {}")
        with patch("os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            self.save({"providers": {}}, {"providers": {"demo": {}}})
        self.assertEqual(self.path.read_bytes(), b"providers: {}")
        self.assertEqual(list(self.root.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
