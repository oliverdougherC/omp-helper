"""Keyboard navigation, layout, and refresh behavior without a physical console."""

import io
import os
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import omp_helper as h


class TerminalTest(unittest.TestCase):
    def setUp(self):
        self.providers = {
            f"demo-{i}": {
                "baseUrl": "http://localhost:8080/v1",
                "apiKey": "private-token",
                "discovery": {"type": h.LIVE},
                "modelOverrides": {"*": {"maxTokens": 262144}},
            }
            for i in range(40)
        }

    def test_navigation_keys(self):
        for seq, key in [
            ("\x1b[15~", "r"),
            ("\x1b[[E", "r"),
            ("\x1b[A", "up"),
            ("\x1b[B", "down"),
            ("\r", "enter"),
            ("\x1b", "back"),
        ]:
            self.assertEqual(h.decode_key(seq), key)
        for seq, key in [("\x00?", "r"), ("\xe0H", "up"), ("\xe0P", "down")]:
            self.assertEqual(h.decode_key(seq), key)

    def test_sizes_and_focus(self):
        for width, height in [(46, 14), (80, 24), (115, 31)]:
            lines = h.home_lines(self.providers, 39, Path("x" * 200), width, height)
            self.assertLessEqual(len(lines), height)
            flat = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(lines))
            self.assertIn("demo-39", flat)
            self.assertIn("F5", flat)
            self.assertIn("Quit", flat)
            self.assertNotIn("private-token", flat)
            self.assertTrue(all(len(line) <= width for line in flat.splitlines()), flat)
        with patch.dict(os.environ, NO_COLOR="1"):
            self.assertNotIn("\x1b", "".join(h.home_lines({}, 0, Path("x"), 80, 24)))

    def test_dashboard_real_refresh_and_back(self):
        catalog = [{"provider": "demo-1", "id": "fresh", "maxTokens": 262144, "thinking": ["low", "high"]}]
        with (
            patch("omp_helper.models_yml_path", return_value=Path("test.yml")),
            patch("omp_helper.load_config", return_value={"providers": self.providers}),
            patch("omp_helper.read_key", side_effect=["down", "r", "back", "q"]),
            patch("omp_helper.catalog_models", return_value=catalog) as fetch,
            redirect_stdout(io.StringIO()) as out,
        ):
            h.dashboard(h.parser())
        fetch.assert_called_once_with(refresh=True)
        for expected in ("fresh", "262,144", "low, high"):
            self.assertIn(expected, out.getvalue())

    def test_model_list_scroll_and_filter(self):
        rows = [{"id": f"model-{i}"} for i in range(100)]
        with (
            patch("omp_helper.read_key", side_effect=["/", "back"]),
            patch("builtins.input", return_value="99"),
            redirect_stdout(io.StringIO()) as out,
        ):
            h.browse_models("demo", rows, "Endpoint")
        self.assertIn("model-99", out.getvalue())
