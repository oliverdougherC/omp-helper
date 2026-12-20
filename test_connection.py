"""Check the requests and discovery policy generated for different API roots."""

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from urllib.error import HTTPError

import omp_helper as helper


class ConnectionTest(unittest.TestCase):
    def setUp(self):
        opener = patch("urllib.request.build_opener")
        self.request = opener.start().return_value.open
        self.addCleanup(opener.stop)
        self.request.return_value = io.BytesIO(b'{"data":[{"id":"demo"}]}')
        self.parser = helper.parser()
        self.url = "https://gateway.example/api"

    def setup_provider(self, *options, fixed=False):
        args = self.parser.parse_args(["add", "--id", "demo", "--base-url", self.url, *options])
        provider = {}
        helper.connection(args, provider, guided=False, new=True)
        with redirect_stdout(io.StringIO()):
            if fixed:
                helper.fixed_catalog(args, provider, guided=False)
            else:
                helper.live_catalog(args, provider, guided=False)
        return provider

    def test_direct_models_path_stays_exact_even_when_versioned_route_works(self):
        provider = self.setup_provider("--base-url", self.url + "/models/")
        self.assertEqual(self.request.call_args.args[0].full_url, self.url + "/models")
        self.assertEqual(provider["baseUrl"], self.url)
        self.assertFalse(provider["discovery"]["injectV1"])

    def test_offline_and_interactive_direct_paths(self):
        with patch("builtins.input", return_value=self.url + "/models"):
            provider = self.setup_provider("--base-url", helper.ask_url(), "--no-probe")
        self.assertEqual(provider["baseUrl"], self.url)
        self.assertFalse(provider["discovery"]["injectV1"])
        self.request.assert_not_called()

    def test_fixed_direct_url_has_no_partial_discovery_policy(self):
        provider = self.setup_provider("--base-url", self.url + "/models", "--static", fixed=True)
        self.assertNotIn("discovery", provider)
        self.assertEqual(provider["baseUrl"], self.url)
        self.assertEqual(self.request.call_args.args[0].full_url, self.url + "/models")
        self.request.return_value = io.BytesIO(b'{"models":[{"id":"demo"}]}')
        helper.probe_models(provider)
        self.assertEqual(self.request.call_args.args[0].full_url, self.url + "/models")

    def test_change_from_bare_to_new_root_uses_new_urls_route(self):
        provider = self.setup_provider("--bare", "--no-probe")
        args = self.parser.parse_args(["edit", "demo", "--base-url", "https://new.example"])
        helper.connection(args, provider, guided=False, new=False)
        with redirect_stdout(io.StringIO()):
            helper.preview(provider, args, guided=False)
        self.assertEqual(self.request.call_args.args[0].full_url, "https://new.example/v1/models")
        self.assertEqual(provider["baseUrl"], "https://new.example/v1")
        self.assertNotIn("injectV1", provider["discovery"])

    def test_versioned_root_falls_back_once_on_404(self):
        self.request.side_effect = [
            HTTPError(self.url + "/v1/models", 404, "", {}, None),
            io.BytesIO(b'{"data":[{"id":"demo"}]}'),
        ]
        provider = self.setup_provider()
        self.assertEqual(
            [c.args[0].full_url for c in self.request.call_args_list],
            [self.url + "/v1/models", self.url + "/models"],
        )
        self.assertEqual(provider["baseUrl"], self.url)
        self.assertFalse(provider["discovery"]["injectV1"])

    def test_anthropic_uses_bearer_for_generic_discovery_and_api_key_for_inference(self):
        with patch.dict(os.environ, OMP_PROBE_TOKEN="test-value"):
            provider = self.setup_provider("--api", "anthropic-messages", "--auth-env", "OMP_PROBE_TOKEN")
        request = self.request.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-value")
        self.assertNotIn("X-api-key", request.headers)
        self.assertEqual(provider["auth"], "apiKey")
        self.assertEqual(provider["baseUrl"], self.url + "/v1")

    def test_literal_cannot_resolve_to_an_unrelated_environment_secret(self):
        with patch.dict(os.environ, EXISTING_VAR="other-secret"), self.assertRaises(helper.ConfigError):
            self.setup_provider("--api-key", "EXISTING_VAR")
        self.request.assert_not_called()

    def test_live_discovery_rejects_shapes_omp_would_not_read(self):
        for payload in (
            b'{"models":[{"id":"demo"}]}',
            b'{"data":null}',
            b'{"data":[null]}',
            b'{"data":[{"id":"demo"},null]}',
        ):
            self.request.return_value = io.BytesIO(payload)
            with self.assertRaises(helper.ConfigError, msg=payload):
                self.setup_provider()

    def test_invalid_hosts_and_control_characters(self):
        for url in ("https://bad\x00host", self.url + "/\033[0m", "https://host:0", "https://host:"):
            with self.assertRaises(helper.ConfigError, msg=repr(url)):
                helper.endpoint(url)

    def test_oversized_list_keeps_helpful_error(self):
        self.request.return_value = io.BytesIO(b"x" * (8 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(helper.ConfigError, "8 MiB"):
            self.setup_provider()
