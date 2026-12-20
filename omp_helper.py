#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyYAML>=6"]
# ///
"""Manage custom OMP endpoints, live model discovery and manual catalogs."""

from __future__ import annotations

import argparse
import copy
import getpass
import http.client
import json
import locale
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path
from urllib.parse import urlsplit

try:
    import yaml
except ImportError:
    sys.stderr.write(
        "omp-helper needs PyYAML. Run 'uv run omp_helper.py' or install with:\n"
        f'  "{sys.executable}" -m pip install pyyaml\n'
    )
    sys.exit(2)

PROBE_TIMEOUT = 8.0
DEFAULT_MODELS_YML_NAME = "models.yml"
VALID_APIS = ("openai-completions", "openai-responses", "anthropic-messages")
IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"
INSTALL_URL_SH = "https://omp.sh/install"
INSTALL_URL_PS1 = "https://omp.sh/install.ps1"
OMP_EXE_NAMES = ("omp.exe", "omp.cmd", "omp") if IS_WINDOWS else ("omp",)


def install_hint() -> str:
    """Copy-pasteable official installer for this OS (omp ships two)."""
    if IS_WINDOWS:
        return f'powershell -NoProfile -Command "irm {INSTALL_URL_PS1} | iex"'
    return f"curl -fsSL {INSTALL_URL_SH} | sh"


def install_argv() -> list[str] | None:
    """Launch the same installer through this OS's shell; None if it has none."""
    if IS_WINDOWS:
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if not shell:
            return None
        return [shell, "-NoProfile", "-Command", f"irm {INSTALL_URL_PS1} | iex"]
    shell = shutil.which("sh")
    if not shell:
        return None
    return [shell, "-c", f"curl -fsSL {INSTALL_URL_SH} | sh"]


def run_capture(argv: list[str], timeout: float) -> subprocess.CompletedProcess | None:
    """Run a child process and capture its UTF-8 output.

    omp emits UTF-8 (box-drawing tables included) on every platform, so the
    decode is pinned instead of trusting the Windows ANSI code page, which may
    not map the bytes at all. Returns None when the process cannot start.
    """
    try:
        return subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def omp_binary() -> Path | None:
    for name in OMP_EXE_NAMES:
        p = shutil.which(name)
        if p:
            return Path(p)
    dirs = [
        os.environ.get("PI_INSTALL_DIR"),
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".bun" / "bin"),
    ]
    if IS_WINDOWS:
        for var, sub in (("LOCALAPPDATA", "omp"), ("APPDATA", "npm"), ("LOCALAPPDATA", "Programs/omp")):
            root = os.environ.get(var)
            if root:
                dirs.append(str(Path(root) / sub))
    elif IS_MACOS:
        dirs += ["/usr/local/bin", "/opt/homebrew/bin"]
    else:
        dirs.append("/usr/local/bin")
    for d in dirs:
        if not d:
            continue
        for name in OMP_EXE_NAMES:
            cand = Path(d) / name
            if cand.is_file() and (IS_WINDOWS or os.access(cand, os.X_OK)):
                return cand
    return None


def omp_version(binary: Path) -> str | None:
    r = run_capture([str(binary), "--version"], timeout=10)
    if r is None:
        return None
    line = (r.stdout or r.stderr or "").strip().splitlines()
    return line[0] if line else None


def agent_dir() -> Path:
    """Ask OMP for the active profile. Only infer a path before installation."""
    b = omp_binary()
    if b:
        r = run_capture([str(b), "config", "path"], timeout=10)
        line = r.stdout.rstrip("\r\n") if r and r.returncode == 0 else ""
        if not line.isprintable() or not Path(line).is_absolute() or "\ufffd" in line:
            raise ConfigError("Could not determine the active profile. Check 'omp config path'.")
        return Path(line)

    root = Path.home() / (os.getenv("PI_CONFIG_DIR") or ".omp")
    profile = os.getenv("OMP_PROFILE", os.getenv("PI_PROFILE", "")).strip()
    if profile and profile != "default":
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", profile)
            or profile.endswith(".")
            or re.match(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)", profile)
        ):
            raise ConfigError("Invalid OMP profile. Check OMP_PROFILE or PI_PROFILE.")
        return root / "profiles" / profile / "agent"
    override = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(override).expanduser().absolute() if override else root / "agent"


def models_yml_path(create_parent: bool = False) -> Path:
    d = agent_dir()
    if create_parent:
        d.mkdir(parents=True, exist_ok=True)
    for name in ("models.yml", "models.yaml"):
        p = d / name
        if p.exists():
            return p
        if p.is_symlink():
            raise ConfigError(f"Repair the broken link at {p} before editing.")
    if (d / "models.json").exists():
        raise ConfigError("Run 'omp models' to migrate the existing models.json before editing.")
    return d / DEFAULT_MODELS_YML_NAME


def read_text(path: Path) -> str:
    """Read a config file as UTF-8. Files written by older builds in the
    Windows ANSI code page are decoded with the locale encoding instead of
    aborting; the next write normalizes them to UTF-8."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        enc = locale.getpreferredencoding(False) or "cp1252"
        if enc.lower().replace("-", "").replace("_", "") == "utf8":
            enc = "cp1252"
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            raise ConfigError(f"Cannot decode {path}. Save it as UTF-8 and retry.") from None


DEFAULT_OUTPUT = 262_144
LIVE = "openai-models-list"
ENGINES = (
    "auto",
    "sglang",
    "vllm",
    "llama.cpp",
    "lm-studio",
    "ollama",
    "litellm",
    "openrouter",
    "mlx-lm",
    "dynamo",
    "lmdeploy",
    "tabbyapi",
    "localai",
    "tensorrt-llm",
    "mistral.rs",
    "koboldcpp",
    "xinference",
)
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(ValueError):
    """A problem that can be fixed from the menu or command line."""


class Cancelled(Exception):
    pass


class ConfigLoader(yaml.SafeLoader):
    """Match OMP's YAML 1.2 scalars and reject ambiguous mappings."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for index, (key, value) in enumerate(node.value):
            if key.tag == "tag:yaml.org,2002:merge":
                continue
            # Bun stores object keys as strings. In particular, Python must
            # not silently merge the two distinct keys true and 1.
            if key.tag in (
                "tag:yaml.org,2002:int",
                "tag:yaml.org,2002:float",
                "tag:yaml.org,2002:bool",
                "tag:yaml.org,2002:null",
            ):
                scalar = self.construct_object(key)
                if isinstance(scalar, float) and scalar.is_integer():
                    scalar = int(scalar)
                key = yaml.ScalarNode("tag:yaml.org,2002:str", json.dumps(scalar), key.start_mark)
                node.value[index] = key, value
            if not isinstance(key, yaml.ScalarNode) or key.value in seen:
                raise ConfigError(f"Duplicate or complex YAML key on line {key.start_mark.line + 1}")
            seen.add(key.value)
        # Resolve aliases now so recursive references fail at load time.
        return super().construct_mapping(node, deep=True)


class ConfigDumper(yaml.SafeDumper):
    """Quote text that OMP would otherwise parse as a number."""


ConfigLoader.yaml_implicit_resolvers = {
    ch: [
        (tag, pattern)
        for tag, pattern in rules
        if tag.rsplit(":", 1)[-1] not in ("bool", "timestamp", "int", "float")
    ]
    for ch, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false|True|False|TRUE|FALSE)$"), list("tTfF")
)
for resolver in (ConfigLoader, ConfigDumper):
    resolver.add_implicit_resolver(
        "tag:yaml.org,2002:int",
        re.compile(r"^[+-]?(?:[0-9]+|0x[0-9a-fA-F]+|0o[0-7]+)$"),
        list("-+0123456789"),
    )
    resolver.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            r"^[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
            r"(?:[eE][+-]?[0-9]+)?|\.(?:inf|Inf|INF|nan|NaN|NAN))$"
        ),
        list("-+.0123456789"),
    )


def yaml_integer(loader, node):
    value = loader.construct_scalar(node)
    return int(value, 0 if value.lstrip("+-").startswith(("0x", "0o")) else 10)


ConfigLoader.add_constructor("tag:yaml.org,2002:int", yaml_integer)


def load_config(path: Path) -> dict:
    try:
        content = read_text(path)
    except FileNotFoundError:
        return {}
    try:
        cfg = yaml.load(content, Loader=ConfigLoader)
    except ConfigError:
        raise
    except (yaml.YAMLError, ValueError, RecursionError, OverflowError, LookupError, AttributeError) as exc:
        # Malformed explicit scalar tags can raise built-in exceptions in
        # PyYAML. Their messages may include the raw value of a credential.
        mark = getattr(exc, "problem_mark", None)
        where = f" on line {mark.line + 1}" if mark else ""
        raise ConfigError(f"Invalid YAML in {path}{where}") from None
    if cfg is None:
        return {}
    if not isinstance(cfg, dict) or not isinstance(cfg.get("providers", {}), dict):
        raise ConfigError(f"{path} must contain a mapping with a providers mapping")
    for name, p in cfg.get("providers", {}).items():
        if not isinstance(name, str) or not name.strip() or not name.isprintable() or not isinstance(p, dict):
            raise ConfigError("Each provider needs a text name and a mapping")
    return cfg


def write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "new"
        with tmp.open("xb") as stream:
            if os.name == "posix":
                os.fchmod(stream.fileno(), 0o600)
            stream.write(content)
        os.replace(tmp, path)


def dump_config(cfg: dict) -> bytes:
    return yaml.dump(
        cfg, Dumper=ConfigDumper, sort_keys=False, allow_unicode=True, width=100, encoding="utf-8"
    )


def save_config(path: Path, cfg: dict, original: dict) -> None:
    path = path.resolve()
    # OMP layers wildcard overrides in file order, which dict equality ignores.
    before = dump_config(original)
    body = dump_config(cfg)
    if body == before:
        print("No changes.")
        return
    if dump_config(load_config(path)) != before:
        raise ConfigError(f"{path} changed while editing. Reload and try again.")
    if path.exists():
        backup = path.with_name(path.name + datetime.now().strftime(".bak-%Y%m%d-%H%M%S-%f"))
        write_private(backup, path.read_bytes())
        print(f"Backup  {backup}")
    write_private(path, body)
    print(f"Saved   {path}")


def safe_text(value) -> str:
    return "".join(c for c in str(value) if c.isprintable())


def endpoint(value: str) -> str:
    if not isinstance(value, str) or not value.isprintable() or re.search(r"[\s\\?#]", value):
        raise ConfigError("Use an HTTP(S) API root without spaces, query parameters or fragments.")
    try:
        url = urlsplit(value)
        if url.port == 0 or url.netloc.endswith(":"):
            raise ValueError
    except ValueError:
        raise ConfigError("Invalid host or port.") from None
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
        raise ConfigError("Enter an http:// or https:// URL without embedded credentials.")
    value = value.rstrip("/")
    if url.path.rstrip("/").endswith("/models"):
        value = value.removesuffix("/models").rstrip("/")
    return value


def url_label(p: dict) -> str:
    if not p.get("baseUrl"):
        return "inherited"
    try:
        return safe_text(endpoint(p["baseUrl"]))
    except ConfigError:
        return "(check URL)"


def uses_env(key: str) -> bool:
    return bool(ENV_NAME.fullmatch(key) and (key in os.environ or key.isupper()))


def auth_label(p: dict) -> str:
    if p.get("auth") in ("none", "oauth"):
        return p["auth"]
    key = p.get("apiKey")
    if not isinstance(key, str) or not key:
        return "inherited"
    if key.startswith("!"):
        return "command"
    if uses_env(key):
        return "env" if os.getenv(key) else "env missing"
    return "stored key"


def discovery(p: dict) -> dict:
    return p["discovery"] if isinstance(p.get("discovery"), dict) else {}


def mode(p: dict) -> str:
    if discovery(p):
        return "Live + fixed" if p.get("models") else "Live / F5"
    return f"Fixed ({len(p['models'])})" if isinstance(p.get("models"), list) else "Override"


def describe(name: str, p: dict) -> None:
    print(f"  {safe_text(name)}   {mode(p)}   {safe_text(p.get('type', 'auto'))}   {auth_label(p)}")
    print(f"  {url_label(p)}   {safe_text(p.get('api', 'inherited'))}")
    overrides = p.get("modelOverrides")
    if isinstance(overrides, dict) and overrides:
        print(f"  {len(overrides)} model rule(s)")
        for mid, override in list(overrides.items())[:5]:
            if isinstance(override, dict):
                label = "All models" if mid == "*" else safe_text(mid)
                output = tokens(override.get("maxTokens"))
                print(f"    {label}   Max output {output}   Thinking {thinking_label(override)}")


def lookup(cfg: dict, name: str) -> dict:
    if name not in cfg.get("providers", {}):
        raise ConfigError(f"Unknown provider '{name}'. Run list to see available names.")
    return cfg["providers"][name]


THINKING_MODES = ("effort", "budget", "google-level", "anthropic-adaptive", "anthropic-budget-effort")


def ordered_efforts(values):
    values = set(values)
    return [level for level in EFFORTS if level in values]


def read_reasoning(row, model):
    """Mirror /models discovery for previews and snapshots. Live catalogs stay dynamic."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    reason = metadata.get("reasoning", row.get("reasoning"))
    if reason is False:
        model["reasoning"] = False
        return
    details = reason if isinstance(reason, dict) else {}
    thinking = row.get("thinking") if isinstance(row.get("thinking"), dict) else {}
    flat = metadata.get("supported_reasoning_levels", row.get("supported_reasoning_levels"))
    required = metadata.get("reasoning_required", row.get("reasoning_required"))
    if flat is not None:
        raw = flat
        default = metadata.get("default_reasoning_level", row.get("default_reasoning_level"))
    elif "supported_efforts" in details:
        raw = details["supported_efforts"]
        default = details.get("default_effort")
        if required is None and details.get("mandatory") is True:
            required = True
    else:
        raw = thinking.get("efforts", row.get("supported_reasoning_efforts"))
        default = thinking.get("defaultLevel")
        required = thinking.get("requiresEffort", required)
    values = []
    if isinstance(raw, list):
        for item in raw:
            value = item.get("effort") if isinstance(item, dict) else item
            if isinstance(value, str):
                values.append(value.lower())
    if flat is not None or "supported_efforts" in details:
        values = [v for v in values if v != "minimal"]
    levels = ordered_efforts(values)
    if not levels:
        params = row.get("supported_parameters")
        if (
            reason is True
            or required is True
            or (isinstance(params, list) and any(key in params for key in ("reasoning", "reasoning_effort")))
        ):
            model["reasoning"] = True
        return
    model["reasoning"] = True
    mode = thinking.get("mode", "effort")
    block = {"mode": mode if mode in THINKING_MODES else "effort", "efforts": levels}
    model["thinking"] = block
    if isinstance(default, str) and default.lower() in levels:
        block["defaultLevel"] = default.lower()
    if isinstance(required, bool):
        block["requiresEffort"] = required
    if isinstance(thinking.get("supportsDisplay"), bool):
        block["supportsDisplay"] = thinking["supportsDisplay"]
    mapping = metadata.get("reasoning_effort_map", row.get("reasoning_effort_map", thinking.get("effortMap")))
    if isinstance(mapping, dict):
        aliases = {k: v for k, v in mapping.items() if k in EFFORTS and isinstance(v, str) and v}
        if aliases:
            block["effortMap"] = aliases
    if block["mode"] == "effort":
        model["compat"] = {"supportsReasoningEffort": True}
        if "none" in values and required is not True:
            block["requiresEffort"] = False
            model["compat"]["reasoningDisableMode"] = "none-effort"


def number(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= 2**53 - 1:
        return value
    return None


def positive(value: str) -> int:
    raw = value.strip().lower().replace("_", "").replace(",", "")
    match = re.fullmatch(r"([0-9]{1,12})([km]?)", raw)
    if not match or not int(match[1]):
        raise argparse.ArgumentTypeError("Enter a positive token count such as 262144 or 256k.")
    value = int(match[1]) * {"": 1, "k": 1024, "m": 1024**2}[match[2]]
    if not number(value):
        raise argparse.ArgumentTypeError("Token count exceeds the supported integer range.")
    return value


def normalize_row(row: dict) -> dict:
    """Translate advertised fields for the preview and optional fixed catalogs."""
    model = {"id": row["id"]}
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    name = metadata.get("display_name") or row.get("name")
    if isinstance(name, str) and name.strip() and name != row["id"]:
        model["name"] = name.strip()
    limits = row.get("limits") if isinstance(row.get("limits"), dict) else {}
    top = row.get("top_provider") if isinstance(row.get("top_provider"), dict) else {}
    incoming, outgoing = number(limits.get("max_input_tokens")), number(limits.get("max_output_tokens"))
    context = (
        number(row.get("max_model_len"))
        or number(row.get("context_length"))
        or number(metadata.get("context_window"))
        or number(row.get("context_window"))
    )
    if not context and incoming and outgoing:
        context = number(incoming + outgoing)
    output = (
        outgoing
        or number(row.get("max_output_tokens"))
        or number(row.get("max_completion_tokens"))
        or number(top.get("max_completion_tokens"))
        or number(row.get("max_tokens"))
    )
    if context:
        model["contextWindow"] = context
    if output:
        model["maxTokens"] = min(output, context or output)
    arch = row.get("architecture") if isinstance(row.get("architecture"), dict) else {}
    inputs = (
        arch.get("input_modalities")
        or metadata.get("input_modalities")
        or row.get("input_modalities")
        or row.get("input")
        or str(arch.get("modality") or row.get("modality") or "").split("->")[0]
    )
    if inputs:
        model["input"] = (
            ["text", "image"] if re.search("image|vision", str(inputs), re.IGNORECASE) else ["text"]
        )

    read_reasoning(row, model)
    return model


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward credentials to a redirect target.


def probe_models(p: dict, *, try_bare=False, literal_key=False) -> tuple[list[dict], str]:
    """Probe the route OMP uses. Only new configurations can negotiate another root."""
    base = endpoint(p.get("baseUrl"))
    d = discovery(p)
    if d.get("type", LIVE) != LIVE:
        raise ConfigError("Use OMP refresh for this engine's native discovery protocol.")
    urls = [base]
    # A saved snapshot uses the exact inference root from its successful probe.
    inject_v1 = d.get("injectV1", True) if d else "models" not in p
    if not base.endswith("/v1") and inject_v1:
        urls = [base + "/v1"] + ([base] if try_bare else [])
    if p.get("auth") == "oauth" or p.get("headers"):
        raise ConfigError("Use OMP refresh for providers with OAuth or custom headers.")
    key = p.get("apiKey") if p.get("auth") != "none" else None
    if key:
        if not isinstance(key, str) or key.startswith("!"):
            raise ConfigError("Use OMP refresh to resolve command credentials.")
        if not literal_key and uses_env(key):
            key = os.getenv(key)
            if not key:
                raise ConfigError("API key environment variable is unset in this shell.")
        if not key.isascii() or not key.isprintable():
            raise ConfigError("Check the API key for invalid characters.")
    headers = {"Accept": "application/json"}
    # OMP uses Bearer for openai-models-list regardless of the inference API.
    if key:
        headers["Authorization"] = f"Bearer {key}"
    opener = urllib.request.build_opener(NoRedirect())
    for root in urls:
        try:
            req = urllib.request.Request(root + "/models", headers=headers)
            with opener.open(req, timeout=PROBE_TIMEOUT) as resp:
                data = resp.read(8 * 1024 * 1024 + 1)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code == 404 and root != urls[-1]:
                continue
            hint = {
                401: "Check your API key.",
                403: "Check model access.",
                404: "Check the API root and /v1 path.",
                429: "Try again later.",
            }.get(exc.code, "")
            raise ConfigError(f"HTTP {exc.code} at {root}/models. {hint}".strip()) from None
        except (OSError, ValueError, http.client.HTTPException):
            raise ConfigError(f"Cannot reach {root}/models. Check the address, network and TLS.") from None
        if len(data) > 8 * 1024 * 1024:
            raise ConfigError("Model list exceeds 8 MiB.")
        try:
            payload = json.loads(data)
        except (ValueError, RecursionError):
            raise ConfigError(f"Expected JSON at {root}/models. Check the API root.") from None
        rows = payload.get("data") if isinstance(payload, dict) else None
        if d.get("type") != LIVE and isinstance(payload, dict) and rows is None:
            rows = payload.get("models")  # Also support snapshots of non-OpenAI lists.
        if not isinstance(rows, list):
            if d.get("type") == LIVE:
                raise ConfigError(
                    "OMP needs a JSON list under 'data'. Use a fixed catalog for a 'models' list."
                )
            raise ConfigError("Expected a JSON list under 'data' or 'models'.")
        models = {}
        for index, row in enumerate(rows, 1):
            mid = row.get("id") if isinstance(row, dict) else None
            if isinstance(mid, str) and mid.strip() and mid.isprintable():
                models[mid] = normalize_row(row)
            elif d.get("type") == LIVE and (not isinstance(row, dict) or mid):
                raise ConfigError(f"Invalid model entry {index}. Expected an object with a text id.")
        if rows and not models:
            raise ConfigError("No model entries with a usable id.")
        return list(models.values()), root
    raise ConfigError("No model endpoint found.")


def thinking_label(model):
    thinking = model.get("thinking")
    levels = thinking.get("efforts") if isinstance(thinking, dict) else thinking
    if isinstance(levels, list) and levels:
        return ", ".join(safe_text(level) for level in levels)
    if model.get("reasoning") is False:
        return "off"
    return "on" if model.get("reasoning") else "auto"


def tokens(value):
    return f"{value:,}" if number(value) else "-"


def show_models(models: list[dict], limit=None) -> None:
    print(f"  {len(models)} models    Context / max output in tokens    - = unreported")
    for i, m in enumerate(models[:limit], 1):
        print(f"  {i:>3}  {safe_text(m['id'])}")
        vision = " + images" if "image" in (m.get("input") or []) else ""
        print(
            f"       {tokens(m.get('contextWindow'))} / {tokens(m.get('maxTokens'))}"
            f"    Thinking {thinking_label(m)}{vision}"
        )
    if limit and len(models) > limit:
        print(f"  ... {len(models) - limit} more. Run probe with the provider name for the full list.")


def apply_capabilities(args, m):
    if args.context:
        m["contextWindow"] = args.context
    if args.vision is not None:
        m["input"] = ["text", "image"] if args.vision else ["text"]
    if args.thinking and (args.auto_thinking or args.reasoning is False):
        raise ConfigError("Choose either automatic, disabled, or explicit thinking levels.")
    if args.default_thinking and not args.thinking:
        raise ConfigError("--default-thinking needs a list of --thinking levels.")
    if args.auto_thinking or args.reasoning is False:
        m.pop("thinking", None)
        m.pop("reasoning", None)
        if isinstance(m.get("compat"), dict):
            m["compat"].pop("supportsReasoningEffort", None)
            if not m["compat"]:
                del m["compat"]
        if args.reasoning is False:
            m["reasoning"] = False
    elif args.reasoning or args.thinking:
        m["reasoning"] = True
        if getattr(args, "basic_reasoning", False):
            m.pop("thinking", None)
        if args.thinking:
            levels = ordered_efforts(v for group in args.thinking for v in group)
            if args.default_thinking and args.default_thinking not in levels:
                raise ConfigError("Choose a default from your --thinking levels.")
            block = {"mode": "effort", "efforts": levels}
            if args.default_thinking:
                block["defaultLevel"] = args.default_thinking
            m["thinking"] = block
            m.setdefault("compat", {})["supportsReasoningEffort"] = True


def model_options(args, m: dict) -> dict:
    m = copy.deepcopy(m)
    apply_capabilities(args, m)
    if args.max_tokens and m.get("contextWindow") and args.max_tokens > m["contextWindow"]:
        raise ConfigError(f"{m['id']} has a smaller context than the requested output.")
    output = args.max_tokens or m.get("maxTokens") or DEFAULT_OUTPUT
    if "contextWindow" not in m and output > 128_000:
        # OMP otherwise gives unknown manual models a smaller 128k context.
        m["contextWindow"] = output
    m["maxTokens"] = min(output, m.get("contextWindow", output))
    return m


def ask(prompt: str, default: str | None = None, choices=()) -> str:
    suffix = f" [{default}]" if default else ""
    while True:
        value = input("  " + paint(prompt, "1;36") + safe_text(suffix) + " > ").strip()
        if value in (":q", ":back"):
            raise Cancelled()
        if not value:
            value = default
        if value is not None and (not choices or value.lower() in choices):
            return value.lower() if choices else value
        print("  Choose " + ", ".join(choices) if choices else "  This field is required.")


def confirm(prompt: str, default=False) -> bool:
    return ask(prompt + " (y/n)", "y" if default else "n", ("yes", "y", "no", "n")) in ("y", "yes")


def ask_number(prompt, default, ceiling=None):
    while True:
        try:
            result = positive(ask(prompt, str(default)))
            if not ceiling or result <= ceiling:
                return result
            print(f"  Must be at most {ceiling:,}.")
        except argparse.ArgumentTypeError as exc:
            print(f"  {exc}")


def choose_models(models):
    if len(models) == 1:
        return models
    show_models(models)
    while True:
        value = ask("Include models (e.g. 1,3-5)", "all")
        if value.lower() == "all":
            return models
        selected = {}
        for chunk in value.split(","):
            match = re.fullmatch(r"\s*([0-9]{1,8})(?:-([0-9]{1,8}))?\s*", chunk)
            if not match or not 1 <= int(match[1]) <= int(match[2] or match[1]) <= len(models):
                print("  Use model numbers from the list or 'all'.")
                break
            for i in range(int(match[1]), int(match[2] or match[1]) + 1):
                selected[i] = models[i - 1]
        else:
            return list(selected.values())


def ask_thinking(args, model, *, editing=False):
    print("  Levels   " + ", ".join(EFFORTS))
    print("  auto uses OMP detection. Type off to disable or on for basic reasoning.")
    while True:
        current = "keep" if editing else thinking_label(model)
        value = ask("Thinking (one or more levels)", current).lower()
        if value == current:
            return
        if value in ("auto", "on", "off"):
            args.auto_thinking = value == "auto"
            args.reasoning = None if args.auto_thinking else value == "on"
            args.basic_reasoning = value == "on"
            args.thinking = args.default_thinking = None
            return
        levels = re.split(r"[, ]+", value)
        if all(level in EFFORTS for level in levels):
            args.thinking = [levels]
            selected = ask("Default effort", "auto", ["auto", *levels])
            args.default_thinking = None if selected == "auto" else selected
            return
        print("  Choose from " + ", ".join(EFFORTS))


def tune_model(m: dict, args) -> None:
    print(f"\n  {safe_text(m['id'])}    Use k for 1,024 or m for 1,048,576.")
    ctx = ask_number("Context", m.get("contextWindow", max(DEFAULT_OUTPUT, m["maxTokens"])))
    m["contextWindow"] = ctx
    m["maxTokens"] = ask_number("Max output", min(m["maxTokens"], ctx), ctx)
    settings = copy.copy(args)
    settings.context = settings.vision = settings.thinking = settings.reasoning = None
    settings.default_thinking = None
    settings.auto_thinking = False
    ask_thinking(settings, m)
    apply_capabilities(settings, m)
    vision = confirm("Accepts images?", "image" in m.get("input", []))
    m["input"] = ["text", "image"] if vision else ["text"]


def check_literal_key(key: str) -> None:
    if not key or key.startswith("!") or not key.isascii() or not key.isprintable() or key.strip() != key:
        raise ConfigError("Enter a printable ASCII key without outer spaces or a leading '!'.")
    if key in os.environ:
        # OMP resolves an environment variable before trying a literal.
        raise ConfigError("This key matches an environment variable. Use its name as a key variable instead.")


def ask_auth(args) -> None:
    args.auth_env = args.api_key = None
    args.keyless = False
    while True:
        print("  Enter for keyless access, or ! to store a key in the file.")
        value = ask("Key variable (e.g. MY_API_KEY)", "")
        if value == "!":
            secret = getpass.getpass("API key (stored in models.yml): ").strip()
            if secret in (":q", ":back"):
                raise Cancelled()
            try:
                check_literal_key(secret)
            except ConfigError as exc:
                print(f"  {exc}")
                continue
            args.api_key = secret
        elif value:
            name = value.removeprefix("$")
            if not ENV_NAME.fullmatch(name):
                print("  Enter a variable name such as MY_API_KEY. Use ! for a literal.")
                continue
            args.auth_env = name
        else:
            args.keyless = True
        return


def ask_url(default=None):
    if default is not None:
        try:
            endpoint(default)
        except ConfigError:
            default = None  # Never echo a stored URL with credentials or query parameters.
    while True:
        try:
            value = ask("API root or /models URL", default)
            endpoint(value)
            return value  # Keep a pasted /models suffix until we decide the discovery route.
        except ConfigError as exc:
            print(f"  {exc}")


def set_auth(args, p: dict) -> None:
    if not args.keyless and args.auth_env is None and args.api_key is None:
        return
    p.pop("apiKey", None)
    p.pop("auth", None)
    if args.keyless:
        p["auth"] = "none"
        p.pop("authHeader", None)
    elif args.auth_env is not None:
        if not ENV_NAME.fullmatch(args.auth_env):
            raise ConfigError("Pass an environment variable name without '$', not the secret.")
        p["apiKey"] = args.auth_env
    else:
        check_literal_key(args.api_key)
        p["apiKey"] = args.api_key
    if not args.keyless and p.get("api") == "anthropic-messages":
        p["auth"] = "apiKey"


def ask_engine(current="auto"):
    print("  auto = OMP detects the engine. Examples include sglang, vllm and llama.cpp.")
    return ask("Serving engine", current, ENGINES)


def connection(args, p: dict, guided: bool, new: bool) -> None:
    if guided and new:
        args.base_url = args.base_url or ask_url("http://127.0.0.1:1234/v1")
        if not (args.keyless or args.auth_env is not None or args.api_key is not None):
            ask_auth(args)
        if not args.engine and not args.api:
            print("  Auto uses OpenAI chat. Or enter sglang, vllm, responses or anthropic.")
            choice = ask("Engine or API", "auto", (*ENGINES, "responses", "anthropic"))
            if choice in ENGINES:
                args.engine = choice
            else:
                args.api = "openai-responses" if choice == "responses" else "anthropic-messages"
    if args.base_url is not None:
        base = endpoint(args.base_url)
        if not new and base != p.get("baseUrl"):
            if (
                p.get("headers")
                or any(m.get("headers") for m in p.get("models", []))
                or any(m.get("headers") for m in p.get("modelOverrides", {}).values())
            ):
                raise ConfigError("Review custom headers in models.yml before changing this address.")
            if p.get("auth") != "none":
                if guided:
                    ask_auth(args)
                elif not (args.keyless or args.auth_env or args.api_key):
                    raise ConfigError(
                        "Confirm credentials for the new URL with --auth-env, --api-key or --keyless."
                    )
            if discovery(p).get("type") == LIVE:
                p["discovery"].pop("injectV1", None)
        p["baseUrl"] = base
    if new and not p.get("baseUrl"):
        raise ConfigError("Provide --base-url or run add without arguments for the wizard.")
    if new and args.auth_env is None and args.api_key is None:
        args.keyless = True
    if args.api or new:
        p["api"] = args.api or VALID_APIS[0]
    set_auth(args, p)
    if args.api == "anthropic-messages" and p.get("apiKey"):
        p.setdefault("auth", "apiKey")
    if args.auth_header is not None:
        p["authHeader"] = args.auth_header
    if args.developer_role is not None:
        if not isinstance(p.get("compat", {}), dict):
            raise ConfigError("Expected a compat mapping.")
        p.setdefault("compat", {})["supportsDeveloperRole"] = args.developer_role
    if args.engine == "auto":
        p.pop("type", None)
    elif args.engine:
        p["type"] = args.engine
    if getattr(args, "bare", False) and args.cmd == "edit" and discovery(p).get("type") != LIVE:
        raise ConfigError("--bare applies to live OpenAI discovery. Use migrate to enable it.")


def preview(p: dict, args, guided: bool, *, negotiate=False):
    negotiate = negotiate or bool(args.base_url)
    while True:
        # A copied list URL is exact. A gateway can serve an entirely different
        # catalog at /v1/models, even when both requests return HTTP 200.
        direct = args.base_url and urlsplit(args.base_url).path.rstrip("/").endswith("/models")
        bare = getattr(args, "bare", False) or (direct and not p["baseUrl"].endswith("/v1"))
        if bare and discovery(p):
            p["discovery"]["injectV1"] = False
        if args.no_probe:
            return []
        try:
            if args.auth_env and not os.environ.get(args.auth_env):
                raise ConfigError("API key environment variable is unset. Export it or use --no-probe.")
            target = p if not bare or discovery(p) else {**p, "discovery": {"injectV1": False}}
            if guided:
                print(f"  Fetching models from {url_label(p)} ...", flush=True)
            models, root = probe_models(target, try_bare=negotiate, literal_key=args.api_key is not None)
            if negotiate:
                p["baseUrl"] = root
                if not root.endswith("/v1") and discovery(p):
                    p["discovery"]["injectV1"] = False
            print(f"  GET {root}/models")
            show_models(models, limit=8)
            if not models:
                print("  The endpoint is reachable but has no models right now.")
            return models
        except ConfigError as exc:
            if not guided:
                raise
            print(f"  {exc}")
            choices = ["retry", "key", "offline", "cancel"]
            if negotiate and args.cmd == "add":
                choices.insert(1, "url")
            action = ask(" / ".join(choices), "retry", choices)
            if action == "cancel":
                raise Cancelled()
            if action == "offline":
                return []
            if action == "url":
                args.base_url = ask_url()
                p["baseUrl"] = endpoint(args.base_url)
                discovery(p).pop("injectV1", None)
                action = "key"
            if action == "key":
                ask_auth(args)
                set_auth(args, p)


def fixed_catalog(args, p: dict, guided: bool) -> None:
    rows = []
    if not args.no_probe and (args.discover or not args.model):
        rows = preview(p, args, guided, negotiate=True)
    if args.model:
        by_id = {m["id"]: m for m in rows}
        selected = [by_id.get(mid, {"id": mid}) for mid in dict.fromkeys(args.model)]
    elif rows:
        selected = choose_models(rows) if guided else rows
    elif guided:
        ids = ask("Model IDs (comma separated)")
        selected = [{"id": mid.strip()} for mid in ids.split(",")]
    else:
        raise ConfigError("No models returned. Supply --model ID or use live discovery.")
    p["models"] = [model_options(args, m) for m in selected]
    if guided and confirm("Edit limits, thinking and vision for each model?"):
        for m in p["models"]:
            tune_model(m, args)


def live_catalog(args, p: dict, guided: bool) -> None:
    if not p.get("baseUrl"):
        raise ConfigError("Live discovery requires a base URL.")
    if discovery(p).get("type", LIVE) != LIVE:
        raise ConfigError("This provider already uses another discovery protocol.")
    p.setdefault("api", VALID_APIS[0])
    p.setdefault("discovery", {})["type"] = LIVE
    fixed = p.pop("models", [])
    if fixed:
        print(f"  Replacing {len(fixed)} fixed model(s) with the live catalog.")
        if args.keep_overrides:
            overrides = p.setdefault("modelOverrides", {})
            for m in fixed:
                if m.get("baseUrl") or "*" in m["id"]:
                    raise ConfigError(
                        "Model-specific URLs or IDs containing '*' cannot become exact overrides."
                    )
                fields = {k: v for k, v in m.items() if k != "id"}
                if fields:
                    overrides[m["id"]] = {**fields, **overrides.get(m["id"], {})}
            if not overrides:
                del p["modelOverrides"]
    rows = preview(p, args, guided, negotiate=True)
    apply_live_options(args, p, rows, initialize=True)


def changing_models(args):
    return (
        args.max_tokens
        or args.server_limits
        or args.context
        or args.thinking
        or args.default_thinking
        or args.auto_thinking
        or args.reasoning is not None
        or args.vision is not None
    )


def matches_id(pattern, mid):
    # OMP supports only '*'. Brackets and question marks are literal in model IDs.
    return fnmatchcase(mid, pattern.replace("[", "[[]").replace("?", "[?]"))


def limit_live_models(overrides, rows, target, args, fill):
    """Resolve the settings OMP layers over each known model before checking its limits."""
    known = {row["id"]: row for row in rows}
    for key in (*overrides, target):
        if "*" not in key:
            known.setdefault(key, {})
    patterns = [(key, value) for key, value in overrides.items() if "*" in key]
    for mid, row in known.items():
        if not matches_id(target, mid) or (fill and (not row or row.get("maxTokens"))):
            continue
        effective = {}
        for pattern, fields in patterns:
            if matches_id(pattern, mid):
                effective.update(fields)
        specific = overrides.get(mid, {}) if "*" not in mid else {}
        effective.update(specific)
        context = effective.get("contextWindow") or row.get("contextWindow")
        limit = effective.get("maxTokens", DEFAULT_OUTPUT if fill else row.get("maxTokens"))
        if not limit:
            continue
        if "maxTokens" in specific:
            if context and limit > context:
                raise ConfigError(f"{mid} max output exceeds its context. Adjust its specific limit.")
            continue
        # Wildcards override even a smaller reported cap. Save only necessary exceptions.
        cap = min(limit, context or limit, limit if args.max_tokens else row.get("maxTokens", limit))
        if fill or cap < limit:
            if "*" in mid:
                raise ConfigError("Cannot save an exact output limit for a model ID containing '*'.")
            overrides.setdefault(mid, {})["maxTokens"] = cap


def apply_live_options(args, p, rows, *, initialize=False):
    """Use conditional overrides, never a declared list, for a discoverable provider."""
    if not initialize and not changing_models(args):
        return
    overrides = p.setdefault("modelOverrides", {})
    target = getattr(args, "target", None) or "*"
    # Put the default first. More specific user patterns and exact IDs win in OMP.
    if target == "*" and "*" not in overrides:
        overrides = p["modelOverrides"] = {"*": {}, **overrides}
    policy = overrides.setdefault(target, {})
    apply_capabilities(args, policy)
    fill = getattr(args, "fill_limits", False)
    if args.server_limits:
        policy.pop("maxTokens", None)
    elif args.max_tokens:
        policy["maxTokens"] = args.max_tokens
    elif initialize and not fill:
        policy.setdefault("maxTokens", min(DEFAULT_OUTPUT, policy.get("contextWindow", DEFAULT_OUTPUT)))
    if policy.get("contextWindow") and policy.get("maxTokens", 0) > policy["contextWindow"]:
        raise ConfigError("Max output must fit the configured context.")
    if fill and not rows:
        raise ConfigError("--fill-limits needs a successful probe with at least one model.")
    if fill or (initialize and not args.server_limits) or args.max_tokens or args.context:
        limit_live_models(overrides, rows, target, args, fill)
    if not policy:
        del overrides[target]
    if not overrides:
        del p["modelOverrides"]


def prompt_defaults(args, *, live=True):
    editing = args.cmd == "edit"
    if live:
        print("  Applies to live models, including future IDs. Specific rules take priority.")
    else:
        print("  Applies to all fixed models. Enter keeps each model's own settings.")
    current = "keep" if editing else str(DEFAULT_OUTPUT)
    while True:
        prompt = "Max output (tokens, 256k or server)" if live else "Max output (tokens or 256k)"
        output = ask(prompt, current).lower()
        if editing and output == "keep":
            break
        if live and output == "server":
            args.server_limits = True
            break
        try:
            args.max_tokens = positive(output)
            break
        except argparse.ArgumentTypeError as exc:
            print(f"  {exc}")
    ask_thinking(args, {}, editing=editing)


def status(args):
    binary = omp_binary()
    if binary:
        print(f"{omp_version(binary) or 'OMP'}   {binary}")
    else:
        print(f"OMP missing. Install with {install_hint()}")
    list_providers(args)


def list_providers(_args):
    path = models_yml_path()
    print(path)
    providers = load_config(path).get("providers", {})
    if not providers:
        print("  No providers yet. Choose Add or run omp_helper.py add.")
    for name, p in providers.items():
        describe(name, p)


def valid_thinking(block):
    if not isinstance(block, dict) or block.get("mode") not in THINKING_MODES:
        return False
    levels = block.get("efforts", block.get("levels"))
    if levels is None and block.get("minLevel") in EFFORTS and block.get("maxLevel") in EFFORTS:
        levels = list(EFFORTS[EFFORTS.index(block["minLevel"]) : EFFORTS.index(block["maxLevel"]) + 1])
    if not isinstance(levels, list) or not levels or any(v not in (*EFFORTS, "persistent") for v in levels):
        return False
    if "defaultLevel" in block and (
        block["defaultLevel"] not in EFFORTS or block["defaultLevel"] not in levels
    ):
        return False
    mapping = block.get("effortMap", {})
    return (
        isinstance(mapping, dict)
        and all(k in EFFORTS and isinstance(v, str) for k, v in mapping.items())
        and all(isinstance(block.get(key, False), bool) for key in ("requiresEffort", "supportsDisplay"))
    )


def issues(p: dict) -> list[str]:
    problems = []
    if p.get("auth") not in (None, "none", "oauth", "apiKey"):
        problems.append("Invalid auth mode")
    d = discovery(p)
    kind = d.get("type")
    if "discovery" in p:
        if kind not in (
            LIVE,
            "ollama",
            "llama.cpp",
            "lm-studio",
            "litellm",
            "openrouter",
            "proxy",
            "apple-foundation-models",
        ):
            problems.append("Missing or unknown discovery.type")
        elif kind not in (LIVE, "proxy") and p.get("type") and p["type"] != kind:
            problems.append("Engine conflicts with discovery.type")
        if any(key in d and not isinstance(d[key], bool) for key in ("injectV1", "advertisedReasoning")):
            problems.append("Expected boolean discovery settings")
    if "apiKey" in p and (not isinstance(p["apiKey"], str) or not p["apiKey"].strip()):
        problems.append("Invalid apiKey")
    if "compat" in p and not isinstance(p["compat"], dict):
        problems.append("Expected a compat mapping")
    if p.get("api") is not None and p["api"] not in (
        *VALID_APIS,
        "openai-codex-responses",
        "azure-openai-responses",
        "bedrock-converse-stream",
        "google-generative-ai",
        "google-vertex",
        "openrouter-decisions",
        "openai-decisions",
        "google-decisions",
        "workers-ai-systemone",
        "liquid-systemone",
        "nace-systemone",
        "stencil-systemone",
        "typesafe",
    ):
        problems.append("Unknown provider API")
    if "baseUrl" in p and (not isinstance(p["baseUrl"], str) or not p["baseUrl"].strip()):
        problems.append("Invalid baseUrl")
    elif kind == LIVE and p.get("baseUrl"):
        try:
            endpoint(p["baseUrl"])
        except ConfigError as exc:
            problems.append(str(exc))
    if p.get("models") or discovery(p).get("type") == LIVE:
        if not p.get("baseUrl"):
            problems.append("Missing baseUrl")
        if not (
            p.get("api")
            or p.get("type")
            or (
                isinstance(p.get("models"), list)
                and p["models"]
                and all(isinstance(m, dict) and m.get("api") for m in p["models"])
            )
        ):
            problems.append("Missing API or engine")
    if p.get("models") and p.get("auth") not in ("none", "oauth") and not p.get("apiKey"):
        problems.append("Provide an API key or set auth to none")
    models = p.get("models", [])
    overrides = p.get("modelOverrides", {})
    if not isinstance(models, list) or not isinstance(overrides, dict):
        return problems + ["Expected a models list and a modelOverrides mapping"]
    for mid, m in [(None, m) for m in models] + list(overrides.items()):
        if not isinstance(m, dict):
            problems.append("Invalid model entry")
            continue
        name = mid if mid is not None else m.get("id")
        if not isinstance(name, str) or not name.strip() or not name.isprintable():
            problems.append("Invalid or missing model id")
            continue
        if "input" in m and (
            not isinstance(m["input"], list) or any(not isinstance(item, str) for item in m["input"])
        ):
            problems.append(f"{name} needs an input list of modalities")
        if "thinking" in m and not valid_thinking(m["thinking"]):
            problems.append(f"{name} needs a valid thinking mode, levels and default")
        if "reasoning" in m and not isinstance(m["reasoning"], bool):
            problems.append(f"{name} reasoning must be true or false")
        if "compat" in m and not isinstance(m["compat"], dict):
            problems.append(f"{name} needs a compat mapping")
        for field in ("contextWindow", "maxTokens"):
            if field in m and not number(m[field]):
                problems.append(f"{name} needs a positive integer for {field}")
        if (
            number(m.get("maxTokens"))
            and number(m.get("contextWindow"))
            and m["maxTokens"] > m["contextWindow"]
        ):
            problems.append(f"{name} maxTokens exceeds contextWindow")
    return problems


def save_provider(args, name, p, path, original, guided):
    errors = issues(p)
    if errors:
        raise ConfigError(" / ".join(errors))
    if guided:
        print(paint("\n  Review before saving", "1"))
    describe(name, p)
    if p.get("models"):
        show_models(p["models"], limit=8)
    if args.dry_run:
        print("Preview only. Nothing saved.")
        return
    if guided and not confirm("Save this configuration?", True):
        raise Cancelled()
    cfg = copy.deepcopy(original)
    cfg.setdefault("providers", {})[name] = p
    save_config(path, cfg, original)
    if discovery(p):
        print(f"Reopen OMP, enter /models, select {name} in the sidebar and press F5.")
    else:
        print(f"Model reference   {name}/{p['models'][0]['id']}" if p.get("models") else "Reopen OMP.")


def add(args):
    path = models_yml_path()
    original = load_config(path)
    guided = getattr(args, "guided", False) or (sys.stdin.isatty() and not (args.id and args.base_url))
    if guided:
        print(paint("\n  1   Connection", "1"))
    name = args.id
    while not name or name.startswith("-") or re.search(r"[\s/]", name) or not name.isprintable():
        if not guided or args.id:
            raise ConfigError("Supply --id with a provider name without spaces or slashes.")
        if name:
            print("  Choose a short name without spaces, slashes or a leading dash.")
        name = ask("Provider name")
    if name in original.get("providers", {}) and not args.overwrite:
        if not guided:
            raise ConfigError("Provider exists. Use edit or pass --overwrite to replace it.")
        if not confirm(f"Replace {name} and its settings?"):
            raise Cancelled()
    fixed = args.static or bool(args.model)
    if fixed and (args.fill_limits or args.server_limits or args.bare):
        raise ConfigError("--fill-limits, --server-limits and --bare apply to live discovery only.")
    if args.fill_limits and args.no_probe:
        raise ConfigError("--fill-limits needs a probe. Remove --no-probe.")

    p = {}
    connection(args, p, guided, new=True)
    if guided and not fixed and not (args.discover or args.bare or args.fill_limits or changing_models(args)):
        print(paint("\n  2   Catalog", "1"))
        print("  live     F5 discovery, automatic thinking, 262,144 max output")
        print("  custom   F5 discovery with your own output and thinking defaults")
        print("  server   F5 discovery with server and OMP defaults")
        print("  fixed    Snapshot now      manual   Enter IDs without discovery")
        choice = ask("Catalog", "live", ("live", "custom", "server", "limits", "fixed", "manual"))
        fixed = choice in ("fixed", "manual")
        args.no_probe |= choice == "manual"
        args.fill_limits = choice == "limits"
        args.server_limits |= choice == "server"
        if choice == "custom":
            prompt_defaults(args)

    if fixed:
        fixed_catalog(args, p, guided)
    else:
        live_catalog(args, p, guided)
    save_provider(args, name, p, path, original, guided)


def modify(args):
    path = models_yml_path()
    original = load_config(path)
    p = copy.deepcopy(lookup(original, args.id))
    guided = getattr(args, "guided", False)
    if "models" in p and (
        not isinstance(p["models"], list)
        or any(
            not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"] for m in p["models"]
        )
    ):
        raise ConfigError("Repair the invalid models list first.")
    if "discovery" in p and not isinstance(p["discovery"], dict):
        raise ConfigError("Expected a discovery mapping.")
    if "modelOverrides" in p and (
        not isinstance(p["modelOverrides"], dict)
        or any(not isinstance(m, dict) for m in p["modelOverrides"].values())
    ):
        raise ConfigError("Expected a mapping of model overrides.")
    if any(
        not isinstance(m.get("compat", {}), dict)
        or any(field in m and not number(m[field]) for field in ("contextWindow", "maxTokens"))
        for m in [*p.get("models", []), *p.get("modelOverrides", {}).values()]
    ):
        raise ConfigError("Repair invalid model limits or compat settings in models.yml first.")
    if (
        args.cmd == "edit"
        and args.target is not None
        and (not args.target.strip() or not args.target.isprintable())
    ):
        raise ConfigError("Supply a non-empty model ID or pattern.")
    if args.cmd == "edit" and args.target and not changing_models(args):
        raise ConfigError("Supply a setting for --target, such as --thinking low high.")
    if (
        args.cmd == "edit"
        and not changing_models(args)
        and not args.bare
        and not any(
            v is not None
            for v in (
                args.base_url,
                args.api,
                args.auth_env,
                args.api_key,
                args.auth_header,
                args.developer_role,
                args.engine,
            )
        )
        and not args.keyless
    ):
        if not guided and not sys.stdin.isatty():
            raise ConfigError("Supply a change, e.g. --engine sglang or --auth-env MY_KEY.")
        guided = True
        describe(args.id, p)
        choice = ask(
            "Edit url, key, engine, api or defaults", "url", ("url", "key", "engine", "api", "defaults")
        )
        if choice == "url":
            args.base_url = ask_url(p.get("baseUrl"))
        elif choice == "key":
            ask_auth(args)
        elif choice == "engine":
            args.engine = ask_engine(p.get("type", "auto"))
        elif choice == "defaults":
            prompt_defaults(args, live=bool(discovery(p)))
        else:
            args.api = ask("API", p.get("api", VALID_APIS[0]), VALID_APIS)
    connection(args, p, guided, new=False)
    if args.cmd == "migrate":
        live_catalog(args, p, guided)
    elif discovery(p):
        rows = preview(p, args, guided) if discovery(p).get("type") == LIVE else []
        apply_live_options(args, p, rows)
    elif changing_models(args):
        if args.server_limits or not p.get("models"):
            raise ConfigError("Use migrate to enable live discovery first.")
        models = [m for m in p["models"] if not args.target or m["id"] == args.target]
        if not models:
            raise ConfigError("No fixed model matches --target.")
        for model in models:
            apply_capabilities(args, model)
            if args.max_tokens:
                model["maxTokens"] = args.max_tokens
    save_provider(args, args.id, p, path, original, guided)


def remove(args):
    path = models_yml_path()
    original = load_config(path)
    p = lookup(original, args.id)
    describe(args.id, p)
    if getattr(args, "guided", False) and not confirm(f"Remove {args.id}?"):
        raise Cancelled()
    cfg = copy.deepcopy(original)
    del cfg["providers"][args.id]
    save_config(path, cfg, original)


def probe(args):
    p = lookup(load_config(models_yml_path()), args.id)
    models, root = probe_models(p)
    print(f"GET {root}/models")
    show_models(models)


def catalog_models(refresh=False):
    binary = omp_binary()
    if not binary:
        raise ConfigError("OMP is not installed. Run install-omp.")
    cmd = [
        str(binary),
        "models",
        "refresh" if refresh else "ls",
        "--json",
        "--kind",
        "all",
        "--no-extensions",
    ]
    result = run_capture(cmd, timeout=90)
    if not result or result.returncode:
        raise ConfigError("OMP catalog check failed. Run omp models for diagnostics.")
    try:
        rows = json.loads(result.stdout)["models"]
        if not isinstance(rows, list) or any(
            not isinstance(m, dict) or not all(isinstance(m.get(k), str) for k in ("provider", "id"))
            for m in rows
        ):
            raise ValueError
        if "validation failed" in (result.stderr or "").lower():
            raise ConfigError("OMP rejected part of models.yml. Run omp models to see the validation errors.")
        return rows
    except ConfigError:
        raise
    except (ValueError, KeyError, TypeError):
        raise ConfigError("Cannot read OMP catalog. Check omp models --json.") from None


def omp_catalog(refresh=False):
    return {(m["provider"], m["id"]) for m in catalog_models(refresh)}


def refresh(_args):
    providers = load_config(models_yml_path()).get("providers", {})
    print("Refreshing the OMP catalog...")
    rows = catalog_models(refresh=True)
    for name, p in providers.items():
        models = [m for m in rows if m["provider"] == name]
        print(f"  {name}   {mode(p)}   {len(models)} visible in OMP")
        if models:
            show_models(models, limit=8)
    print("OMP can return cached results. Run doctor --probe to check the endpoints directly.")


def doctor(args):
    path = models_yml_path()
    providers = load_config(path).get("providers", {})
    if not providers:
        print(f"No custom providers in {path}")
        return 0
    failed = False
    catalog = None
    if not args.no_cross_check and omp_binary():
        try:
            catalog = omp_catalog()
        except ConfigError as exc:
            print(f"  CHECK  {exc}")
            failed = True
    for name, p in providers.items():
        problems = issues(p)
        note = mode(p)
        if args.probe and p.get("baseUrl") and not problems:
            try:
                models, _ = probe_models(p)
                live = {m["id"] for m in models}
                note += f"   {len(live)} served"
                if not live:
                    problems.append("Endpoint returned no models")
                if (
                    discovery(p)
                    and catalog is not None
                    and live | {m["id"] for m in p.get("models", [])}
                    != {mid for provider, mid in catalog if provider == name}
                ):
                    problems.append("OMP catalog differs from endpoint. Select this provider and press F5.")
                if any(m["id"] not in live for m in p.get("models", [])):
                    problems.append("Fixed list includes models missing from this endpoint")
            except ConfigError as exc:
                problems.append(str(exc))
        if catalog is not None:
            visible = {mid for provider, mid in catalog if provider == name}
            note += f"   {len(visible)} in OMP"
            if (p.get("models") or discovery(p)) and not visible:
                problems.append("No visible models. Check access, discovery and disabledProviders.")
        failed |= bool(problems)
        print(f"  {'CHECK' if problems else 'OK':5}  {name}   {note}")
        for problem in problems:
            print(f"         {problem}")
    return int(failed)


def export_config(args):
    src = models_yml_path()
    dst = Path(args.path).expanduser()
    if dst.is_dir():
        dst /= src.name
    if dst.exists() and (dst.resolve() == src.resolve() or not args.overwrite):
        raise ConfigError("Choose a new export path or use --overwrite for an existing export.")
    if not src.is_file():
        raise ConfigError(f"No config at {src}")
    write_private(dst, src.read_bytes())
    print(f"Exported {dst}. Includes any stored API keys and headers.")


def import_config(args):
    src = Path(args.path).expanduser()
    incoming = load_config(src).get("providers")
    if not incoming:
        raise ConfigError("Select a file containing providers.")
    path = models_yml_path()
    original = load_config(path)
    cfg = copy.deepcopy(original)
    providers = cfg.setdefault("providers", {})
    conflicts = providers.keys() & incoming.keys()
    print(f"Importing {len(incoming)} provider(s) from {src}")
    if conflicts:
        print("Replacing " + ", ".join(sorted(conflicts)))
        if not args.overwrite and not getattr(args, "guided", False):
            raise ConfigError("Use --overwrite to replace existing providers.")
    if getattr(args, "guided", False) and not confirm("Import from this trusted file?"):
        raise Cancelled()
    for name, p in incoming.items():
        errors = issues(p)
        if errors:
            raise ConfigError(f"{name} - {', '.join(errors)}")
    providers.update(incoming)
    save_config(path, cfg, original)


def cmd_install_omp(args) -> int:
    existing = omp_binary()
    if existing and not args.force:
        print(f"omp already installed: {existing} ({omp_version(existing) or 'version unknown'})")
        return 0
    argv = install_argv()
    if argv is None:
        print(f"error: no shell found to run the official installer.\nRun it yourself:\n  {install_hint()}")
        return 1
    print(f"Running: {install_hint()}")
    try:
        r = subprocess.run(argv, check=False)
    except OSError as e:
        print(f"error: could not start the installer ({e}).\nRun it yourself:\n  {install_hint()}")
        return 1
    if r.returncode != 0:
        return r.returncode
    b = omp_binary()
    if b:
        print(f"installed: {b} ({omp_version(b) or 'version unknown'})")
    else:
        print(
            "installer finished but omp is not visible yet - open a new terminal "
            "(PATH was updated) and run: omp_helper.py status"
        )
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument(
        "--plain", action="store_true", help="use a simple numbered menu without terminal controls"
    )
    sub = ap.add_subparsers(dest="cmd", metavar="command")

    def command(name, handler, help_text):
        cmd = sub.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        cmd.set_defaults(handler=handler)
        return cmd

    command("status", status, "Locate OMP and its configuration")
    command("list", list_providers, "Show configured providers and discovery modes")
    for name, handler, help_text in [
        ("add", add, "Add an endpoint with F5 discovery by default"),
        ("edit", modify, "Change connection settings without replacing the catalog"),
        ("migrate", modify, "Convert a fixed list to live discovery, removing fixed entries"),
    ]:
        cmd = command(name, handler, help_text)
        cmd.add_argument("--id" if name == "add" else "id", help="provider name")
        cmd.add_argument("--base-url", help="OpenAI-compatible API root")
        cmd.add_argument("--api", choices=VALID_APIS)
        cmd.add_argument(
            "--engine",
            "--type",
            choices=ENGINES,
            metavar="ENGINE",
            help="auto, sglang, vllm, llama.cpp, lm-studio, etc.",
        )
        auth = cmd.add_mutually_exclusive_group()
        auth.add_argument("--auth-env", metavar="VAR", help="store the name of a key variable")
        auth.add_argument("--api-key", help="literal stored key (prefer --auth-env)")
        auth.add_argument("--keyless", action="store_true", help="no credentials")
        cmd.add_argument("--auth-header", action=argparse.BooleanOptionalAction)
        cmd.add_argument("--developer-role", action=argparse.BooleanOptionalAction)
        cmd.add_argument("--dry-run", action="store_true", help="preview without writing")
        checks = cmd.add_mutually_exclusive_group()
        checks.add_argument("--no-probe", action="store_true", help="save offline without an HTTP check")
        cmd.add_argument("--bare", action="store_true", help="use BASE/models without injecting /v1")
        limits = cmd.add_mutually_exclusive_group()
        limits.add_argument("--max-tokens", type=positive, help="max output in tokens (default 262144)")
        limits.add_argument("--server-limits", action="store_true", help="omit the live output default")
        cmd.add_argument("--context", type=positive, help="context length, e.g. 1m")
        cmd.add_argument("--vision", action=argparse.BooleanOptionalAction, help="set image support")
        thinking = cmd.add_mutually_exclusive_group()
        thinking.add_argument(
            "--reasoning", action=argparse.BooleanOptionalAction, help="set reasoning support"
        )
        thinking.add_argument("--auto-thinking", action="store_true", help="restore OMP thinking detection")
        cmd.add_argument(
            "--thinking",
            action="append",
            nargs="+",
            choices=EFFORTS,
            metavar="LEVEL",
            help="supported efforts, lowest first: " + ", ".join(EFFORTS),
        )
        cmd.add_argument("--default-thinking", choices=EFFORTS, help="default among the chosen levels")
        if name == "edit":
            cmd.add_argument("--target", help="apply model settings to one ID or live wildcard pattern")
            continue
        limits.add_argument(
            "--fill-limits",
            action="store_true",
            help="legacy mode: fill only current IDs without advertised limits",
        )

        if name == "migrate":
            cmd.add_argument(
                "--keep-overrides",
                action="store_true",
                help="retain fixed model details as conditional modelOverrides",
            )
            continue
        cmd.set_defaults(keep_overrides=False)
        cmd.add_argument("--overwrite", action="store_true", help="replace an existing provider")
        checks.add_argument("--discover", action="store_true", help="probe first, including with --model")
        fixed = cmd.add_argument_group("Fixed catalogs (skip F5 discovery)")
        fixed.add_argument("--static", action="store_true", help="save a snapshot from the endpoint")
        fixed.add_argument("--model", action="append", help="save this model ID (repeatable)")

    command("probe", probe, "Preview an endpoint's models without saving").add_argument("id")
    command("refresh", refresh, "Force an online refresh of OMP's catalog")
    command("remove", remove, "Remove a provider and back up the file").add_argument("id")
    doc = command("doctor", doctor, "Check YAML, limits and OMP visibility")
    doc.add_argument("--probe", action="store_true", help="check each model endpoint directly")
    doc.add_argument("--no-cross-check", action="store_true", help="skip OMP catalog check")
    for name, handler, help_text in [
        ("export", export_config, "Copy models.yml, including stored secrets"),
        ("import", import_config, "Merge providers from a trusted file"),
    ]:
        cmd = command(name, handler, help_text)
        cmd.add_argument("path")
        cmd.add_argument("--overwrite", action="store_true", help="allow replacement")
    command("install-omp", cmd_install_omp, "Run the official OMP installer").add_argument(
        "--force", action="store_true"
    )
    return ap


def pick_provider(providers):
    if not providers:
        raise ConfigError("Add a provider first.")
    names = list(providers)
    if len(names) == 1:
        return names[0]
    while True:
        choice = ask("Provider number or name")
        if choice in providers:
            return choice
        if choice.isdecimal() and len(choice) < 9 and 1 <= int(choice) <= len(names):
            return names[int(choice) - 1]
        print("  Choose a provider from the list.")


ACTIONS = {
    "a": "add",
    "e": "edit",
    "m": "migrate",
    "p": "probe",
    "r": "refresh",
    "d": "doctor",
    "x": "remove",
    "i": "import",
    "o": "export",
    "s": "status",
    "u": "install-omp",
    "q": "quit",
}


def guided_action(ap, cmd, providers, selected=None):
    argv = [cmd]
    if cmd in ("probe", "edit", "migrate", "remove"):
        argv.extend(["--", selected or pick_provider(providers)])
    if cmd == "doctor":
        argv.append("--probe")
    if cmd in ("import", "export"):
        argv.extend(["--", ask("File", "~/omp-providers.yml")])
    if cmd == "install-omp" and not omp_binary() and not confirm("Run the official installer?"):
        return
    args = ap.parse_args(argv)
    args.guided = True
    if cmd == "migrate":
        provider = providers[args.id]
        if provider.get("models"):
            args.keep_overrides = confirm("Keep model details when those IDs are served?", True)
        args.engine = ask_engine(provider.get("type", "auto"))
        args.server_limits = confirm("Use server limits instead of a 262,144 output default?")
    args.handler(args)


_dashboard_active = False


def paint(value, color):
    if not _dashboard_active or "NO_COLOR" in os.environ:
        return value
    return f"\033[{color}m{value}\033[0m"


def fit(value, width):
    """Pad or elide a plain label in terminal cells before applying styles."""
    text = safe_text(value)
    if text.isascii():
        return text.ljust(width) if len(text) <= width else text[: max(width - 3, 0)] + "..."[:width]
    used = 0
    for i, ch in enumerate(text):
        cells = 0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        if used + cells > width:
            return fit(text[:i], max(0, width - 3)) + "..."[:width]
        used += cells
    return text + " " * (width - used)


def page_start(index, count, size):
    return max(0, min(index - size // 2, count - size))


def home_lines(providers, index, path, width, height):
    w = width - 4
    names = list(providers)
    wide = width >= 80
    rule = paint("-" * w, "2")
    lines = [
        "",
        paint(fit(f"OMP  /  Providers     {len(names)} configured", w), "1;36"),
        paint(fit(path, w), "2"),
        rule,
    ]
    size = height - 9
    if not names:
        lines += [
            "",
            paint("Add your first provider", "1"),
            fit("Press A to connect a local server or gateway.", w),
            fit("Live discovery keeps the model list up to date.", w),
        ]
    else:
        active = providers[names[index]]
        left = min(39, w // 2) if wide else w
        overrides = active.get("modelOverrides")
        policy = overrides.get("*") if isinstance(overrides, dict) else None
        policy = policy if isinstance(policy, dict) else {}
        details = [
            names[index],
            url_label(active),
            "",
            f"Catalog     {mode(active)}",
            f"Engine      {active.get('type', 'auto')}",
            f"API         {active.get('api', 'inherited')}",
            f"Access      {auth_label(active)}",
            "",
            f"Max output  {tokens(policy.get('maxTokens')) if policy.get('maxTokens') else 'per model'}",
            f"Thinking    {thinking_label(policy)}",
            f"Rules       {len(overrides) if isinstance(overrides, dict) else 0}",
        ]
        if not wide:
            size -= 2
        start = page_start(index, len(names), size)
        for row in range(size):
            pos = start + row
            label = " " * left
            if pos < len(names):
                name = names[pos]
                selected = pos == index
                label = (
                    ("> " if selected else "  ")
                    + fit(name, left - 16)
                    + "  "
                    + fit(mode(providers[name]), 12)
                )
                if selected:
                    label = paint(label, "1;7;36")
            if wide:
                detail = fit(details[row] if row < len(details) else "", w - left - 5)
                if row == 0:
                    detail = paint(detail, "1")
                if row == 3 and discovery(active):
                    detail = paint(detail, "32")
                label += paint("  |  ", "2") + detail
            lines.append(label)
        if not wide:
            lines += [paint(fit(url_label(active), w), "2"), fit(f"{details[8]}    {details[9]}", w)]
    lines += [""] * (height - 5 - len(lines))
    if width >= 74:
        shortcuts = [
            "Up/Down  Select     Enter  Preview     F5/R  Refresh OMP",
            "A  Add    E  Edit    M  Make live    X  Remove    ?  More    Q  Quit",
        ]
    else:
        shortcuts = ["Up/Down  Select   Enter  Preview", "A Add  E Edit  F5 Refresh  ? Help  Q Quit"]
    if not names:
        shortcuts = ["A  Add provider    I  Import", "U  Install OMP     ?  Help      Q  Quit"]
    lines += [rule, paint(fit(shortcuts[0], w), "1;36"), fit(shortcuts[1], w), ""]
    return ["  " + line.rstrip() for line in lines]


def decode_key(seq):
    keys = {
        "\x1b[A": "up",
        "\x1bOA": "up",
        "\xe0H": "up",
        "k": "up",
        "\x1b[B": "down",
        "\x1bOB": "down",
        "\xe0P": "down",
        "j": "down",
        "\x1b[5~": "pageup",
        "\xe0I": "pageup",
        "\x1b[6~": "pagedown",
        "\xe0Q": "pagedown",
        "\x1b[15~": "r",
        "\x1b[[E": "r",
        "\x00?": "r",
        "\xe0?": "r",
        "\r": "enter",
        "\n": "enter",
        "\x1b": "back",
        "\x7f": "back",
        "\x08": "back",
    }
    return keys.get(seq, seq.lower())


def read_key():
    if IS_WINDOWS:
        import msvcrt

        seq = msvcrt.getwch()
        if seq in ("\0", "\xe0"):
            seq += msvcrt.getwch()
    else:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        previous = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd, termios.TCSANOW)
            seq = os.read(fd, 1).decode("latin1")
            if seq == "\x1b":
                while len(seq) < 12 and select.select([fd], [], [], 0.06)[0]:
                    ch = os.read(fd, 1).decode("latin1")
                    seq += ch
                    if not ch or (len(seq) >= 3 and (ch.isalpha() or ch == "~")):
                        break
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, previous)
    if seq in ("", "\x03", "\x04"):
        raise KeyboardInterrupt
    return decode_key(seq)


def move(key, index, size, count):
    step = {"down": 1, "up": -1, "pageup": -size, "pagedown": size}.get(key, 0)
    return max(0, min(count - 1, index + step))


def draw(lines):
    print("\033[H\033[?25l" + "\033[K\n".join(lines) + "\033[K\033[J", end="", flush=True)


def begin_action(title):
    print("\033[2J\033[H\033[?25h\n  " + paint(title, "1;36") + "\n", flush=True)


def browse_models(name, rows, source):
    index, query = 0, ""
    while True:
        width, height = shutil.get_terminal_size()
        w, size = max(32, width - 5), max(1, height - 10)
        filtered = [m for m in rows if query.casefold() in m["id"].casefold()]
        lines = [
            "",
            paint(fit(f"{source}  /  {name}", w), "1;36"),
            fit(f"{len(filtered)} models" + (f" matching '{query}'" if query else ""), w),
            paint("-" * w, "2"),
        ]
        start = page_start(index, len(filtered), size)
        for i, m in enumerate(filtered[start : start + size], start):
            label = ("> " if i == index else "  ") + fit(m["id"], w - 2)
            lines.append(paint(label, "1;7;36") if i == index else label)
        if not filtered:
            lines.append(
                "No matches. Press / to search." if query else "No models found. Run Doctor to check."
            )
        lines += [""] * (size + 4 - len(lines))
        if filtered:
            model = filtered[index]
            output = tokens(model.get("maxTokens"))
            ctx = tokens(model.get("contextWindow"))
            vision = "   Images" if "image" in (model.get("input") or []) else ""
            lines += [
                paint(fit(f"Context {ctx}   Max output {output}{vision}", w), "1"),
                fit(f"Thinking   {thinking_label(model)}", w),
            ]
        keys = (
            "Up/Down  Select    /  Filter    F5/R  Refresh OMP    Esc  Back"
            if w >= 62
            else "/ Filter   F5/R Refresh   Esc Back"
        )
        lines += [paint("-" * w, "2"), fit(keys, w)]
        draw(["  " + line.rstrip() for line in lines])
        key = read_key()
        if key in ("back", "q", "enter"):
            return
        if key == "/":
            print("\033[?25h")
            query = ask("Filter by ID (Enter clears)", "")
            index = 0
        elif key == "r":
            rows = refreshed_models(name)
            source, index = "OMP", 0
        else:
            index = move(key, index, size, len(filtered))


def refreshed_models(name):
    begin_action("Refreshing OMP catalog...   Ctrl+C to cancel")
    return [m for m in catalog_models(refresh=True) if m["provider"] == name]


def dashboard(ap):
    index = 0
    path = models_yml_path()
    providers = load_config(path).get("providers", {})
    while True:
        width, height = shutil.get_terminal_size()
        if width < 46 or height < 14:
            begin_action("Compact menu")
            return menu(ap)
        names = list(providers)
        draw(home_lines(providers, index, path, width, height))
        key = read_key()
        if key in ("back", "q"):
            return 0
        if key == "?":
            begin_action("Keyboard shortcuts")
            print("  Up / Down or J / K   Move selection     PgUp / PgDn   Scroll")
            print("  Enter or P           Preview the selected endpoint directly")
            print("  F5 or R              Refresh OMP and inspect the selected provider")
            print("  A  Add       E  Edit settings     M  Make live     X  Remove")
            print("  D  Doctor    S  Status            I  Import        O  Export")
            print("  U  Install OMP   Q  Quit          :q  Cancel a prompt")
            print("\n  In OMP, open /models, select a provider in the sidebar and press F5.")
            input("\n  Press Enter to go back ")
            continue
        if key == "enter":
            key = "p" if names else "a"
        if key not in ACTIONS:
            index = move(key, index, height - 11, len(names))
            continue
        selected = names[index] if names else None
        try:
            cmd = ACTIONS[key]
            if key in ("p", "r") and selected:
                if key == "r":
                    rows = refreshed_models(selected)
                else:
                    begin_action("Checking endpoint...   Ctrl+C to cancel")
                    rows, _ = probe_models(providers[selected])
                browse_models(selected, rows, "OMP" if key == "r" else "Endpoint")
                continue
            begin_action(f"OMP  /  {cmd.capitalize()}     :q to cancel")
            guided_action(ap, cmd, providers, selected)
        except (Cancelled, KeyboardInterrupt):
            continue
        except (ConfigError, OSError) as exc:
            print("\033[?25h\n  " + paint(safe_text(exc), "33"))
        input("\n  Press Enter to return to providers ")
        path = models_yml_path()
        providers = load_config(path).get("providers", {})
        added = [n for n in providers if n not in names]
        if added:
            index = list(providers).index(added[0])
        else:
            index = min(index, max(0, len(providers) - 1))


def interactive(ap, plain):
    width, height = shutil.get_terminal_size()
    if plain or not sys.stdout.isatty() or os.getenv("TERM") == "dumb" or width < 46 or height < 14:
        return menu(ap)
    restore = None
    if IS_WINDOWS:
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetStdHandle.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.GetStdHandle(-11))
        mode = ctypes.c_ulong()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)) or not kernel.SetConsoleMode(
            handle, mode.value | 4
        ):
            return menu(ap)
        restore = mode.value
    global _dashboard_active
    try:
        _dashboard_active = True
        print("\033[?1049h", end="", flush=True)
        return dashboard(ap)
    except KeyboardInterrupt:
        return 0
    finally:
        _dashboard_active = False
        print("\033[0m\033[?25h\033[?1049l", end="", flush=True)
        if restore is not None:
            kernel.SetConsoleMode(handle, restore)


def menu(ap):
    print("OMP helper    Type :q at a prompt to cancel.")
    while True:
        path = models_yml_path()
        print(f"\n{path}")
        providers = load_config(path).get("providers", {})
        for i, (name, p) in enumerate(providers.items(), 1):
            print(
                f"  {i:>2}  {safe_text(name):<20} {mode(p):<13} {safe_text(p.get('type', 'auto')):<12} {auth_label(p)}"
            )
            print(f"      {url_label(p)}")
        if not providers:
            print("  No providers configured. Choose A to add one.")
        print("\n  [A] Add     [E] Edit     [M] Make live    [P] Preview models")
        print("  [R] Refresh [D] Doctor   [X] Remove       [S] Status")
        print("  [I] Import  [O] Export   [U] Install OMP  [Q] Quit")
        try:
            action = ask("Action or number to preview", "q").lower()
            selected = None
            if action.isdecimal() and len(action) < 9 and 1 <= int(action) <= len(providers):
                selected = list(providers)[int(action) - 1]
                cmd = "probe"
            else:
                cmd = ACTIONS.get(action, action)
                if cmd not in ACTIONS.values():
                    print("  Choose one of the letters above or a provider number.")
                    continue
        except (Cancelled, KeyboardInterrupt):
            return 0
        if cmd == "quit":
            return 0
        try:
            guided_action(ap, cmd, providers, selected)
        except (Cancelled, KeyboardInterrupt):
            print("\nCancelled.")
        except (ConfigError, OSError) as exc:
            print(f"\nCould not complete action. {exc}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    ap = parser()
    args = ap.parse_args(argv)
    try:
        if args.cmd:
            return args.handler(args) or 0
        if sys.stdin.isatty():
            return interactive(ap, args.plain)
        ap.print_help()
        return 2
    except (ConfigError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (Cancelled, KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
