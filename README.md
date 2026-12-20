# omp-helper

Manage [Oh My Pi](https://omp.sh) providers from a terminal. Connect once, then press **F5** to pick up models that appear or disappear. New providers use live discovery, automatic thinking detection and a **262,144-token** default output limit.

## Get started

Use OMP **19.8.5 or newer** for wildcard defaults. Tested with 19.8.6. On macOS, Linux, WSL or Windows, run from this directory using [uv](https://docs.astral.sh/uv/).

```sh
uv run omp_helper.py
```

Or use Python 3.10+ with PyYAML. Substitute `python3` on Unix or `py` on Windows as needed.

```sh
python -m pip install "PyYAML>=6"
python omp_helper.py
```

1. Press **A**. Give the provider a short, unique name and paste its API root or full model-list URL.
2. Press Enter for a keyless server, or enter the **name** of an environment variable containing the API key. Export it in the shell running both OMP and the helper. Type `!` to enter a stored key privately.
3. Choose the serving engine if known, such as `sglang`, `vllm` or `llama.cpp`. Otherwise press Enter for `auto`. Choose **live**, check the preview and confirm.
4. Press **F5** or **R** in the helper to refresh the OMP catalog and inspect the selected provider. **Enter** instead previews what the endpoint reports directly.

**Inside OMP**, reopen it after editing the configuration. Run `/models`, select the provider in the sidebar and press **F5**. Select an individual provider, since “All models” has no specific endpoint to refresh. Some Mac keyboards require Fn+F5. To convert an existing fixed list, use **M** in the helper.

| Key | Dashboard action |
| --- | --- |
| Up / Down, J / K, PgUp / PgDn | Move through providers or models |
| Enter or P | Preview the selected endpoint |
| F5 or R | Ask OMP to refetch its catalog and show effective settings |
| / | Filter models by ID. Submit an empty filter to clear it |
| A, E, M, X | Add, edit, make live, remove |
| D, S | Diagnose providers, check OMP and config paths |
| I, O, U | Import, export, install OMP |
| ?, Esc, Q | Show help, return, quit |

Use `:q` or Ctrl+C to cancel a guided action. Run `python omp_helper.py --plain` for numbered prompts and scrollback. Limited terminals use this automatically. Set `NO_COLOR` to disable styling.

## Command line

```sh
python omp_helper.py add --id local --base-url http://127.0.0.1:8000/v1 --keyless --engine sglang
python omp_helper.py add --id gateway --base-url https://gateway.example/v1 --auth-env MY_API_KEY
python omp_helper.py edit gateway --auth-env NEW_KEY
python omp_helper.py migrate local --keep-overrides --dry-run
python omp_helper.py migrate local --keep-overrides
```

Supplying `--id` and `--base-url` skips the add wizard. The default is keyless. Use `--dry-run` to inspect changes or `--no-probe` to configure an offline server with its complete API root. Changing a keyed URL requires explicitly supplying the credentials again. Use `add --overwrite` only to replace an entire provider.

For a server with no reported limits, the first command creates this entry in `models.yml`.

```yaml
providers:
  local:
    baseUrl: http://127.0.0.1:8000/v1
    api: openai-completions
    auth: none
    type: sglang
    discovery:
      type: openai-models-list
    modelOverrides:
      '*':
        maxTokens: 262144
```

- Generic discovery expects an OpenAI-compatible `data` array of objects with text IDs. It uses Bearer authentication for keyed model lists. Paste an exact URL such as `https://example.org/api/models` or use `--bare` to avoid adding `/v1`. When adding a root, setup tries the bare path after a 404.
- Use `--api openai-responses` or `--api anthropic-messages` to change inference formats. The list endpoint must still support generic discovery. See `add --help` for headers and compatibility flags.
- Migration drops the fixed list. `--keep-overrides` carries model details forward only when a matching ID is served. Existing overrides take priority. Migration leaves other providers and OMP roles alone.

## Output limits and thinking

**Live** uses a wildcard rule so future IDs get 262,144 too. Setup keeps known smaller output caps and context windows through exact rules. **Custom** lets you choose a different limit and thinking levels. A wildcard overrides even a smaller limit on a newly discovered model. F5 changes the catalog without rewriting YAML. Run `migrate NAME` again to protect new smaller models. Rules already saved for individual IDs stay in place.

**Server** (`--server-limits`) omits the wildcard cap, so OMP tracks changing server limits. On edit it removes the selected rule's output setting. For older OMP versions, `--fill-limits` supplies the fallback only for current IDs missing output limits.

**Fixed** (`--static`) saves a snapshot. **Manual** (`--model ID`, repeatable) saves specific IDs. Both skip F5 discovery. Fixed entries use reported limits or the fallback, capped at known context. When context is unknown, a large manual output raises the configured context to fit. Specify the real context when known. A local setting cannot increase server capacity.

```sh
python omp_helper.py edit local --thinking low medium high --default-thinking medium
python omp_helper.py edit local --target org/my-model --max-tokens 32k --vision
python omp_helper.py edit local --auto-thinking
python omp_helper.py add --id manual --base-url http://localhost:8000/v1 --model custom --context 1m --max-tokens 256k --thinking low high xhigh
```

By default, live discovery follows the endpoint and OMP's engine rules. For incorrect metadata, set supported levels in **E → defaults** or pass `--thinking`. Use `--no-reasoning` to disable reasoning or `--auto-thinking` to remove the selected override. `--target` accepts one ID or a quoted live wildcard pattern. Exact overrides take precedence over patterns. The engine determines how OMP sends the effort and turns thinking off. Counts accept integers, `k` for 1,024 and `m` for 1,048,576.

See OMP's [configuration reference](https://github.com/can1357/oh-my-pi/blob/v19.8.6/docs/models.md#provider-level-fields) and [model discovery rules](https://github.com/can1357/oh-my-pi/blob/v19.8.6/docs/models.md#generic-openai-compatible-discovery).

## Diagnostics and files

```sh
python omp_helper.py status
python omp_helper.py list
python omp_helper.py probe gateway
python omp_helper.py refresh
python omp_helper.py doctor --probe
python omp_helper.py export providers.yml
python omp_helper.py import providers.yml
python omp_helper.py remove gateway
```

- OMP can return cached models. Use `doctor --probe` to compare IDs with the endpoint. `--no-cross-check` skips OMP. Direct probes do not run command credentials or resolve custom headers or OAuth. Use OMP for these providers.
- `status` reports the active path from `omp config path`. The helper respects profiles, `PI_CODING_AGENT_DIR`, `models.yml` and `models.yaml`. If OMP is missing, `install-omp` runs its official installer.
- Changes create timestamped sibling backups before atomic replacement. PyYAML can change formatting and discard comments. Copy the indicated backup over the active file to undo.
- Exports and backups include stored keys and headers. Prefer `--auth-env` to `--api-key`. OMP stores environment names and literal values in the same field. The helper treats uppercase identifiers as variable names when probing a saved provider. Only import trusted files. Use `--overwrite` for import or export conflicts.

## Tests

Run `python -m unittest -v` with PyYAML installed. Set `OMP_INTEGRATION=1` to also run OMP against a temporary profile and local model server. The integration tests exercise catalog replacement and the actual SGLang request body for high and disabled thinking. OMP may contact online catalog services during refresh.
