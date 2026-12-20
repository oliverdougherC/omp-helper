# Design

## Source of truth
Active, 2026-12-20. The terminal dashboard, guided prompts and CLI share the workflows in [README.md](README.md) and [omp_helper.py](omp_helper.py). The repository had line prompts, no graphical assets or screenshot baseline.

## Brand
A compact, calm companion to OMP. Use the real provider name, mode and endpoint as landmarks. Never display secrets.

## Product goals
Make adding a working endpoint and checking newly served models quick. Keep live discovery the default. Leave login, roles and model selection to OMP.

## Personas and jobs
Local inference users change servers and models frequently. Gateway users need repeatable setup, environment keys and visibility into per-model capabilities.

## Information architecture
Start with providers. Select a provider to inspect the endpoint, or refresh OMP to see its effective catalog. Keep add, edit and refresh visible. Group file operations and diagnostics under help. Keep all commands available without a dashboard.

## Design principles
Show defaults before saving. Distinguish what the endpoint reports from what OMP uses. Preserve a clear way back and confirm replacements and removal.

## Visual language
Use terminal colors on the user's background. Use bold headings, cyan for selection and actions, green for live status, amber for warnings, and plain text labels throughout. Align numeric columns, separate sections with whitespace and thin rules. No animation or external fonts.

## Components
The dashboard owns selection, viewport and shortcuts. Prompts share field validation, defaults, preview and confirmation with the plain menu. Catalog rows carry model ID, context, output and thinking information.

## Accessibility
All actions work by keyboard. Indicate focus with a marker independent of color. Respect NO_COLOR and support a linear plain mode for screen readers, limited terminals and scrollback. Leave cursor and input settings intact on exit.

## Responsive behavior
Use a detail pane when space permits. Keep narrow windows single-column and provide a plain menu on very small screens. Scroll long lists with the selection. Do not require a mouse or function keys.

## Interaction states
Show a first-run action for empty lists. Label network activity before it starts, distinguish empty results from failures and offer a retry or offline setup. Show the saved path and the next OMP action on success.

## Content voice
Use concrete verbs, model IDs and units. Explain F5 in context. Errors should identify the field or service and suggest a recovery step.

## Implementation constraints
Preserve Python 3.10+, PyYAML and single-script distribution. Exercise redirected output, narrow layouts, Windows and Unix keyboard mappings, and the real OMP registry in isolated profiles.

## Open questions
- [ ] Maintainers can record any terminal-specific key translation issues found in native Windows and Linux smoke tests.
