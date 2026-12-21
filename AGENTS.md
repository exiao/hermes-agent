# Hermes Agent - Development Guide

This root file is a hub: what applies everywhere, then a routing table. Each area's `AGENTS.md`
loads automatically when you work in that directory; read it before editing there.
`python scripts/check` caps this file at 12k chars and every root-to-area chain at 30k: long form
goes in `apps/docs/content/en/developer-guide/`.

## This checkout is a fork

Eric's fork (`exiao/hermes-agent`). Before editing, follow the [daily rules](UPDATE_HERMES_WORKFLOW.md#daily-rules). Use [upstream sync](UPDATE_HERMES_WORKFLOW.md#syncing-with-upstream) only for sync work. Never push to upstream or directly to main.

**Never give up on the right solution.**

## What Hermes Is

Hermes is a personal AI agent that runs one agent core across a CLI, a TUI, an Electron desktop
app, a web dashboard, ACP editors and a messaging gateway (25+ platform plugins). It is extended
through **plugins and skills**, not by growing the core.

Two invariants shape almost every design decision and are the lens for reviewing any change:

- **Per-conversation prompt caching is sacred.** Mutating past context, swapping toolsets,
  reloading memories or rebuilding the system prompt mid-conversation breaks the cached prefix and
  multiplies the user's cost; the ONE exception is context compression. Slash commands that change
  system-prompt state defer to the next session, with an opt-in `--now` (`/skills install --now`).
- **The core is a narrow waist; capability lives at the edges.** Every model tool is sent on
  every API call, so the bar for a new *core* tool is high. New capability should arrive as a
  CLI command + skill, a service-gated tool, or a plugin — not as core surface.

A change to the stock system prompt or `tools[]` fails `tests/ci/test_prompt_surface.py` until
`scripts/ci/prompt_surface.py render` is committed with it, and that snapshot
(`tests/fixtures/prompt_surface/`) needs a hermes-agent-core approval to merge.

## Choosing a change

For proposals and triage, apply the [contribution rubric and footprint ladder](apps/docs/content/en/developer-guide/contributing.md#contribution-rubric). Only close as implemented on main, unreproducible or incoherent. Leave doubtful cases open. Maintainers decide questions of taste. Gate outbound telemetry behind an opt-in, and keep `.env` for secrets only (behaviour goes in `config.yaml`). Prefer an existing extension point over a new core tool.

**Before you call it a bug,** verify the claim AND the intent (`git log -p -S "<symbol>"`): the
isolation is often the design (profiles are islands on purpose), an absence can be load-bearing,
and a fix that cannot point to the line where the bug manifests has an unverified premise.

**Security:** `SECURITY.md` is the scope authority. A §3.1 finding goes private (GitHub Security
Advisories or security@nousresearch.com), never into a public issue, PR, commit or comment; §3.2
hardening is ordinary public work. Name the §2 boundary crossed, with a repro on `main`.

## Working locally

For simple queries, skip setup and unrelated routes. Before running code, isolate `HERMES_HOME` and `HERMES_RUNTIME_DIR`. Use the [development environment](UPDATE_HERMES_WORKFLOW.md#development-environment) for setup and checks and [project structure](UPDATE_HERMES_WORKFLOW.md#project-structure) for navigation. Before changing Python modules follow the [package rules](UPDATE_HERMES_WORKFLOW.md#packages-and-python-shape). Run `python scripts/check` for CI lint.

## Rules that apply everywhere

- **No defensive clutter:** no wrappers or `try/except: pass` around code that cannot fail, no flags
  nobody sets, no dead code wired in without E2E proof. Comments keep the WHY, cut the WHAT.
- **Never infer process identity from argv substrings;** use
  `gateway.status.looks_like_gateway_command_line` / `hermes_cli.update_cmd._hermes_holder_subcommand`
  (HX003).
- **Never hardcode `~/.hermes`:** `get_hermes_home()` for paths, `display_hermes_home()` for text
  (HX001). `_get_profiles_root()` is HOME-anchored on purpose.
- **One process serves many profiles.** Code that runs outside a turn (boot probes, eviction,
  tickers, deferred callbacks, RPC methods, thread hops, child spawns) binds the owning profile scope
  explicitly; `os.environ`, module globals and import-time values hold the launch profile's, so an
  unbound read is a silent default-profile leak. Binding points and seams: `gateway/AGENTS.md`
  § Profile scope (HX002/HX004/HX005/HX012, PS-P05/P06).
- **Machine facts and executable lookup go through `hermes_platform`.**
- **Dependencies carry upper bounds** (`>=floor,<next_major`; git URLs and Actions pinned to a SHA);
  after editing `pyproject.toml` run `hermes pm lock` and commit `uv.lock`; never mutate a Hermes
  environment with raw pip/uv.
- **TypeScript (desktop, TUI):** feature-owned nanostores over threaded state, thin route roots,
  narrow hooks and colocated action modules, `interface` for props and shared shapes, table-driven
  dispatch over condition ladders; desktop keeps routes in `src/app`, atoms in `src/store`, pure
  helpers in `src/lib`.
- **Don't add core/plugin crossings:** core never imports a specific bundled plugin, and plugins
  use only the published plugin API (`hermes_cli/data/plugin_api.json`, `ctx`). Existing crossings
  are baselined; `scripts/boundary_lint.py` fails the test suite (not `scripts/check`) on new ones.
- **A new config key or slash command ships with its docs** (`tests/ci/test_docs_drift.py`).
- **Commits and PRs:** rebase onto `main` before merging (a squash from a stale branch silently
  reverts newer fixes); 1–2 invariant tests per fix, proven red on the base.
- **Tests:** always `scripts/run_tests.sh`, never bare `pytest`; behaviour contracts (and
  Hypothesis for property/stateful contracts), never change-detectors or source-reading tests;
  OS-specific code runs on that OS via `@pytest.mark.platforms(...)`, never by faking
  `sys.platform`; never write to `~/.hermes/`.

## Routing Table

| Area | Read | Covers |
|---|---|---|
| `run_agent.py`, `agent/` | `agent/AGENTS.md` | turn phases, message-flow invariants, compression, model/aux resolution, i18n |
| `cli.py`, `hermes_cli/` | `hermes_cli/AGENTS.md` | CLI mixins, slash registry, config system, skins, `hermes update`, profiles / multiplex |
| `gateway/` | `gateway/AGENTS.md` | adapters, message guards, streaming, notifications, token locks, § Profile scope |
| `plugins/platforms/` new adapter | `gateway/platforms/ADDING_A_PLATFORM.md` | step-by-step adapter guide |
| `tools/` | `tools/AGENTS.md` | adding tools, registry, toolsets, delegation, session-scoped surface tools |
| `plugins/`, `hermes_cli/plugins*.py` | `plugins/AGENTS.md` | plugin kinds, native compat contract, in-tree policy, boundary lint |
| `plugin-catalog/` | `plugin-catalog/README.md` | catalog admission rules (mirrored in the developer guide; keep identical) |
| `tui_gateway/`, `ui-tui/` | `tui_gateway/AGENTS.md` | process model, JSON-RPC transport, slash flow |
| `web/`, `hermes_cli/web_routers/` | `web/AGENTS.md` | dashboard embeds the real TUI |
| `apps/desktop/` | `apps/desktop/AGENTS.md`, `apps/desktop/src/AGENTS.md` | state authority, gateway backend contract, slash palette, Bot Mode |
| `skills/`, `optional-skills/`, `agent/curator*.py` | `skills/AGENTS.md` | frontmatter, authoring standards, curator |
| `cron/`, kanban | `cron/AGENTS.md` | scheduler invariants, job fields, kanban dispatcher |
| `tests/` | `tests/AGENTS.md` | runner, placement, Hypothesis, OS markers, `wine2e`, banned shapes |
| `pm/`, `pyproject.toml` | `pm/AGENTS.md` | pinning policy, PM-owned environments, release-age rule |
| `hermes_platform/` | `hermes_platform/AGENTS.md` | host facts, resolvers |
| `acp_adapter/` | `apps/docs/content/en/developer-guide/acp-internals.md` | ACP server for editors |
| `providers/` | `providers/README.md` | `ProviderProfile` registry and ABC |

PR workflow: `CONTRIBUTING.md` (maintainers: the `hermes-agent-dev` skill, not shipped here).
