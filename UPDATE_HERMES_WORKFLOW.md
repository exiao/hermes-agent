# Fork workflow

This is a personal fork of `NousResearch/hermes-agent`. Kept here so code changes
live as commits, not as MD patch notes scattered in `~/.hermes/plans/`.

## Layout

```
origin    → https://github.com/exiao/hermes-agent.git       (fetch + push)
upstream  → https://github.com/NousResearch/hermes-agent.git (fetch only;
                                                              push URL set to
                                                              DISABLED_NEVER_PUSH_UPSTREAM)
```

## Branches

| Branch | Role |
|---|---|
| `main` | Pristine mirror of `upstream/main`. Never commit here directly. |
| `live-config` | Long-lived integration branch. All local-only changes documented in `~/.hermes/plans/hermes-patches/*.md` converge here as real commits. This is what the running gateway checks out. |
| `feat/*`, `fix/*` | Short-lived feature/fix branches off `live-config`. Merge back via PR-to-self on GitHub (keeps history reviewable). |

### Commit ↔ patch-note mapping (as of 2026-04-17)

Every commit on `live-config` should reference its patch note in the body:

| Commit | Patch note |
|---|---|
| `feat(tools): add send_file tool …` | `send-file-attachment.md` |
| `feat(gateway): no-edit-mode streaming …` | `signal-streaming-patch.md`, `signal-streaming-split-patch.md` |
| `feat(gateway/signal): native formatting …` | `signal-reply-patch.md`, `signal-markdown-strip-patch.md`, `signal-italic-*.md` |
| `fix(cli): runtime provider inherits …` | `proxy-fix.md` |
| `fix(tools): strip temperature=0.1 …` | `tool-temperature-removed.md` |
| `fix(tools): isolate tool imports …` | `resilient-tool-discovery.md` |
| `feat(toolsets): register send_file …` | `send-file-toolset-registration.md` |

Notes that stay as MD (not code in this repo):
- `env-masked-display-writeback-bug.md` — postmortem, no code fix
- `proxy-watchdog-stale-pid-fix.md` — targets `~/.hermes/watchdog/`, outside repo
- `sentry-mcp-to-skill-migration.md` — config + skill files, outside repo
- `pre-upgrade-snapshot-*.md`, `upstream-pr-plan-*.md` — planning meta-docs

## Daily rules

1. **Never push to `upstream`.** The push URL is physically broken; if you see it
   work, something was misconfigured — stop and restore it.
2. **Never commit directly to `main`.** It exists only to track upstream.
3. **Work happens on feature branches**, merged into `live-config` via GitHub PR.
4. **`git stash push --include-untracked`** before branch ops. Never
   `git checkout -f` or `reset --hard` without stashing first (per project
   AGENTS.md rule).
5. **Config stays out.** `config.yaml`, `.env`, credentials — all live in
   `~/.hermes/` outside this checkout. The fork is pure code.
6. **Every commit on `live-config` references a patch note** in `~/.hermes/plans/hermes-patches/`.
   If you're about to commit something without one, write the note first — it
   doubles as the commit body and future-you's reapply guide.

## Syncing with upstream

```bash
git stash push --include-untracked -m "pre-upstream-sync"  # save any WIP first
git fetch upstream
git checkout main
git merge --ff-only upstream/main        # must fast-forward; if not, something
                                         # committed to main directly — bad
git push origin main                     # NOTE: agent safety guards block this;
                                         # Eric must run it manually, or use
                                         # HERMES_BACKUP_BYPASS=1

git checkout live-config
git merge main                           # merge, not rebase — force-with-lease
                                         # is blocked by safety guards so rebase
                                         # can't be pushed. Merge keeps history
                                         # but avoids the tooling conflict.
# resolve any conflicts, then:
git push origin live-config
git stash pop                            # restore WIP if stashed
```

**Why merge, not rebase:** The `block-dangerous-merges` guards block
`--force-with-lease` and `--force` pushes at three layers (PATH wrapper,
Claude Code hook, Hermes Agent plugin). Since rebase rewrites history
and requires a force push, it's incompatible with the safety setup.
Merge commits are noisier but push cleanly.

Do this weekly, or when an upstream fix is needed.

## Starting a feature

```bash
git checkout live-config
git pull
git checkout -b fix/some-descriptive-name
# ... work, commit, push ...
git push -u origin fix/some-descriptive-name
# open PR on GitHub against exiao/hermes-agent `live-config` branch
```

## Upstreaming something back

If a fix is general-purpose and worth contributing back to `NousResearch`:

```bash
git checkout -b upstream/fix-name main   # branch from upstream main, not live-config
git cherry-pick <commit-sha-from-live-config>
git push origin upstream/fix-name
# open PR on GitHub from exiao/hermes-agent:upstream/fix-name → NousResearch/hermes-agent:main
```

## Why this instead of MD patch notes alone

MD patch notes in `~/.hermes/plans/hermes-patches/` describe code behavior in
prose. On their own they:

- don't apply themselves
- rot silently when upstream changes
- can't be tested
- can't be reviewed as diffs
- can't be rolled back atomically

Code belongs in git. Patch notes stay — but now as **reapply guides paired
with a real commit on `live-config`**. The commit is the source of truth;
the MD is the human-readable "why" next to it.

## Development Environment

`source ./activate` (`activate.fish`, `activate.ps1`) provisions and activates the PM environment; pick an isolated `HERMES_HOME`/`HERMES_RUNTIME_DIR` first
(`apps/docs/content/en/reference/package-management.md#developer-workflow`). Tests need the separate test
environment in `CONTRIBUTING.md`. **`python scripts/check`** (`just check`) runs every blocking
lint check CI runs, with CI's pinned tools; `--install-hook pre-push` runs it on every push (re-run
after pulling to refresh the hook). `just` lists every developer command (lefthook calls the same
recipes); a new command is a `scripts/` file plus a recipe. The `HX0xx`/`PS-P0x` rules and their
fixes are in `scripts/code_health/config.py`; `# noqa` does not waive a finding,
`# health: allow <RULE> -- <why>` does.

## Project Structure

The filesystem is canonical. Load-bearing entry points:

```
hermes-agent/
├── run_agent.py          # AIAgent facade; the turn loop lives in agent/turn_*.py
├── cli.py                # HermesCLI (REPL, slash dispatch) + hermes_cli/cli_*_mixin.py
├── persistence/          # storage interface and its sqlite/ backend
├── hermes_constants.py   # get_hermes_home(), display_hermes_home() — profile-aware paths
├── scripts/              # check, run_tests.sh, code_health/, ci/
├── evals/                # live-model A/B and probe harnesses
└── apps/docs/            # Fumadocs docs app
```

**User state:** `~/.hermes/config.yaml` (settings), `.env` (secrets only), `logs/` (`hermes logs`);
all profile-aware via `get_hermes_home()`.

### Packages and Python shape

A topic that outgrows its file becomes a folder: `<stem>/__init__.py` is the **facade** (its
docstring names each module's job, `__all__` is the surface, PEP 562 `__getattr__` only for a
measured startup cost or import hazard it names; no behaviour; `tools/connectors/` is the model),
`<stem>/<topic>.py` holds the code. Flat `<stem>_<topic>.py` siblings (`gateway/run.py`,
`cron/scheduler.py`) stay until touched; add none unless an area AGENTS.md still prescribes one
(`tui_gateway` RPC methods, `tools/` backends). A family folder keeps its ABC/Protocol, one module
per variant and a name → variant table (`terminal_backends/`, its table still in
`backends.py`). Tool folders register from `tool.py`; tests mirror folders.

- **Find code by topic:** `search_files` for `def name` in `<stem>/` and `<stem>_*.py`, not the facade.
- **Imports go at module top:** topic modules import one another, never the facade; a cycle means
  a shared name belongs in a lower module. Patch where the name is looked up.
- **Size and complexity are ratcheted per unit:** new functions CC ≤ 20, ≤ 300 lines, nesting ≤ 6;
  files ≤ 2,000 lines; units already over may only go down (move code into `<stem>/`).
- **Shape:** code imports on 3.11 (no PEP 695 syntax); import has no side effect but tool registration
  and `hermes_constants`' retired-profile-home audit hook (no I/O, threads, config or env reads); input is parsed where it enters into a frozen dataclass, `Enum`,
  `Literal` or the area's wire model (Pydantic in `tui_gateway`); one return shape per function;
  dispatch by table, not `if name ==` ladders; collaborators are objects, not mixins; no module
  constant kept only for tests to patch.
- **No re-export shims for internal moves;** internal paths are not API. Moving a symbol means
  fixing its docs in the same PR (search `apps/docs`, `skills/`, every `AGENTS.md`).
