# Gateway and memory-tool PR review patterns

Recurring review findings on fork PRs that (a) suppress or sanitize what tool
progress shows on a channel (`gateway/run_turn_progress.py`, the
`_progress_build_message_with_display_rules` override in `gateway/run.py`,
`gateway/display_config.py`), (b) change the memory tool's overflow behavior
(`tools/memory_tool.py` spill-to-pending), or (c) auto-append MEDIA tags to gateway
replies. The first automated review wave on these PRs is where the real
second-order bug usually hides, even with green CI. Verify each finding against
the live head before acting.

## Class A: leak/display-suppression PRs — cover the WHOLE surface, not the obvious tool

A PR that hides "code-bearing" tool output almost always under-scopes the surface.
Two recurring P1s, both real, both green-CI-invisible:

### A1. Every tool whose preview echoes raw shell/stdin must be in the suppression set
The code-bearing tool set is the gate: today an inline
`{"terminal", "execute_code", "process"}` in
`gateway/run.py` `_progress_build_message_with_display_rules`. Authors seed it with the
obvious `{terminal, execute_code}` and miss `process`: its `write`/`submit`
actions carry raw stdin `data`, and `agent/display.py build_tool_preview()`
echoes that data (first ~20 chars). So `process(action="submit",
data="cat ~/.hermes/.env")` falls through to the generic-preview branch and
posts the command to the channel under hide mode.
- Verify by reading `build_tool_preview()`: any tool whose branch surfaces
  `command`/`code`/`data`/stdin is part of the terminal surface.
- Fix: add the tool name to that set (AND the mirrored `_CODE_BEARING_TOOLS` in
  `tests/test_tool_friendly_names.py` — the harness duplicates the set).

### A2-bias. NEVER fix a per-channel leak by changing the GLOBAL default (the live-config-is-shared trap)
This fork's `live-config` is ALSO the branch the owner's personal Hermes runs.
So a leak on one customer channel (WhatsApp) must be fixed as a per-platform
OPT-IN, never by flipping a global default or removing existing developer-facing
behavior. This was corrected TWICE in one session: first an attempt to set
`tool_progress: "off"` for WhatsApp (kills the friendly previews the owner built AND
is the wrong lever), then a version of `hide_code_in_progress` that changed the
default behavior for everyone. Both were rejected: the code preview stays on for
personal installs, and only the customer channel opts in.
- The raw ```bash command block is a WANTED feature on personal/CLI installs.
  Don't remove it globally; gate it behind a new key that defaults to the OLD
  behavior (`False`), and have ONLY the customer channel opt in (in the bloombot
  config repo, not the fork). Verify: `resolve_display_setting({}, "telegram",
  "<key>")`, `(..., "cli", ...)`, and any unknown platform still return the
  pre-PR value; only the explicitly-opted channel changes.
- The opt-in is two PRs: the fork PR adds the gated key (default off); a separate
  bloombot-config PR sets `display.platforms.whatsapp.<key>: true`. The config
  key is simply ignored until the fork PR deploys, so fork-first is the clean
  order but config-first does no harm.
- General rule for any `live-config` behavior change: if it would alter what
  the owner sees on their own Signal/CLI Hermes, it's mis-scoped. Make it opt-in.

### A2. The per-platform DEFAULT for the channel the PR protects must actually flip
New display keys go in `gateway/display_config.py` `_GLOBAL_DEFAULTS` (usually
`False`) plus tier dicts (`_TIER_HIGH/MEDIUM/LOW/MINIMAL`). A customer-facing
platform like `whatsapp` inherits a shared tier dict that does NOT set the new
key, so `resolve_display_setting(..., "whatsapp", "<key>")` falls through to the
global `False` — leaving the exact default leak the PR exists to close OPEN.
Worse when the adapter declares `supports_code_blocks = True` (renders raw
```bash blocks to end users).
- Verify: does the platform's entry in `_PLATFORM_DEFAULTS` set the new key, or
  only inherit a tier? Check the adapter's `supports_code_blocks`.
- Fix: override per-platform like the existing slack/telegram entries do —
  `"whatsapp": {**_TIER_MEDIUM, "hide_code_in_progress": True}` — don't mutate
  the shared tier dict (it's reused by other platforms). Keep the opt-out path
  (`display.platforms.<platform>.<key>: false`) for personal installs.
- NOTE the tension with A2-bias: when the channel is also the ONE place the owner
  wants protected and personal installs share the branch, prefer the explicit
  config-repo opt-in over baking the protected default into the shared tier dict.
  Bake-into-tier only when the platform is exclusively customer-facing.

### A3. Bash-block precedence bug (why a rewritten command STILL leaks raw)
The fenced command block (today `TurnRunner._progress_terminal_blocks` in
`gateway/run_turn_progress.py`) is built and returned BEFORE any friendly label
whenever the adapter has `supports_code_blocks=True` and tool is `terminal`. So `display.tool_display_rewrite`
(the "nice previews" config) is bypassed entirely on code-block platforms and the
raw command wins. A correct hide-mode fix must either (a) not build the block
when hide is on, or (b) reorder so the friendly label wins. Current code does
both in `_progress_build_message_with_display_rules`: a resolved label or
`hide_code_in_progress` returns before the upstream builder runs.

Regression shapes:
- progress-callback test: `cb("process", preview='submit "cat ~/.hermes/.env"')`
  under `hide_code_in_progress=True` asserts the secret/`cat ` is absent; a
  second test asserts it still shows when hide is off.
- display_config test: `resolve_display_setting({}, "whatsapp", "<key>") is True`
  (stock config) when baked into tier, OR `is True` only with the explicit
  config-repo override when opt-in; plus personal platforms (telegram/discord/cli/
  unknown) stay `False`. Fail-before by reverting display_config.

## Class B: memory spill-to-pending dedup pitfalls (`tools/memory_tool.py`)

When overflow appends to `episodes/.pending.md` as `TARGET\tCONTENT` records,
the dedup guard is the bug farm. Codex P2 cluster, all real:

- B1. Dedup must parse records and scope to the SAME target's content column.
  Scanning the whole raw file matches `memory\t`/`user\t` prefixes, so a `memory`
  line suppresses a distinct `user` add (different drain target), and an entry
  whose text contains a target word (`"memory"`, `"user"`) substring-false-matches
  the prefix. Parse `tgt, _, rest = ln.partition("\t")`, keep only `rest` where
  `tgt == target`.
- B2. Strip `[date][tag]` metadata before BOTH the substring guard and the
  Jaccard check. Two short same-day facts ("User prefers Python" / "...Rust")
  cross the 0.6 threshold on shared date/tag tokens otherwise.
- B3. Flatten newlines before writing. Multiline content emits multiple physical
  lines and a line-oriented drain drops/misroutes the continuation lines. Use
  `" ".join(content.split())`.
- B4. Distinguish dedup from write-failure. A caught exception that returns a
  falsy "not written" while the caller still reports `success: True` silently
  loses the fact (the entry is in neither hot memory nor the queue). Return a
  3-state `"written"/"deduped"/"error"`; the caller surfaces `success: False`
  on error.
- B5. "No shipped drain" finding: in the PUBLIC repo checkout the drain isn't
  bundled, but `live-config` (the fork's deploy target) ships it — `memory-gc`
  cron drains `.pending.md` and `plugins/memory-session-end` is the sibling
  `_spill` it mirrors. Decline adding a redundant in-repo drain; reply with that
  evidence rather than dismissing.

Regression shapes: cross-target not-deduped, prefix-substring not-deduped,
same-day-distinct not-collapsed, multiline flattened to one record, write-failure
surfaces `success=False`. For `exiao/hermes-agent`, obey the repo wrapper even
when doing focused checks: run `python3 tools/test_memory_spill.py` and
`scripts/run_tests.sh tests/tools/test_memory_tool.py -- -q`. The wrapper treats
pytest args after a literal `--`; `scripts/run_tests.sh tests/tools/test_memory_tool.py -q`
gets parsed by `run_tests_parallel.py` and fails with `unrecognized arguments: -q`,
which is an invocation error, not a code regression.

## Class C: MEDIA auto-append

Use when reviewing `exiao/hermes-agent` PRs around gateway MEDIA tag delivery, `send_file`, queued replies, `/background`, `/btw`, or `gateway/run.py` media extraction.

### Recurring bot-reviewer findings and durable fixes

Automated reviewers tend to catch second-order paths after the obvious foreground `send_file` bug is fixed. Treat these as real until traced; green CI is not enough.

#### 1. Mutate `result["final_response"]`, not only a local variable

Foreground `_run_agent()` appends missing media tags to a local `final_response`. Queued-follow-up drain later sends the *first* response from `result_holder[0]["final_response"]`. If the helper only returns a local string, `/queue` turns that call `send_file` and answer `Sent.` still deliver text without the attachment.

Pattern:

```python
def _append_missing_auto_media_tags_to_result(result, *, history_offset=0, history_media_paths=None, history_tool_call_ids=None):
    final_response = _append_missing_auto_media_tags(
        result.get("final_response") or "",
        result.get("messages", []),
        history_offset=history_offset,
        history_media_paths=history_media_paths,
        history_tool_call_ids=history_tool_call_ids,
    )
    result["final_response"] = final_response
    return final_response
```

Then use it anywhere later code may read the result dict, especially foreground `_run_agent()` before queued-drain logic.

#### 2. Apply auto-append to background task paths too

`_run_background_task()` (`gateway/run_background.py`) and similar side-task paths can call tools but extract media only from `final_response`. Check whether the path under review calls the auto-append helper; at the time of writing `run_background.py` did not. If the background agent calls `send_file` and replies `Sent.`, the `MEDIA:` tag lives only in `result["messages"]`. Route background results through the same auto-append helper before `adapter.extract_media()`.

Regression shape: fake an `AIAgent.run_conversation()` result with `final_response="Sent."` and a `send_file` tool result `MEDIA:<tmp file>`; assert the stub adapter receives `send_document(<tmp file>)`.

#### 3. Compression fallback needs tool-call identity, not path-only history dedupe

When mid-run compression shrinks the returned `messages` below `history_offset`, the gateway scans all messages and uses `history_media_paths` to avoid replaying old attachments. Path-only dedupe suppresses a legitimate current-turn resend of the same file path.

Fix pattern:

- Collect `history_tool_call_ids` before the run from assistant `tool_calls` in `agent_history`.
- On fallback scan-all, suppress a media path only if the tool result's `tool_call_id` belongs to historical IDs *and* its normalized path is in historical media paths.
- If the tool result has a new/current call ID, allow delivery even when the same path appeared historically.

Regression shape: call `_collect_auto_append_media_tags(messages, history_offset=large, history_media_paths={"/tmp/report.md"}, history_tool_call_ids={"old"})` where `messages` contains a current `send_file` call id `new` returning `/tmp/report.md`; expect `MEDIA:/tmp/report.md`.

#### 4. Deduplicate MEDIA echoes with normalized path keys

On Windows, `send_file` can return `C:\\Users\\me\\report.md` while the final reply echoes `MEDIA:C:/Users/me/report.md`. Both are equivalent and accepted by the extractor, but raw string comparison appends a duplicate tag. Normalize drive-letter paths with `ntpath.normcase(ntpath.normpath(path))` before comparing. Keep POSIX semantics for non-drive paths via `os.path.normcase(os.path.normpath(path))`.

Regression shape: final response `Already sent MEDIA:C:/Users/me/report.md` plus tool result `MEDIA:C:\\Users\\me\\report.md` should remain unchanged.

### Verification checklist

- Prove RED for each new regression before/while fixing; the failure modes are easy to miss with only green CI.
- Run targeted media tests:
  - `scripts/run_tests.sh tests/gateway/test_media_extraction.py tests/gateway/test_run_tool_media_re.py -- -q`
  - Include `tests/gateway/test_duplicate_reply_suppression.py` when touching queued-drain delivery.
- `python3 -m py_compile gateway/run.py`
- `git diff --check`
- If repo-wide `ruff check gateway/run.py` fails on pre-existing PLW1514 in unrelated lines, report it as pre-existing and run ruff on touched tests / rely on CI for unchanged file-wide lint.

### Thread handling

After pushing, reply and resolve each bot thread with the fixing commit and specific test evidence. If tool-call budget/time ends with dirty local fixes, fail closed: report worktree, modified files, tests run, and explicitly state not committed/pushed/resolved/re-polled.

## Shared mechanics

- These PRs target `live-config`; each commit body cites a patch note in
  `~/.hermes/plans/hermes-patches/*.md` (see `UPDATE_HERMES_WORKFLOW.md`).
- macOS `nix (macos-latest)` legs are slow on a cold cache. UNSTABLE with only that
  leg in progress and every other check green is not a failure.
- When a test harness duplicates a constant from the code under test (for example
  the code-bearing tool set), update both, or the harness passes while the code is broken.
- Bots re-post already-resolved findings against the new head after a fix push.
  Check the GraphQL thread state and the live code before acting.
