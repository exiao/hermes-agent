"""Fork-only dangerous-command policy (exiao/hermes-agent ``live-config``).

Layered into :func:`approval.detection.patterns._iter_dangerous_descriptions`; upstream's tables stay
untouched so syncs merge cleanly. Three rules:

- Protected refs: a plain ``git push`` to main/master and destructive ``gh`` subcommands prompt
  ("Never push/merge to main. Eric merges.").
- Force-push carve-out: a force-WITH-LEASE push to one explicit, ordinary, non-protected branch is
  auto-allowed (mirrors the shell git-guard ``~/.local/bin/git``); a bare force, a ``+refspec``,
  broadcast/delete/tag pushes and any push to main/master/live-config keep prompting.
- Self-termination precision: upstream's three self-kill rules match a ``hermes``/``gateway`` word
  anywhere after ``pkill``/``kill``; these replacements scope the match to the kill clause, strip
  redirect targets, treat quoted ``;&|`` as data and collapse ``h[e]rmes`` regex obfuscation.
"""
import re
import shlex
from typing import Optional

from approval.detection.git_options import _GIT_PUSH

# --- Self-termination -----------------------------------------------------------------------------------------------

# Upstream descriptions this module REPLACES (the stricter patterns below reuse the same keys, so
# stored approvals keep working).
SELF_TERM_DESCRIPTIONS = frozenset({
    "kill hermes/gateway process (self-termination)",
    "kill process via pgrep/pidof expansion (self-termination)",
    "kill process via backtick pgrep/pidof expansion (self-termination)",
})

# No leading `\s*`: it would rescan a long blank run from every offset (quadratic; #7485 shape).
_REDIRECT_TOKEN_RE = re.compile(
    r'\d*(?:'
    # fd-dup (`2>&1`, `>&2`, `2>&-`): stripped wholesale so the `&` is not read as a clause separator.
    r'[<>]&\d*-?'
    # redirect-to-target (`> /tmp/gateway.log`, `2>>x`, `&>x`): operator + path.
    r'|(?:&>>?|>>?|<)\s*[^\s;&|<>]+'
    r')'
)
# `pgrep -f` takes a regex, so `h[e]rmes` still matches hermes: collapse positive single-char classes.
_SINGLE_CHAR_CLASS_RE = re.compile(r'\[([^\]^])\]')

_SELF_PROC_TOKEN = (
    r'(?:(?<![\w-])hermes(?:-[\w.-]*)?(?![\w])|'
    r'(?<![\w-])hermes_cli(?:[\w.]*)?|(?<![\w-])gateway(?![\w-])|cli\.py)')
STRICT_SELF_TERM_PATTERNS = (
    (re.compile(r'\b(?:pkill|killall)\b[^;&|]*' + _SELF_PROC_TOKEN, re.IGNORECASE | re.DOTALL),
     "kill hermes/gateway process (self-termination)"),
    (re.compile(r'\bkill\b[^;&|]*\$\(\s*(?:pgrep|pidof)\b[^)]*' + _SELF_PROC_TOKEN, re.IGNORECASE | re.DOTALL),
     "kill process via pgrep/pidof expansion (self-termination)"),
    (re.compile(r'\bkill\b[^;&|]*`\s*(?:pgrep|pidof)\b[^`]*' + _SELF_PROC_TOKEN, re.IGNORECASE | re.DOTALL),
     "kill process via backtick pgrep/pidof expansion (self-termination)"),
)


# Output-redirect targets only (`> /var/log/hermes-gateway.log`, `2>>x`, `&>x`, `>|x`); input redirects and
# heredoc markers stay, so a lifecycle scan of the result still sees `<<EOF` bodies and scripts.
_OUTPUT_REDIRECT_TARGET_RE = re.compile(r'\d*(?:&>>?|>>?|>\|)\s*(?!&)[^\s;&|<>]+')


def strip_output_redirect_targets(command: str) -> str:
    """*command* without output-redirect targets: a log path is a file, never a process or verb."""
    return _OUTPUT_REDIRECT_TARGET_RE.sub(' ', command)


def build_self_term_scan_view(command_lower: str) -> str:
    """The view used ONLY for self-termination matching: redirects stripped (a `> /tmp/gateway.log`
    target is not a kill target, but a real target after a leading redirect is still reached),
    quoted `;&|` neutralized (`pkill -f "api|hermes"` is one argument), `[x]` collapsed to `x`."""
    view = _REDIRECT_TOKEN_RE.sub(' ', command_lower)
    view = re.sub(r'"[^"]*"|\'[^\']*\'',
                  lambda m: m.group(0).translate({ord(';'): ' ', ord('&'): ' ', ord('|'): ' '}), view)
    return _SINGLE_CHAR_CLASS_RE.sub(r'\1', view)


# --- Protected refs / gh ----------------------------------------------------------------------------------------------

PUSH_TO_DEFAULT_BRANCH_DESCRIPTION = "git push to main/master (bypasses PR review)"
PROTECTED_PUSH_PATTERNS = tuple((re.compile(p, re.IGNORECASE | re.DOTALL), d) for p, d in (
    # _GIT_PUSH reads past git's global options (`git -C <dir> --no-pager push origin main`).
    (_GIT_PUSH + r'\s+\S+\s+\S*[/:+\s](?:main|master)(?:\s|$|[\'"`])', PUSH_TO_DEFAULT_BRANCH_DESCRIPTION),
    (_GIT_PUSH + r'\s+\S+\s+(?:main|master)(?:\s|$|[\'"`])', PUSH_TO_DEFAULT_BRANCH_DESCRIPTION),
    (r'\bgh\s+pr\s+merge\b', "gh pr merge (bypasses PR review — Eric merges)"),
    (r'\bgh\s+(?:release|repo|workflow)\s+delete\b', "gh delete destructive resource"),
    (r'\bgh\s+repo\s+archive\b', "gh repo archive (near-permanent change)"),
    (r'\bgh\s+api\b.*(?:-X|--method)\s+DELETE\b', "gh api raw DELETE call"),
))

# --- Force-with-lease carve-out ---------------------------------------------------------------------------------------

FORCE_PUSH_DESCRIPTIONS = frozenset({
    "git force push (rewrites remote history)",
    "git force push short flag (rewrites remote history)",
    "git force-with-lease push (rewrites remote history)",
})
# A bare --force (not the lease form, which contains `--force` as a prefix).
_BARE_FORCE_FLAG_RE = re.compile(r'--force(?![\w-])')
# -f or a packed bundle containing f; digits count (`-4f` = IPv4 + bare force).
_SHORT_FORCE_FLAG_RE = re.compile(r'(?<![\w-])-[a-z0-9]*f[a-z0-9]*(?![\w-])')
# The lease flag; `(?![\w-])` keeps `--force-with-lease-foo` from reading as the lease.
FORCE_WITH_LEASE_RE = re.compile(r'--force-with-lease(?:=\S*)?(?![\w-])')
_DEFAULT_BRANCH_PUSH_RE = re.compile(r'(?:^|[/:+\s])(?:main|master)(?:\s|$|[\'"`])')
# Long-lived branches the live gateway/deploy tracks: never carved out (same posture as main/master).
PROTECTED_BRANCHES = frozenset({"main", "master", "live-config"})
# Push flags whose space-separated value must be dropped with them (boolean flags must NOT be here).
_VALUE_FLAGS = frozenset({"-o", "--push-option", "--repo", "--receive-pack", "--exec", "--recurse-submodules"})
_VALID_BRANCH_NAME_RE = re.compile(r'^[\w./-]+$')


def _refspec_destination(refspec: str) -> Optional[str]:
    """Lowercased branch name a refspec writes to, or None unless it is one ordinary refs/heads
    branch: rejects wildcards, HEAD, `:`, `src:` / `:dst` deletes, non-branch refs, and unqualified
    colon destinations (Git may resolve `HEAD:v1` to an existing remote tag)."""
    rs = refspec.strip().strip('\'"`')
    if not rs or '*' in rs:
        return None
    colon_form = ':' in rs
    if colon_form:
        src, dst = rs.split(':', 1)
        if not src.strip('\'"`'):
            return None
    else:
        dst = rs
    dst = dst.strip('\'"`')
    if not dst or dst == 'head':
        return None
    if colon_form and not dst.startswith('refs/heads/'):
        return None
    if dst.startswith('refs/'):
        if not dst.startswith('refs/heads/'):
            return None
        dst = dst[len('refs/heads/'):]
    if not dst or not _VALID_BRANCH_NAME_RE.match(dst):
        return None
    return dst


def is_safe_lease_push_to_feature_branch(command_lower: str) -> bool:
    """True iff *command_lower* is a force-WITH-LEASE ``git push`` to explicit, ordinary,
    non-protected branch refspecs, with no bare force, ``+refspec``, ``--all/--mirror/--tags``,
    delete, ``tag <name>`` shorthand or omitted refspec. Anything else keeps prompting."""
    if not re.search(r'\bgit\s+push\b', command_lower):
        return False
    if not FORCE_WITH_LEASE_RE.search(command_lower):
        return False
    without_lease = FORCE_WITH_LEASE_RE.sub(' ', command_lower)
    if _BARE_FORCE_FLAG_RE.search(without_lease) or _SHORT_FORCE_FLAG_RE.search(without_lease):
        return False
    if re.search(r'(?<![\w-])--(?:all|mirror|tags)(?![\w-])', without_lease):
        return False
    if re.search(r'(?<![\w-])(?:--delete|-[a-z0-9]*d[a-z0-9]*)(?![\w-])', without_lease):
        return False
    args = re.sub(r'^.*?\bgit\s+push\b', ' ', without_lease)
    try:
        tokens = shlex.split(args)
    except ValueError:
        return False
    pruned: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok in _VALUE_FLAGS:
            skip_next = True
            continue
        pruned.append(tok)
    # `--` is git's option terminator, not a refspec (`git push origin --` omits the refspec).
    tokens = [t for t in pruned if t != '--' and not re.match(r'--?[a-z0-9]', t)]
    if len(tokens) < 2:  # remote + at least one explicit refspec
        return False
    refspecs = tokens[1:]
    if any(rs == 'tag' and i + 1 < len(refspecs) for i, rs in enumerate(refspecs)):
        return False
    if any(rs.startswith('+') or ':+' in rs for rs in refspecs):
        return False
    for rs in refspecs:
        dst = _refspec_destination(rs)
        if dst is None or dst in PROTECTED_BRANCHES:
            return False
    return not _DEFAULT_BRANCH_PUSH_RE.search(' '.join(refspecs))
