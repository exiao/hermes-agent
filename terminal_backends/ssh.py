
"""SSH remote execution environment with ControlMaster connection persistence."""

import contextlib
import hashlib
import json
import logging
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from hermes_constants import hermes_home_key, socket_safe_tmpdir
from terminal_backends.environment import BaseEnvironment, EnvironmentConnectionError
from terminal_backends.environment_output import _popen_bash
from terminal_backends.file_sync import (
    FileSyncManager, iter_sync_files, quoted_mkdir_command, quoted_rm_command, unique_parent_dirs)
from terminal_backends.remote_common import (
    bash_argv, client_env_with, load_hermes_env_vars, prepend_unset, resolve_passthrough_env, run_capture)
from utils.spill_safety import ensure_owned_private_dir

logger = logging.getLogger(__name__)

_TAR_CONCURRENT_CHANGE_WARNINGS = (
    "file changed as we read it", "file removed before we read it")
_TAR_SUMMARY_SUFFIXES = (
    "exiting with failure status due to previous errors", "error exit delayed from previous errors.")
_BULK_UPLOAD_MIN_TIMEOUT = 120
_BULK_UPLOAD_MAX_TIMEOUT = 1800
_BULK_UPLOAD_BYTES_PER_SEC = 2_000_000
_SYNC_BACK_EXCLUDE_DIRS = ("venvs",)
# The manifest is controller-side bookkeeping that this environment WRITES to the
# remote; pulling it back is never wanted. It has no pushed hash, so
# _infer_host_path() would map it by remote-root prefix and drop a
# ".sync-manifest.json" into $HERMES_HOME on every cleanup — creating an internal
# artifact on the controller, or overwriting a user file of that name. The
# mktemp siblings (.sync-manifest.XXXXXX) are excluded for the same reason.
_SYNC_BACK_EXCLUDE_GLOBS = (".sync-manifest.json", ".sync-manifest.*", "*.sock")


def _tar_stderr_is_only_concurrent_change(stderr: str) -> bool:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return False
    return all(
        line.lower().endswith(_TAR_SUMMARY_SUFFIXES)
        or any(warning in line.lower() for warning in _TAR_CONCURRENT_CHANGE_WARNINGS)
        for line in lines)


def _bulk_upload_timeout(files: list[tuple[str, str]]) -> int:
    total = 0
    for host_path, _ in files:
        try:
            total += os.path.getsize(host_path)
        except OSError:
            pass
    return min(int(total / _BULK_UPLOAD_BYTES_PER_SEC) + _BULK_UPLOAD_MIN_TIMEOUT,
               _BULK_UPLOAD_MAX_TIMEOUT)

# Windows OpenSSH has no Unix-socket ControlMaster: ControlPath/ControlMaster options
# fail the connection outright ('getsockname failed: Not a socket'). Skip multiplexing there.
# Skip multiplexing there; each command pays a fresh connection but the backend works. See #73927.
_SSH_MULTIPLEX = os.name != "nt"


def _ensure_ssh_available() -> None:
    """Fail fast with a clear error when the SSH client is unavailable."""
    for tool in ("ssh", "scp"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool.upper()} is not installed or not in PATH. "
                               "Install OpenSSH client: apt install openssh-client")


def _sync_error(reason: str, subject: str, what: str = "the SSH connection") -> EnvironmentConnectionError:
    return EnvironmentConnectionError(
        reason, retry_hint=f"{subject} failed — verify {what} is healthy, then retry.")


# A control dir must leave room for ``/<16 hex>.sock`` plus the 17-byte suffix OpenSSH appends to
# its temporary ControlMaster listener, inside macOS's 103 usable ``sun_path`` bytes (Linux: 107).
_CONTROL_DIR_MAX_BYTES = 103 - len("/0123456789abcdef.sock") - 17
_SHORT_TMP_ROOT = "/tmp"  # no-tmp: ok — AF_UNIX sun_path budget; every dir under it is ownership-checked


def _is_private_runtime_dir(path: str) -> bool:
    """``$XDG_RUNTIME_DIR`` as the spec promises it (a real dir we own, no group/other access), the same
    test the gateway's control socket applies: an inherited or mis-set value naming a shared dir must
    not host a ``hermes-ssh`` leaf another user could create first."""
    try:
        # Path drops trailing / and /. before lstat (which would otherwise follow a symlink),
        # while retaining .. components so lstat checks the actual traversed directory.
        st = Path(path).lstat()
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077  # windows-footgun: ok — POSIX only (_SSH_MULTIPLEX)


def _open_control_dir() -> tuple[Path, bool]:
    """Per-user ControlMaster socket dir that fits ``sun_path`` (#133436) and is proven ours (#80284).

    Candidates, best first: ``$XDG_RUNTIME_DIR`` (per-user 0700), then a per-uid name under the
    socket-safe temp root and under ``/tmp`` (a deep profile scratch TMPDIR does not fit). Those
    names are predictable and the roots may be shared, so a candidate that is not a real directory
    we own (pre-created by another user, or a planted symlink) is refused rather than adopted;
    when every one is squatted, a fresh ``mkdtemp`` dir keeps the backend up. The flag is True
    only for that fallback: it belongs to this instance alone and goes when the instance does."""
    if not _SSH_MULTIPLEX:  # no Unix-socket ControlMaster; %TEMP% is per-user
        return Path(ensure_owned_private_dir(Path(tempfile.gettempdir()) / "hermes-ssh")), False
    per_user = f"hermes-ssh-{os.getuid()}"  # windows-footgun: ok — POSIX only (_SSH_MULTIPLEX)
    roots = list(dict.fromkeys(r for r in (socket_safe_tmpdir(), _SHORT_TMP_ROOT) if os.path.isdir(r)))
    candidates = [Path(root) / per_user for root in roots]
    xdg = os.environ.get("XDG_RUNTIME_DIR", "")
    if os.path.isabs(xdg) and _is_private_runtime_dir(xdg):
        candidates.insert(0, Path(xdg) / "hermes-ssh")
    for candidate in candidates:
        if len(os.fsencode(candidate)) > _CONTROL_DIR_MAX_BYTES:
            continue
        try:
            return Path(ensure_owned_private_dir(candidate)), False
        except OSError as exc:
            logger.warning("SSH: not using control-socket dir %s: %s", candidate, exc)
    return Path(tempfile.mkdtemp(prefix="hssh-", dir=min(roots, key=len))), True


class SSHEnvironment(BaseEnvironment):
    """Run commands on a remote machine over SSH.

    Spawn-per-call: every execute() spawns a fresh ``ssh ... bash -c`` process.
    Session snapshot preserves exported env vars across calls (unless
    ``persistent=False``); CWD persists via in-band
    stdout markers. Uses SSH ControlMaster for connection reuse.
    """

    # Passthrough values are re-forwarded on every command (see _run_bash), so like docker/local
    # they stay out of the remote snapshot under multiplex.
    _profile_scoped_passthrough = True
    _passwordless_sudo_probe_supported = True
    # cleanup() only closes the ControlMaster sockets: a nohup'd background job keeps running on
    # the host and the next execute() reconnects, so its poller still collects the real exit.
    cleanup_stops_processes = False

    def _additional_profile_scoped_passthrough_names(self) -> tuple[str, ...]:
        """Keep HERMES_HOME out of the session snapshot.

        ``_run_bash`` exports the profile-scoped value ahead of every command,
        but the snapshot is sourced FIRST by ``_wrap_command``. A remote login
        profile that exports its own ``HERMES_HOME`` (or an earlier command
        that persisted one) would otherwise be captured once and then win on
        every later command, pointing the agent at the unscoped shared tree
        while files sync under the scoped root — silently defeating this
        environment's profile isolation. Excluding the name means the snapshot
        never carries it and the per-command export is always the live value.
        """
        return ("HERMES_HOME",)

    def __init__(self, host: str, user: str, cwd: str = "~",
                 timeout: int = 60, port: int = 22, key_path: str = "",
                 probe_only: bool = False, sync_files: bool = True, persistent: bool = True):
        from terminal_backends.config import coerce_ssh_remote_cwd

        # cwd may be a raw terminal.cwd naming a directory on the machine running Hermes; coercion is
        # idempotent, so callers that already coerced are unaffected.
        super().__init__(cwd=coerce_ssh_remote_cwd(cwd, "ssh"), timeout=timeout, persist_env=persistent)
        self.host, self.user, self.port, self.key_path = host, user, port, key_path
        self.control_dir, self._owns_control_dir = _open_control_dir()
        # Short, deterministic socket name: the path must stay under macOS's 104-byte sun_path
        # limit (raw user@host:port + SSH's 16-byte suffix under a deep $TMPDIR exceeds it), and
        # stability across reconnects keeps ControlMaster reuse working. A probe gets its own
        # per-instance socket so its cleanup() can never close the agent's shared master.
        socket_key = f"{user}@{host}:{port}"
        if probe_only:
            socket_key = f"{socket_key}:probe:{self._session_id}"
        _socket_id = hashlib.sha256(socket_key.encode()).hexdigest()[:16]
        self.control_socket = self.control_dir / f"{_socket_id}.sock"
        self._sync_manager = None  # cleanup() reads it; set before anything below can raise
        try:
            _ensure_ssh_available()
            self._establish_connection()
        except BaseException:
            if self._owns_control_dir:  # no instance survives to clean up this private fallback
                shutil.rmtree(self.control_dir, ignore_errors=True)
            raise
        if probe_only:
            return
        self._remote_home_detected = False
        self._remote_home = self._detect_remote_home()
        # Profile-scoped remote root + persisted manifest: the PR's whole
        # point. Base still syncs every profile into one shared
        # "<home>/.hermes", which is what lets two profiles overwrite each
        # other's trees and forces a full re-upload after eviction.
        manifest_scope = hashlib.sha256(
            hermes_home_key().encode()
        ).hexdigest()
        self._remote_hermes_home = f"{self._remote_home}/.hermes/profiles/{manifest_scope}"
        self._sync_manifest_path = f"{self._remote_hermes_home}/.sync-manifest.json"
        self._sync_manifest_key = (
            f"{hermes_home_key()}|{self.user}@{self.host}:{self.port}|"
            f"{self._remote_hermes_home}"
        )

        if sync_files:
            self._ensure_remote_dirs()
            self._sync_manager = FileSyncManager(
                get_files_fn=lambda: iter_sync_files(self._remote_hermes_home),
                upload_fn=self._scp_upload,
                delete_fn=self._ssh_delete,
                bulk_upload_fn=self._ssh_bulk_upload,
                bulk_download_fn=self._ssh_bulk_download,
                manifest_load_fn=self._load_sync_manifest,
                manifest_save_fn=self._save_sync_manifest,
            )
            self._sync_manager.sync(force=True)
        self.init_session()

    def _control_socket_for(self, send_env: tuple[str, ...]) -> Path:
        """One ControlMaster per SendEnv name-set, beside the plain target socket: a mux master only
        relays the env names it was itself started with and silently drops the rest, so a passthrough
        command must ride a master that knows its names. scp/sync/probes keep the plain socket."""
        plain = Path(self.control_socket)
        if not send_env:
            return plain
        # <target-id[:8]><names-hash[:8]>.sock: same length as the plain socket (macOS's 104-byte
        # sun_path cap) and prefix-globbable so cleanup() finds every sibling without extra state.
        digest = hashlib.sha256(" ".join(send_env).encode()).hexdigest()[:8]
        return plain.with_name(f"{plain.stem[:8]}{digest}.sock")

    def _control_sockets(self) -> list[Path]:
        """The plain socket plus every SendEnv-set sibling (shared 8-char target prefix)."""
        plain = Path(self.control_socket)
        siblings = sorted(plain.parent.glob(f"{plain.stem[:8]}*.sock")) if plain.parent.is_dir() else []
        return [plain, *(s for s in siblings if s != plain)]

    def _target_flags(self, port_flag: str) -> list:
        """Port/key flags shared by ssh (``-p``) and scp (``-P``)."""
        flags = [port_flag, str(self.port)] if self.port != 22 else []
        return flags + (["-i", self.key_path] if self.key_path else [])

    def _build_ssh_command(self, extra_args: list | None = None, send_env: Iterable[str] = ()) -> list:
        send_env = tuple(sorted(send_env))
        cmd = ["ssh"]
        if _SSH_MULTIPLEX:
            cmd.extend(["-o", f"ControlPath={self._control_socket_for(send_env)}",
                        "-o", "ControlMaster=auto", "-o", "ControlPersist=300"])
        cmd.extend(["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10"])
        # Names only; values ride the ssh client's own environment (never the remote command text).
        cmd.extend(arg for name in send_env for arg in ("-o", f"SendEnv={name}"))
        cmd.extend(self._target_flags("-p"))
        cmd.extend(extra_args or [])
        cmd.append(f"{self.user}@{self.host}")
        return cmd

    def _run_ssh(self, remote_cmd: str, timeout: float) -> subprocess.CompletedProcess:
        """Run one remote shell command over the multiplexed connection, capturing output."""
        return run_capture(self._build_ssh_command() + [remote_cmd], timeout=timeout)

    def _run_ssh_checked(self, remote_cmd: str, timeout: float, reason: str, subject: str) -> None:
        result = self._run_ssh(remote_cmd, timeout=timeout)
        if result.returncode != 0:
            raise _sync_error(f"{reason}: {result.stderr.strip()}", subject)

    def _establish_connection(self):
        try:
            result = self._run_ssh("echo 'SSH connection established'", timeout=15)
        except subprocess.TimeoutExpired:
            raise EnvironmentConnectionError(
                f"SSH connection to {self.user}@{self.host} timed out",
                retry_hint=(f"Check that {self.host} is up and reachable on port {self.port} "
                            "and that sshd is running, then retry."))
        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip()
            raise EnvironmentConnectionError(
                f"SSH connection failed: {error_msg}",
                retry_hint=(f"Check that {self.host} is up, sshd is running on port {self.port}, and "
                            f"{self.user} can log in with the configured key, then retry — "
                            "the connection is re-established automatically."))

    def _detect_remote_home(self) -> str:
        """Detect the remote user's home directory."""
        with contextlib.suppress(Exception):
            result = self._run_ssh("echo $HOME", timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                logger.debug("SSH: remote home = %s", result.stdout.strip())
                self._remote_home_detected = True
                return result.stdout.strip()
        return "/root" if self.user == "root" else f"/home/{self.user}"

    def _load_sync_manifest(self) -> tuple[dict[str, tuple[int, int, int, int]], dict[str, str]] | None:
        path = shlex.quote(self._sync_manifest_path)
        cmd = self._build_ssh_command()
        cmd.append(f"if test -f {path}; then cat {path}; else exit 3; fi")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=10,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 3:
            return None
        if result.returncode != 0:
            raise RuntimeError(
                f"remote sync manifest read failed: {result.stderr.strip()}"
            )
        try:
            payload = json.loads(result.stdout)
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("version") != 2 or payload.get("key") != self._sync_manifest_key:
            return None
        files = payload.get("files")
        if not isinstance(files, dict):
            return None

        parsed: dict[str, tuple[int, int, int, int]] = {}
        for remote_path, file_key in files.items():
            if not isinstance(remote_path, str) or not isinstance(file_key, list):
                return None
            if len(file_key) != 4:
                return None
            try:
                key = tuple(int(part) for part in file_key)
            except (TypeError, ValueError, OverflowError):
                return None
            parsed[remote_path] = key
        raw_hashes = payload.get("hashes", {})
        if not isinstance(raw_hashes, dict):
            raw_hashes = {}
        hashes = {
            remote_path: digest
            for remote_path, digest in raw_hashes.items()
            if isinstance(remote_path, str)
            and isinstance(digest, str)
            and len(digest) == 64
        }
        return parsed, hashes

    def _save_sync_manifest(
        self,
        files: dict[str, tuple[int, int, int, int]],
        hashes: dict[str, str],
    ) -> None:
        payload = json.dumps(
            {
                "version": 2,
                "key": self._sync_manifest_key,
                "files": {remote_path: list(key) for remote_path, key in files.items()},
                "hashes": hashes,
            },
            sort_keys=True,
        )
        manifest_path = shlex.quote(self._sync_manifest_path)
        manifest_dir = shlex.quote(self._sync_manifest_path.rsplit("/", 1)[0])
        cmd = self._build_ssh_command()
        cmd.append(
            f"tmp=$(mktemp {manifest_dir}/.sync-manifest.XXXXXX) "
            f"&& cat > \"$tmp\" && chmod 600 \"$tmp\" && mv \"$tmp\" {manifest_path}"
        )
        result = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"remote sync manifest write failed: {result.stderr.strip()}"
            )

    def _ensure_remote_dirs(self) -> None:
        """Create the profile-scoped ~/.hermes tree on remote in one SSH call.

        Also points ``~/.hermes/skills`` at this profile's ``skills/``. Skills
        advertise literal ``~/.hermes/skills/<name>/scripts/...`` commands in
        their SKILL.md (48 of them on this install), and the shell expands that
        tilde itself — exporting HERMES_HOME does not redirect it. Without the
        link every such command reaches the unscoped shared path, which after
        this PR holds a stale copy or nothing at all.

        The link is only created when nothing already occupies that path, so a
        real shared ``skills/`` directory from an older layout is never
        replaced. ``ln -sfn`` alone would silently retarget a live directory
        symlink, so the existence test is the guard, not a nicety.
        """
        base = self._remote_hermes_home
        self._run_ssh(quoted_mkdir_command([base, f"{base}/skills", f"{base}/credentials", f"{base}/cache"]),
                      timeout=10)
        legacy_skills = f"{self._remote_home}/.hermes/skills"
        scoped_skills = f"{base}/skills"
        # `[ -e ]` is false for a dangling symlink, so a link left by a previous
        # profile is replaced; a real directory or live link is left alone.
        self._run_ssh(
            f"if [ ! -e {shlex.quote(legacy_skills)} ]; then "
            f"rm -f {shlex.quote(legacy_skills)} 2>/dev/null; "
            f"ln -s {shlex.quote(scoped_skills)} {shlex.quote(legacy_skills)} 2>/dev/null; "
            f"fi",
            timeout=10,
        )

    # _get_sync_files provided via iter_sync_files in FileSyncManager init

    def _scp_upload(self, host_path: str, remote_path: str) -> None:
        """Upload a single file via scp over ControlMaster."""
        self._run_ssh(f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}", timeout=10)
        scp_cmd = ["scp"] + (["-o", f"ControlPath={self.control_socket}"] if _SSH_MULTIPLEX else [])
        scp_cmd += self._target_flags("-P") + [host_path, f"{self.user}@{self.host}:{remote_path}"]
        result = run_capture(scp_cmd, timeout=30)
        if result.returncode != 0:
            raise _sync_error(f"scp failed: {result.stderr.strip()}", f"File sync to {self.user}@{self.host}")

    def _ssh_bulk_upload(self, files: list[tuple[str, str]]) -> None:
        """Upload many files in one tar-over-SSH stream; tar creates nested directories."""
        if not files:
            return

        base = self._remote_hermes_home
        self._run_ssh_checked(
            quoted_mkdir_command([base]), 30, "remote mkdir failed",
            f"Remote directory setup on {self.host}")

        # Symlink staging avoids fragile GNU tar --transform rules. On Windows
        # without Developer Mode symlink creation raises OSError winerror 1314;
        # only that case falls back to a plain copy, other OSErrors re-raise.
        with tempfile.TemporaryDirectory(prefix="hermes-ssh-bulk-") as staging:
            for host_path, remote_path in files:
                try:
                    rel_remote = os.path.relpath(remote_path, base)
                except ValueError as exc:
                    raise RuntimeError(f"remote path {remote_path!r} is not under sync base {base!r}") from exc
                if rel_remote == "." or rel_remote.startswith("../"):
                    raise RuntimeError(f"remote path {remote_path!r} escapes sync base {base!r}")
                staged = os.path.join(staging, rel_remote)
                os.makedirs(os.path.dirname(staged), exist_ok=True)
                try:
                    os.symlink(os.path.abspath(host_path), staged)
                except OSError as e:
                    if getattr(e, "winerror", None) != 1314:
                        raise
                    shutil.copy2(host_path, staged)

            # --no-overwrite-dir keeps tar from stamping the staging dir's mode onto
            # existing dirs (e.g. /home/<user>); a umask-002 0775 home breaks sshd StrictModes.
            ssh_cmd = self._build_ssh_command() + [
                f"tar xf - --no-overwrite-dir -C {shlex.quote(base)}"]
            # Fork: COPYFILE_DISABLE stops macOS tar from seeding AppleDouble ``._*`` stubs remotely.
            # The local tar is the user's own binary, so it keeps the unscrubbed env (legacy behavior).
            from terminal_backends.local import build_subprocess_env
            tar_env = build_subprocess_env(scrub_secrets=False, inherit_profile_home=False,
                                           extra={"COPYFILE_DISABLE": "1"})
            tar_proc = subprocess.Popen(
                ["tar", "-chf", "-", "-C", staging, "."],
                env=tar_env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                ssh_proc = subprocess.Popen(ssh_cmd, stdin=tar_proc.stdout,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except Exception:
                tar_proc.kill()
                tar_proc.wait()
                raise
            tar_proc.stdout.close()  # let tar_proc receive SIGPIPE if ssh_proc exits early
            try:
                _, ssh_stderr = ssh_proc.communicate(timeout=_bulk_upload_timeout(files))
                # communicate() (not wait()) drains stderr so tar can't deadlock on >PIPE_BUF errors.
                if tar_proc.poll() is None:
                    _, tar_stderr_raw = tar_proc.communicate(timeout=10)
                else:
                    tar_stderr_raw = tar_proc.stderr.read() if tar_proc.stderr else b""
            except subprocess.TimeoutExpired:
                for proc in (tar_proc, ssh_proc):
                    proc.kill()
                for proc in (tar_proc, ssh_proc):
                    proc.wait()  # kill both first, then reap: never wait on one while the other blocks
                raise EnvironmentConnectionError(
                    "SSH bulk upload timed out",
                    retry_hint=f"Bulk file sync to {self.host} timed out — check the connection and retry.")
            if tar_proc.returncode != 0:
                raise RuntimeError(f"tar create failed (rc={tar_proc.returncode}): "
                                   f"{tar_stderr_raw.decode(errors='replace').strip()}")
            if ssh_proc.returncode != 0:
                raise _sync_error(f"tar extract over SSH failed (rc={ssh_proc.returncode}): "
                                  f"{ssh_stderr.decode(errors='replace').strip()}",
                                  f"File sync over SSH to {self.host}", what="the connection")
        logger.debug("SSH: bulk-uploaded %d file(s) via tar pipe", len(files))

    def _ssh_bulk_download(self, dest: Path) -> None:
        """Download remote .hermes/ as a tar archive."""
        # Tar from / with the full path so archive entries keep absolute paths
        # (home/user/.hermes/skills/f.py), matching _pushed_hashes keys.
        # Profile-scoped base (this PR) so sync-back only pulls THIS profile's
        # tree instead of every profile sharing one remote directory.
        rel_base = self._remote_hermes_home.lstrip("/")
        # The remote tree is live: a running agent writes cache and log files
        # while tar reads them, which tar reports as "file changed as we read
        # it" and exits 1. That is a warning about a file we will pick up on
        # the next sync, not a transfer failure. --warning= is GNU-only and the
        # remote may run BSD/libarchive tar, so tolerate the exit code below
        # instead of passing a flag that would make every download fail there.
        # Never pull back remote-only build artifacts. `venvs/` is created ON
        # the remote by tooling and is never uploaded (the push side sends an
        # explicit file list), so every byte of it is one-way junk that the
        # diff below discards anyway. Measured on the Hetzner QA box: it is
        # 204 MB of the 247 MB tree and takes sync_back from 6.6s to 56s, so
        # three retries overrun the 120s shutdown watchdog and the gateway is
        # SIGKILLed mid-cleanup. It also contains an absolute symlink
        # (venvs/*/bin/python), which makes Python's tarfile extraction raise
        # "is a link to an absolute path" and fail the attempt outright.
        # Excluding it fixes both the timeout and the hard error.
        exclude_args = " ".join(
            [
                f"--exclude={shlex.quote(f'{rel_base}/{directory}')}"
                for directory in _SYNC_BACK_EXCLUDE_DIRS
            ]
            + [
                f"--exclude={shlex.quote(pattern)}"
                for pattern in _SYNC_BACK_EXCLUDE_GLOBS
            ]
        )
        ssh_cmd = self._build_ssh_command() + [
            f"tar cf - -C / {exclude_args} {shlex.quote(rel_base)}"]
        with open(dest, "wb") as f:
            result = subprocess.run(
                ssh_cmd, stdin=subprocess.DEVNULL, stdout=f,
                stderr=subprocess.PIPE, timeout=_BULK_UPLOAD_MAX_TIMEOUT, check=False)
        stderr = (result.stderr or b"").decode(errors="replace").strip()
        if result.returncode != 0:
            diagnostic_lines = [line for line in stderr.splitlines() if line.strip()]
            tolerated = (
                result.returncode == 1 and _tar_stderr_is_only_concurrent_change(stderr)
            ) or (
                result.returncode == 2 and bool(diagnostic_lines)
                and all(line.endswith(": socket ignored") for line in diagnostic_lines)
            )
            if not tolerated:
                raise _sync_error(f"SSH bulk download failed: {stderr}",
                                  f"File sync from {self.host}")

    def _ssh_delete(self, remote_paths: list[str]) -> None:
        self._run_ssh_checked(quoted_rm_command(remote_paths), 10, "remote rm failed",
                              f"Remote file cleanup on {self.host}")

    def _before_execute(self) -> None:
        if self._sync_manager is not None:
            self._sync_manager.sync()  # rate-limited internally

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        """Forward the passthrough allowlist (skill ``required_environment_variables`` +
        ``terminal.env_passthrough``) the way docker does: ``SendEnv`` carries the names, the ssh
        client's env carries the values, so secrets never enter the remote ``bash -c`` argv. The
        remote sshd must ``AcceptEnv`` them (#14091). Profile-scoped names missing from the active
        scope are unset remotely so a shared host cannot serve another profile's value.

        HERMES_HOME is exported inline (this PR) rather than sent via SendEnv: it is a path, not a
        secret, so the argv is a safe place for it, and sending it would need another AcceptEnv
        entry on every remote host. Without it the remote agent writes to the unscoped default and
        the profile isolation this PR adds is lost on the remote side."""
        values, unset_names = resolve_passthrough_env(hermes_env_loader=load_hermes_env_vars)
        cmd_string = f"export HERMES_HOME={shlex.quote(self._remote_hermes_home)}; {cmd_string}"
        cmd = self._build_ssh_command(send_env=values) + bash_argv(shlex.quote(prepend_unset(cmd_string, unset_names)), login)
        client_env = client_env_with(values)
        return _popen_bash(cmd, stdin_data, env=client_env) if client_env is not None else _popen_bash(cmd, stdin_data)

    def _finalizer_cleanup(self) -> None:
        # The fallback dir goes only after the LAST cleanup() (a poller still reconnects through a
        # cleaned-up env), and after it, not before: a weakref finalizer runs ahead of __del__ in
        # cyclic GC and at exit, and sync_back() would then connect through a deleted ControlPath.
        # This runs on the finalizer worker when __del__ hands the cleanup off.
        super()._finalizer_cleanup()
        if getattr(self, "_owns_control_dir", False):
            shutil.rmtree(self.control_dir, ignore_errors=True)

    def cleanup(self):
        self.stop_all_processes()
        if self._sync_manager:
            logger.info("SSH: syncing files from sandbox...")
            self._sync_manager.sync_back()
        for socket in self._control_sockets():
            if not socket.exists():
                continue
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                cmd = ["ssh", "-o", f"ControlPath={socket}", "-O", "exit", f"{self.user}@{self.host}"]
                subprocess.run(cmd, capture_output=True, timeout=5, stdin=subprocess.DEVNULL, check=False)
            with contextlib.suppress(OSError):
                socket.unlink()
