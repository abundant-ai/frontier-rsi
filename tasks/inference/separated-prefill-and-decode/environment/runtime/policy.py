"""Small pure-Python policy language: no model, timer, filesystem or reflection.

The trusted runtime passes only immutable primitive summaries. All decisions are
validated before they affect the model or persistent cache.

Candidate code never runs in the trusted process. ``load`` checks the source here,
then starts a separate worker process (``policy_worker.py``) that compiles and calls
it. When the caller is root, the worker runs as an unprivileged account with no
inherited file descriptors and a minimal environment. Arguments and return values
cross a pipe as plain JSON numbers and lists; lists arrive in the worker as tuples.
"""
import ast
import builtins
import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import threading
import weakref
from pathlib import Path


class CandidateError(ValueError):
    pass


_FORBIDDEN = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Try,
              ast.TryStar, ast.With, ast.AsyncWith, ast.AsyncFunctionDef,
              ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef, ast.NamedExpr,
              # Structural pattern matching reads attributes by name (MatchClass
              # keyword patterns) without an ast.Attribute node.
              ast.Match, ast.match_case, ast.MatchValue, ast.MatchSingleton,
              ast.MatchSequence, ast.MatchMapping, ast.MatchClass, ast.MatchStar,
              ast.MatchAs, ast.MatchOr)
_ATTRIBUTES = ("append", "pop", "get", "items", "keys", "values", "count", "index")
_BUILTINS = "abs all any bool enumerate float int len list dict max min range round sorted sum tuple zip set".split()
_MAX_FRAME = 1 << 20
_WORKER = Path(__file__).resolve().with_name("policy_worker.py")


def _read_source(path, source):
    if source is None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise CandidateError("candidate must be a readable regular source file") from exc
        with os.fdopen(fd, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                raise CandidateError("candidate must be a regular file of at most 64 KiB")
            encoded = handle.read(65537)
    else:
        encoded = source
    if len(encoded) > 65536:
        raise CandidateError("candidate exceeds 64 KiB")
    return encoded


def _validate(encoded, entrypoint):
    try:
        source = encoded.decode('utf-8')
    except UnicodeError as exc:
        raise CandidateError("candidate source must be UTF8") from exc
    # Parse and compile failures belong to the submitted source.
    try:
        tree = ast.parse(source)
    except Exception as exc:
        raise CandidateError("invalid candidate syntax") from exc
    if not tree.body or any(not isinstance(node, ast.FunctionDef) for node in tree.body):
        raise CandidateError("only function definitions are permitted at module scope")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN):
            raise CandidateError("unsupported syntax: " + type(node).__name__)
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise CandidateError("reflection is unavailable")
        if isinstance(node, ast.Attribute) and (not isinstance(node.ctx, ast.Load) or node.attr not in _ATTRIBUTES):
            raise CandidateError("unsupported attribute: " + node.attr)
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            args += tuple(a for a in (node.args.vararg, node.args.kwarg) if a is not None)
            if isinstance(node, ast.FunctionDef) and (node.name.startswith("__") or node.decorator_list or node.returns):
                raise CandidateError("decorators, annotations and special names are unavailable")
            if any(a.annotation for a in args):
                raise CandidateError("annotations are unavailable")
            if node.args.defaults or any(v is not None for v in node.args.kw_defaults):
                raise CandidateError("function defaults are unavailable")
    if entrypoint not in {node.name for node in tree.body}:
        raise CandidateError("missing " + entrypoint)
    return tree


def compile_local(path, entrypoint, encoded):
    """Check and execute the source in the current process. Used only by the worker."""
    tree = _validate(_read_source(path, encoded), entrypoint)
    scope = {"__builtins__": {name: getattr(builtins, name) for name in _BUILTINS}}
    try:
        code = compile(tree, str(path), "exec")
        exec(code, scope, scope)
    except Exception as exc:
        raise CandidateError("invalid candidate source") from exc
    return scope[entrypoint]


def _unprivileged_ids():
    import pwd
    for name in ("nobody", "agent"):
        try:
            entry = pwd.getpwnam(name)
        except KeyError:
            continue
        if entry.pw_uid != 0:
            return entry.pw_uid, entry.pw_gid
    return 65534, 65534


def _stop(process):
    try:
        process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


class RemotePolicy:
    """A candidate policy that runs in a separate, unprivileged worker process."""

    def __init__(self, path, entrypoint, encoded):
        self.source_sha256 = hashlib.sha256(encoded).hexdigest()
        self._source_bytes = encoded
        self._source_path = str(path)
        self._entrypoint = entrypoint
        self._lock = threading.Lock()
        options = {}
        if os.geteuid() == 0:
            uid, gid = _unprivileged_ids()
            options = {"user": uid, "group": gid, "extra_groups": []}
        # Same process group as the caller, so the deadline watchdog's group kill
        # also stops the worker.
        self._process = subprocess.Popen(
            [sys.executable, "-I", "-S", str(_WORKER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd="/", env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, close_fds=True, **options)
        weakref.finalize(self, _stop, self._process)
        self.reset()

    def _exchange(self, kind, body):
        with self._lock:
            try:
                self._process.stdin.write(kind + struct.pack("!I", len(body)) + body)
                self._process.stdin.flush()
                head = self._process.stdout.read(5)
                if len(head) != 5:
                    raise EOFError
                size = struct.unpack("!I", head[1:])[0]
                if size > _MAX_FRAME:
                    raise CandidateError("policy result exceeds 1 MiB")
                payload = self._process.stdout.read(size)
                if len(payload) != size:
                    raise EOFError
            except (OSError, EOFError, struct.error) as exc:
                raise CandidateError("policy worker stopped unexpectedly") from exc
        if head[:1] == b"E":
            raise CandidateError(payload.decode("utf-8", "replace"))
        if head[:1] != b"O":
            raise CandidateError("invalid policy worker reply")
        return payload

    def reset(self):
        """Recompile the original source in the worker: no state from earlier calls."""
        self._exchange(b"L", self._entrypoint.encode() + b"\n" + self._source_path.encode() + b"\n"
                       + self._source_bytes)
        return self

    def __call__(self, *args):
        payload = self._exchange(b"C", json.dumps(args, allow_nan=False).encode())
        try:
            return json.loads(payload)
        except ValueError as exc:
            raise CandidateError("invalid policy result") from exc


def load(path, entrypoint="plan", *, source=None):
    encoded = _read_source(path, source)
    _validate(encoded, entrypoint)
    return RemotePolicy(path, entrypoint, encoded)


def fresh(function):
    return function.reset()


MAX_POLICY_CALL_SECONDS = 0.05


def call(function, *args):
    from execution_guard import deadline
    with deadline(MAX_POLICY_CALL_SECONDS):
        try:
            return function(*args)
        except CandidateError:
            raise
        except Exception as exc:
            raise CandidateError(f"policy raised {type(exc).__name__}: {exc}") from exc
