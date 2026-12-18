"""Worker process that compiles and calls the candidate policy (see policy.py).

Frames on stdin/stdout: one kind byte, a 4-byte big-endian length, then the body.
Requests: L = entrypoint, newline, path, newline, source bytes; C = JSON argument list.
Replies: O = JSON result (null after L), E = UTF-8 error message.
"""
import json
import os
import resource
import signal
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import CandidateError, compile_local  # noqa: E402

_MAX_FRAME = 1 << 20
PER_CALL_WALL_SECONDS = 0.05
PER_CALL_CPU_SECONDS = 0.05
CUMULATIVE_POLICY_CPU_SECONDS = 5.0
CUMULATIVE_CPU_RLIMIT_SECONDS = 10


class _CallbackTimeout(BaseException):
    pass


def _on_callback_timeout(signum, frame):
    raise _CallbackTimeout()


def _invoke(function, args):
    wall_start = time.monotonic()
    cpu_start = time.process_time()
    signal.setitimer(signal.ITIMER_REAL, PER_CALL_WALL_SECONDS)
    signal.setitimer(signal.ITIMER_PROF, PER_CALL_CPU_SECONDS)
    try:
        result = function(*args)
    except _CallbackTimeout as exc:
        raise CandidateError('policy call exceeded the 50 ms wall-clock/CPU limit') from exc
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.setitimer(signal.ITIMER_PROF, 0)
    wall = time.monotonic() - wall_start
    cpu = time.process_time() - cpu_start
    if wall > PER_CALL_WALL_SECONDS or cpu > PER_CALL_CPU_SECONDS:
        raise CandidateError('policy call exceeded the 50 ms wall-clock/CPU limit')
    return result, cpu


def _tuples(value):
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def _read_exact(stream, count):
    data = b""
    while len(data) < count:
        part = stream.read(count - len(data))
        if not part:
            raise EOFError
        data += part
    return data


def main():
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (CUMULATIVE_CPU_RLIMIT_SECONDS,
                                               CUMULATIVE_CPU_RLIMIT_SECONDS + 1))
    except (ValueError, OSError):
        pass
    signal.signal(signal.SIGALRM, _on_callback_timeout)
    signal.signal(signal.SIGPROF, _on_callback_timeout)
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    function = None
    policy_cpu = 0.0
    while True:
        try:
            head = _read_exact(incoming, 5)
        except EOFError:
            return
        kind, size = head[:1], struct.unpack("!I", head[1:])[0]
        if size > (65536 + 8192 if kind == b"L" else _MAX_FRAME):
            return
        body = _read_exact(incoming, size)
        try:
            if kind == b"L":
                entrypoint, path, source = body.split(b"\n", 2)
                function = compile_local(path.decode(), entrypoint.decode(), source)
                reply = b"O", b"null"
            elif kind == b"C" and function is not None:
                if policy_cpu >= CUMULATIVE_POLICY_CPU_SECONDS:
                    raise CandidateError("cumulative policy CPU budget exceeded")
                try:
                    result, used_cpu = _invoke(function, _tuples(json.loads(body)))
                    policy_cpu += used_cpu
                    if policy_cpu > CUMULATIVE_POLICY_CPU_SECONDS:
                        raise CandidateError("cumulative policy CPU budget exceeded")
                except CandidateError:
                    raise
                except Exception as exc:
                    raise CandidateError(f"policy raised {type(exc).__name__}: {exc}") from exc
                try:
                    encoded = json.dumps(result, allow_nan=False).encode()
                except (TypeError, ValueError, RecursionError) as exc:
                    raise CandidateError("policy must return plain numbers, lists and tuples") from exc
                if len(encoded) > _MAX_FRAME:
                    raise CandidateError("policy result exceeds 1 MiB")
                reply = b"O", encoded
            else:
                return
        except CandidateError as exc:
            reply = b"E", str(exc).encode("utf-8", "replace")[:4096]
        outgoing.write(reply[0] + struct.pack("!I", len(reply[1])) + reply[1])
        outgoing.flush()


if __name__ == "__main__":
    main()
