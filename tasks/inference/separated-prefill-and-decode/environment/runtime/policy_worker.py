"""Worker process that compiles and calls the candidate policy (see policy.py).

Frames on stdin/stdout: one kind byte, a 4-byte big-endian length, then the body.
Requests: L = entrypoint, newline, path, newline, source bytes; C = JSON argument list.
Replies: O = JSON result (null after L), E = UTF-8 error message.
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import CandidateError, compile_local  # noqa: E402

_MAX_FRAME = 1 << 20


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
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    function = None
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
                try:
                    result = function(*_tuples(json.loads(body)))
                except Exception as exc:
                    raise CandidateError(f"policy raised {type(exc).__name__}: {exc}") from exc
                try:
                    encoded = json.dumps(result).encode()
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
