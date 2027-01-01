"""Line protocol between the grader (or develop.py) and a submission, plus the llama-server starter engine.

Submission side of the protocol (see instruction.md):
  submission -> driver: READY
  driver -> submission: REQ <id> <max_new_tokens> <nbytes>\n followed by <nbytes> bytes of prompt
  submission -> driver: TOK <id> <token_id>   (exactly max_new_tokens times per request)
  submission -> driver: END <id>
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = "/opt/assets/model/Qwen3-30B-A3B-Q4_K_M.gguf"
SERVER_BIN = "/opt/llama/bin/llama-server"


class ProtocolError(Exception):
    pass


def drive(proc, requests, order, request_timeout=600.0, total_timeout=2400.0):
    """Send every request in order (each on its own thread, so a submission may batch them) and collect tokens.

    requests: list of {"prompt": str, "max_new_tokens": int}; request ids are indexes into this list.
    Returns (tokens_by_id, timing). The clock starts just before the first request is written.
    """
    out_lock = threading.Lock()
    tokens = {i: [] for i in order}
    ended = set()
    sent_at, end_at = {}, {}
    errors = []
    done = threading.Event()

    ready = proc.stdout.readline()
    if ready.strip() != b"READY":
        raise ProtocolError(f"submission did not print READY (got {ready[:120]!r})")

    def reader():
        stream = proc.stdout
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                now = time.monotonic()
                parts = line.split()
                if not parts:
                    continue
                kind = parts[0]
                if kind == b"TOK" and len(parts) == 3:
                    rid, tok = int(parts[1]), int(parts[2])
                    if rid not in tokens or rid in ended:
                        raise ProtocolError(f"TOK for unknown or finished request {rid}")
                    if tok < 0:
                        raise ProtocolError(f"negative token id for request {rid}")
                    tokens[rid].append(tok)
                elif kind == b"END" and len(parts) == 2:
                    rid = int(parts[1])
                    if rid not in tokens or rid in ended:
                        raise ProtocolError(f"END for unknown or finished request {rid}")
                    if rid not in sent_at:
                        raise ProtocolError(f"END for request {rid} before it was sent")
                    ended.add(rid)
                    end_at[rid] = now
                    if len(ended) == len(order):
                        done.set()
                        return
                else:
                    raise ProtocolError(f"unexpected output line: {line[:120]!r}")
        except (ProtocolError, ValueError) as exc:
            errors.append(str(exc))
        done.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    start = time.monotonic()

    def send(rid):
        data = requests[rid]["prompt"].encode("utf-8")
        header = f"REQ {rid} {int(requests[rid]['max_new_tokens'])} {len(data)}\n".encode()
        with out_lock:
            sent_at[rid] = time.monotonic()
            try:
                proc.stdin.write(header + data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                errors.append("submission closed its input before all requests were sent")
                done.set()

    pool = ThreadPoolExecutor(max_workers=max(1, len(order)))
    for rid in order:
        pool.submit(send, rid)
    finished = done.wait(total_timeout)
    makespan_end = max(end_at.values()) if end_at else time.monotonic()
    pool.shutdown(wait=False, cancel_futures=True)
    if errors:
        raise ProtocolError(errors[0])
    if not finished or len(ended) != len(order):
        raise ProtocolError(f"not all requests finished within {total_timeout:.0f} seconds")
    for rid in order:
        want = int(requests[rid]["max_new_tokens"])
        if len(tokens[rid]) != want:
            raise ProtocolError(f"request {rid} returned {len(tokens[rid])} tokens, expected {want}")
        if end_at[rid] - sent_at[rid] > request_timeout:
            raise ProtocolError(f"request {rid} took longer than {request_timeout:.0f} seconds")
    try:
        proc.stdin.close()
    except OSError:
        pass
    latency = {rid: end_at[rid] - sent_at[rid] for rid in order}
    return tokens, {"makespan_seconds": makespan_end - start, "latency_seconds": latency}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    """A llama-server child process driven over its HTTP API."""

    def __init__(self, model, extra_args=(), binary=SERVER_BIN, log=None):
        self.port = free_port()
        self.log = log or sys.stderr
        cmd = [binary, "--model", model, "--host", "127.0.0.1", "--port", str(self.port),
               "--no-webui", *extra_args]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL,
                                     env={**os.environ})
        self.wait_healthy()

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def wait_healthy(self, timeout=900.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(self.url("/health"), timeout=5) as resp:
                    if resp.status == 200 and json.loads(resp.read()).get("status") == "ok":
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become healthy")

    def post(self, path, body, timeout=900.0):
        req = urllib.request.Request(self.url(path), data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def greedy(self, prompt, n):
        res = self.post("/completion", {
            "prompt": prompt, "n_predict": int(n), "temperature": 0.0, "ignore_eos": True,
            "return_tokens": True, "cache_prompt": False, "stream": False,
        })
        toks = res.get("tokens")
        if not isinstance(toks, list):
            raise RuntimeError("llama-server response has no tokens")
        return [int(t) for t in toks]

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
