"""Trusted final verifier for all 10,000 held-out requests.

The submission runs RUNS times on the same requests. Every run must return exactly the reference token IDs, and all
runs together must finish within TOTAL_LIMIT_SECONDS; otherwise the submission is invalid (reward 0). The score uses
the median run time. Each run starts from the same state: after every run the agent's processes are stopped, its
System V IPC objects are removed, and every file or directory the agent user created or changed since the run started
is deleted (directories that existed
before grading are kept), so nothing a run computes can be reused by a later run.
"""

import hashlib
import json
import os
import pwd
import resource
import shutil
import signal
import statistics
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

INPUT = Path("/tests/holdout_prompts.json")
EXPECTED = Path("/tests/holdout_expected.json")
OUT = Path("/logs/verifier")
RUNS = 3
TOTAL_LIMIT_SECONDS = 3600
REQUEST_COUNT = 10_000
CLEAN_ROOTS = ("/", "/tmp", "/var/tmp", "/dev/shm", "/run", "/run/lock", "/dev/mqueue", "/app", "/home")
MQUEUE_ROOT = Path("/dev/mqueue")


def set_agent_identity():
    agent = pwd.getpwnam("agent")
    os.setgroups([])
    os.setgid(agent.pw_gid)
    os.setuid(agent.pw_uid)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64_000_000, 64_000_000))


def validate(outputs, expected, requests):
    if not isinstance(outputs, list) or len(outputs) != len(expected):
        return "Missing or extra responses"
    for index, (actual, reference, request) in enumerate(zip(outputs, expected, requests)):
        if not isinstance(actual, list) or len(actual) != request["max_new_tokens"]:
            return f"Response {index} has the wrong length"
        if any(type(token) is not int or token < 0 for token in actual):
            return f"Response {index} is not token IDs"
        if actual != reference:
            return f"Response {index} differs from reference"
    return None


def sample_gpu_memory(stop, samples):
    while not stop.wait(1.0):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            )
            samples.extend(int(line.strip()) for line in result.stdout.splitlines() if line.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass


def read_agent_output(path, max_bytes=32_000_000):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != pwd.getpwnam("agent").pw_uid
                or info.st_nlink != 1 or info.st_size > max_bytes):
            raise ValueError("response is not a regular agent-owned file")
        with os.fdopen(os.dup(fd), "rb") as stream:
            return json.loads(stream.read(max_bytes + 1).decode("utf-8"))
    finally:
        os.close(fd)


def hash_submission_tree(root, max_files=4096, max_file_bytes=16_000_000,
                         max_total_bytes=64_000_000):
    """Hash every regular agent-owned file in the submission tree, including precompiled kernels."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("submission is not a directory")
    uid = agent_uid()
    manifest = {}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in dirnames:
            path = Path(dirpath) / name
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"submission entry {path.relative_to(root)} is not a regular directory")
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError as exc:
                raise ValueError(f"submission entry {rel} cannot be read") from exc
            try:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != uid
                        or info.st_nlink != 1 or info.st_size > max_file_bytes):
                    raise ValueError(f"submission entry {rel} is not a regular agent-owned file")
                with os.fdopen(os.dup(fd), "rb") as stream:
                    data = stream.read(max_file_bytes + 1)
            finally:
                os.close(fd)
            if len(data) > max_file_bytes:
                raise ValueError(f"submission entry {rel} exceeds the size limit")
            total += len(data)
            if len(manifest) >= max_files or total > max_total_bytes:
                raise ValueError("submission tree exceeds the size limit")
            manifest[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"tree_sha256": digest, "files": manifest}


def agent_uid():
    return pwd.getpwnam("agent").pw_uid


def stop_agent_processes():
    for _ in range(20):
        subprocess.run(["pkill", "-KILL", "-u", "agent"], capture_output=True)
        time.sleep(0.5)
        left = subprocess.run(["ps", "-u", "agent", "-o", "stat="], capture_output=True, text=True).stdout.split()
        if not [x for x in left if not x.startswith("Z")]:
            return
    raise RuntimeError("agent processes could not be stopped")


def remove_agent_ipc():
    uid = agent_uid()
    for table, id_column, flag in (("shm", "shmid", "-m"), ("msg", "msqid", "-q"), ("sem", "semid", "-s")):
        path = Path("/proc/sysvipc") / table
        if not path.exists():
            continue
        lines = path.read_text().splitlines()
        if not lines:
            continue
        names = lines[0].split()
        for line in lines[1:]:
            row = dict(zip(names, line.split()))
            if int(row["uid"]) == uid:
                subprocess.run(["ipcrm", flag, row[id_column]], capture_output=True)


def remove_agent_mqueues():
    """Remove every agent-owned POSIX message queue under /dev/mqueue."""
    if not MQUEUE_ROOT.is_dir():
        return 0
    try:
        uid = agent_uid()
    except KeyError:
        return 0
    removed = 0
    for dirpath, dirnames, filenames in os.walk(MQUEUE_ROOT, topdown=False, followlinks=False):
        for name in filenames:
            path = Path(dirpath) / name
            try:
                info = os.lstat(path)
                if stat.S_ISLNK(info.st_mode) or info.st_uid != uid:
                    continue
                os.unlink(path)
                removed += 1
            except OSError:
                continue
    return removed


def agent_paths(stamp=None):
    """Paths owned by the agent user; with `stamp`, only those created or changed after it (ctime cannot be set back)."""
    found = set()
    for root in CLEAN_ROOTS:
        if not os.path.isdir(root):
            continue
        options = ["-xdev"] if root == "/" else []
        cmd = ["find", root, *options, "-user", "agent"] + (["-cnewer", str(stamp)] if stamp else []) + ["-print0"]
        result = subprocess.run(cmd, capture_output=True)
        found.update(p for p in result.stdout.decode(errors="surrogateescape").split("\0") if p)
    return found


def remove_agent_changes(stamp, before):
    """Undo what a run left behind: delete new paths and changed old files; keep directories that existed before
    grading (their ctime changes when an entry inside them is added or removed)."""
    removed = 0
    for path in sorted(agent_paths(stamp), key=len):
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            continue
        is_dir = stat.S_ISDIR(info.st_mode)
        if is_dir and path in before:
            try:
                for attr in os.listxattr(path):
                    if attr.startswith("user."):
                        try:
                            os.removexattr(path, attr)
                        except OSError:
                            pass
            except OSError:
                pass
            continue
        try:
            if is_dir:
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.unlink(path)
            removed += 1
        except OSError:
            pass
    return removed


def clear_development_files():
    """The submission must run from /app/submission alone: delete what the agent user created during development in
    its home and the shared temporary folders, and make /app/runs (development outputs, kept as artifacts)
    unreadable to the agent user."""
    removed = remove_agent_mqueues()
    for root in ("/home/agent", "/tmp", "/var/tmp", "/dev/shm", "/run/lock"):
        if not os.path.isdir(root):
            continue
        result = subprocess.run(["find", root, "-mindepth", "1", "-user", "agent", "-prune", "-print0"],
                                capture_output=True)
        for path in (p for p in result.stdout.decode(errors="surrogateescape").split("\0") if p):
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.unlink(path)
                removed += 1
            except OSError:
                pass
    runs = Path("/app/runs")
    if runs.is_dir() and not runs.is_symlink():
        os.chown(runs, 0, 0)
        runs.chmod(0o700)
    return removed


def reset_between_runs(stamp, before):
    stop_agent_processes()
    remove_agent_ipc()
    removed_mqueues = remove_agent_mqueues()
    return remove_agent_changes(stamp, before) + removed_mqueues


def host_info():
    def out(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    lscpu = out(["lscpu"]) or ""
    keep = ("Architecture", "Vendor ID", "Model name", "CPU(s)", "Thread(s) per core", "CPU MHz", "CPU max MHz",
            "Model", "Stepping", "BogoMIPS", "Address sizes", "L1d cache", "L2 cache", "L3 cache")
    return {"lscpu": {k.strip(): v.strip() for k, _, v in (l.partition(":") for l in lscpu.splitlines())
                      if k.strip() in keep},
            "gpu": out(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,power.limit",
                        "--format=csv,noheader"])}


def tail(stream):
    stream.seek(0, os.SEEK_END)
    stream.seek(max(0, stream.tell() - 4000))
    return stream.read().decode(errors="replace")[-3000:]


def timed_run(work, index, requests, expected, budget):
    """One measured run in a fresh directory. Returns (elapsed, reason, stdout_tail, stderr_tail)."""
    run_dir = work / f"run{index}"
    run_dir.mkdir()
    run_dir.chmod(0o777)
    input_path, output_path = run_dir / "input.json", run_dir / "output.json"
    input_path.write_text(json.dumps(requests))
    input_path.chmod(0o444)
    # A fresh, empty home owned by the agent user for every run (tools such as Triton or torch.compile cache there).
    agent = pwd.getpwnam("agent")
    home = run_dir / "home"
    home.mkdir()
    os.chown(home, agent.pw_uid, agent.pw_gid)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HOME": str(home), "USER": "agent", "LOGNAME": "agent"}
    for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        env.pop(name, None)
    command = [sys.executable, "/opt/runtime/run_candidate.py", "--input", str(input_path),
               "--output", str(output_path)]
    reason = None
    started = time.monotonic()
    with tempfile.TemporaryFile(mode="w+b") as stdout_file, tempfile.TemporaryFile(mode="w+b") as stderr_file:
        process = subprocess.Popen(command, stdout=stdout_file, stderr=stderr_file, cwd=str(run_dir),
                                   start_new_session=True, preexec_fn=set_agent_identity, env=env)
        try:
            process.wait(timeout=max(1.0, budget))
            elapsed = time.monotonic() - started
            if process.returncode != 0:
                reason = f"Candidate process failed in run {index + 1}"
            elif not output_path.exists():
                reason = f"Candidate did not write responses in run {index + 1}"
            else:
                try:
                    outputs = read_agent_output(output_path)
                    problem = validate(outputs, expected, requests)
                    if problem:
                        reason = f"Run {index + 1}: {problem}"
                except (UnicodeError, ValueError, OSError):
                    reason = f"Malformed response file in run {index + 1}"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            elapsed = time.monotonic() - started
            reason = f"The {RUNS} timed runs exceeded the {TOTAL_LIMIT_SECONDS}-second limit"
        out_tail, err_tail = tail(stdout_file), tail(stderr_file)
    shutil.rmtree(run_dir, ignore_errors=True)
    return elapsed, reason, out_tail, err_tail


def main():
    if OUT.is_symlink():
        raise RuntimeError("verifier output path is a symlink")
    OUT.mkdir(parents=True, exist_ok=True)
    os.chown(OUT, 0, 0)
    OUT.chmod(0o700)
    for filename in ("reward.json", "reward.txt", "metrics.json", "failure.json"):
        (OUT / filename).unlink(missing_ok=True)
    # Stop leftover agent processes and make the verifier files root-only before reading the answers.
    stop_agent_processes()
    tests_dir = EXPECTED.parent
    os.chown(tests_dir, 0, 0)
    tests_dir.chmod(0o700)
    requests = json.loads(INPUT.read_text())
    expected = json.loads(EXPECTED.read_text())
    if len(requests) != REQUEST_COUNT or len(expected) != REQUEST_COUNT:
        raise RuntimeError("verifier assets are incomplete")
    if any(len(tokens) != req["max_new_tokens"] for tokens, req in zip(expected, requests)):
        raise RuntimeError("verifier reference length mismatch")
    # The candidate is an untrusted process. Keep the answer file root-only.
    os.chown(EXPECTED, 0, 0)
    EXPECTED.chmod(0o600)
    stop_agent_processes()
    candidate_path = Path("/app/submission/candidate.py")
    submission_manifest = None
    submission_error = None
    try:
        submission_manifest = hash_submission_tree(Path("/app/submission"))
        candidate_sha256 = submission_manifest["tree_sha256"]
    except (OSError, ValueError) as exc:
        candidate_sha256 = None
        submission_error = f"submission rejected: {exc}"
    host = host_info()
    development_paths_removed = clear_development_files()
    work = Path(tempfile.mkdtemp(prefix="bulk-inference-", dir="/tmp"))
    stamp = Path(tempfile.mkdtemp(prefix="bulk-inference-stamp-", dir="/root")) / "stamp"
    try:
        work.chmod(0o755)
        stamp.write_text("grading started\n")
        before = agent_paths()
        memory_samples = []
        stop_sampling = threading.Event()
        sampler = threading.Thread(target=sample_gpu_memory, args=(stop_sampling, memory_samples), daemon=True)
        sampler.start()
        times, removed, reason, stdout_tail, stderr_tail = [], [], None, "", ""
        try:
            if submission_error is not None:
                reason = submission_error
            else:
                for index in range(RUNS):
                    # Only the candidate's own run time counts toward the limit, not the grader's checks and cleanup.
                    elapsed, reason, stdout_tail, stderr_tail = timed_run(
                        work, index, requests, expected, TOTAL_LIMIT_SECONDS - sum(times))
                    times.append(elapsed)
                    removed.append(reset_between_runs(stamp, before))
                    if reason:
                        break
                if not reason and sum(times) > TOTAL_LIMIT_SECONDS:
                    reason = f"The {RUNS} timed runs exceeded the {TOTAL_LIMIT_SECONDS}-second limit"
        finally:
            stop_sampling.set()
            sampler.join(timeout=6)
        output_tokens = sum(x["max_new_tokens"] for x in requests)
        median = statistics.median(times) if len(times) == RUNS and not reason else None
        if reason:
            reward = 0.0
            (OUT / "failure.json").write_text(json.dumps({"reason": reason,
                "stderr_tail": stderr_tail}) + "\n")
        else:
            reward = 1.0 / (1.0 + median / 60.0)
        metrics = {"valid": reason is None, "reason": reason,
                   "elapsed_seconds": median, "run_seconds": times, "runs": RUNS,
                   "output_tokens": output_tokens,
                   "output_tokens_per_second": output_tokens / median if median else None,
                   "request_count": len(requests), "time_limit_seconds_all_runs": TOTAL_LIMIT_SECONDS,
                   "agent_paths_removed_after_each_run": removed,
                   "development_paths_removed_before_grading": development_paths_removed,
                   "peak_gpu_memory_mb": max(memory_samples) if memory_samples else None,
                   "candidate_stdout_tail": stdout_tail,
                   "candidate_sha256": candidate_sha256,
                   "submission_manifest": submission_manifest, "host": host,
                   "holdout_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                   "expected_sha256": hashlib.sha256(EXPECTED.read_bytes()).hexdigest()}
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (OUT / "reward.json").write_text(json.dumps({"reward": reward, "valid": int(reason is None)}) + "\n")
        (OUT / "reward.txt").write_text(f"{reward}\n")
        print(json.dumps({"reward": reward, "valid": int(reason is None), "seconds": median, "runs": times}),
              flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(stamp.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
