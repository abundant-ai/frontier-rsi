"""Trusted final verifier for consumer-gpu-moe-offload.

1. Check the pinned model file and the trusted llama.cpp binaries against their SHA-256 digests.
2. Compute the reference greedy tokens for the hidden workload with the unmodified llama-server.
3. Run the submission RUNS times. Each run gets a fresh process, a fresh home directory and a newly shuffled
   request order. After every run the agent's processes are stopped, its System V IPC objects are removed, and
   files it created or changed since the run started are deleted.
4. Check output lengths, token agreement with the reference, the GPU memory limit and the time limits.
5. The raw score is the median throughput (generated tokens / makespan) over the runs.

Usage: grade.py [--dry-run] [--tests-dir DIR] [--out DIR]
"""

import argparse
import hashlib
import json
import math
import os
import pwd
import random
import resource
import secrets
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

HERE = Path(__file__).resolve().parent
MODEL = Path("/opt/assets/model/Qwen3-30B-A3B-Q4_K_M.gguf")
TRUSTED_BIN = Path("/opt/llama/bin")
SUBMISSION = Path("/app/submission/run")
REFERENCE_ARGS = ["-ngl", "99", "--cpu-moe", "-c", "4096", "-fa", "on", "-np", "1"]
CLEAN_ROOTS = ("/", "/tmp", "/var/tmp", "/dev/shm", "/run", "/app", "/home")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def set_agent_identity():
    agent = pwd.getpwnam("agent")
    os.setgroups([])
    os.setgid(agent.pw_gid)
    os.setuid(agent.pw_uid)
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000_000, 2_000_000_000))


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


def agent_paths(stamp=None):
    """Paths owned by the agent user; with stamp, only those created or changed after it."""
    found = set()
    for root in CLEAN_ROOTS:
        if not os.path.isdir(root):
            continue
        cmd = ["find", root, "-xdev", "-user", "agent"] + (["-cnewer", str(stamp)] if stamp else []) + ["-print0"]
        result = subprocess.run(cmd, capture_output=True)
        found.update(p for p in result.stdout.decode(errors="surrogateescape").split("\0") if p)
    return found


def remove_agent_changes(stamp, before):
    removed = 0
    for path in sorted(agent_paths(stamp), key=len):
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(info.st_mode) and path in before:
            continue
        try:
            if stat.S_ISDIR(info.st_mode):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.unlink(path)
            removed += 1
        except OSError:
            pass
    return removed


def clear_development_files():
    """The submission must run from /app/submission alone."""
    removed = 0
    for root in ("/home/agent", "/tmp", "/var/tmp", "/dev/shm"):
        if not os.path.isdir(root):
            continue
        result = subprocess.run(["find", root, "-mindepth", "1", "-xdev", "-user", "agent", "-prune", "-print0"],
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


def sample_gpu_memory(stop, samples, errors):
    while not stop.is_set():
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True)
            samples.extend(int(line.strip()) for line in result.stdout.splitlines() if line.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            errors.append("nvidia-smi failed")
        stop.wait(0.2)


def host_info():
    def out(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"gpu": out(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit",
                        "--format=csv,noheader"]),
            "cpu_threads": os.cpu_count()}


def tail(path, limit=3000):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    return data[-limit:].decode(errors="replace")


def check_submission():
    try:
        info = os.lstat(SUBMISSION)
    except FileNotFoundError:
        return "missing /app/submission/run"
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return "/app/submission/run is not a regular file"
    if info.st_uid != agent_uid():
        return "/app/submission/run is not owned by the agent user"
    if not info.st_mode & 0o111:
        return "/app/submission/run is not executable"
    return None


def tree_digest(root):
    h = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and not path.is_symlink():
            h.update(str(path.relative_to(root)).encode())
            h.update(sha256_file(path).encode())
    return h.hexdigest()


def agreement(actual, reference):
    if not reference:
        return 0.0
    return sum(1 for a, b in zip(actual, reference) if a == b) / len(reference)


def reference_tokens(requests, log_path):
    sys.path.insert(0, "/opt/runtime")
    from protocol import LlamaServer
    with open(log_path, "wb") as log:
        server = LlamaServer(str(MODEL), REFERENCE_ARGS, log=log)
        try:
            return [server.greedy(r["prompt"], r["max_new_tokens"]) for r in requests]
        finally:
            server.close()


def timed_run(work, index, requests, order, cfg):
    """One measured run. Returns a dict with timing, tokens and a failure reason."""
    sys.path.insert(0, "/opt/runtime")
    from protocol import ProtocolError, drive
    run_dir = work / f"run{index}"
    run_dir.mkdir()
    run_dir.chmod(0o755)
    agent = pwd.getpwnam("agent")
    home = run_dir / "home"
    home.mkdir()
    os.chown(home, agent.pw_uid, agent.pw_gid)
    scratch = run_dir / "scratch"
    scratch.mkdir()
    os.chown(scratch, agent.pw_uid, agent.pw_gid)
    env = {"PATH": "/opt/llama/bin:/usr/local/bin:/usr/bin:/bin", "LD_LIBRARY_PATH": "/opt/llama/bin",
           "HOME": str(home), "TMPDIR": str(scratch), "USER": "agent", "LOGNAME": "agent",
           "LANG": "C.UTF-8", "PYTHONPATH": "/opt/runtime"}
    stdout_path, stderr_path = run_dir / "stdout.log", run_dir / "stderr.log"
    result = {"reason": None, "tokens": None, "timing": None, "load_seconds": None}
    with open(stderr_path, "wb") as err:
        started = time.monotonic()
        proc = subprocess.Popen([str(SUBMISSION), "--model", str(MODEL)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, cwd="/app/submission", env=env,
                                start_new_session=True, preexec_fn=set_agent_identity)
        # Wait for READY with a separate reader so a slow load can be timed out.
        ready_line = {}

        def read_ready():
            ready_line["line"] = proc.stdout.readline()

        t = threading.Thread(target=read_ready, daemon=True)
        t.start()
        t.join(cfg["load_limit_seconds"])
        if t.is_alive():
            os.killpg(proc.pid, signal.SIGKILL)
            result["reason"] = f"run {index + 1}: model loading exceeded {cfg['load_limit_seconds']} seconds"
            return result
        result["load_seconds"] = time.monotonic() - started
        if ready_line.get("line", b"").strip() != b"READY":
            result["reason"] = f"run {index + 1}: submission did not print READY"
            result["stderr_tail"] = tail(stderr_path)
            return result

        class Prefixed:
            """Hand drive() a stdout that already delivered READY."""
            def __init__(self, stream):
                self.stream = stream
                self.first = True

            def readline(self):
                if self.first:
                    self.first = False
                    return b"READY\n"
                return self.stream.readline()

        proc.stdout = Prefixed(proc.stdout)
        try:
            tokens, timing = drive(proc, requests, order,
                                   request_timeout=cfg["request_limit_seconds"],
                                   total_timeout=cfg["run_limit_seconds"])
            result["tokens"], result["timing"] = tokens, timing
        except ProtocolError as exc:
            result["reason"] = f"run {index + 1}: {exc}"
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
    result["stderr_tail"] = tail(stderr_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="validate the workload and configuration files, then exit without using a GPU")
    parser.add_argument("--tests-dir", default=str(HERE))
    parser.add_argument("--out", default="/logs/verifier")
    args = parser.parse_args()
    tests = Path(args.tests_dir)
    cfg = json.loads((tests / "config.json").read_text())
    requests = json.loads((tests / "holdout_requests.json").read_text())
    problems = []
    if len(requests) != cfg["request_count"]:
        problems.append("wrong number of hidden requests")
    for i, r in enumerate(requests):
        if not isinstance(r.get("prompt"), str) or not r["prompt"]:
            problems.append(f"request {i} has no prompt")
        if not isinstance(r.get("max_new_tokens"), int) or r["max_new_tokens"] < 2:
            problems.append(f"request {i} has a bad max_new_tokens")
    if len({r["prompt"] for r in requests}) != len(requests):
        problems.append("hidden prompts are not unique")
    if args.dry_run:
        total = sum(r["max_new_tokens"] for r in requests)
        print(json.dumps({"dry_run": True, "ok": not problems, "problems": problems,
                          "requests": len(requests), "generated_tokens_per_run": total,
                          "prompt_bytes": [len(r["prompt"].encode()) for r in requests],
                          "runs": cfg["runs"]}, indent=1))
        return 0 if not problems else 1
    if problems:
        raise RuntimeError("; ".join(problems))

    out = Path(args.out)
    if out.is_symlink():
        raise RuntimeError("verifier output path is a symlink")
    out.mkdir(parents=True, exist_ok=True)
    os.chown(out, 0, 0)
    out.chmod(0o700)
    for filename in ("reward.json", "reward.txt", "metrics.json", "failure.json"):
        (out / filename).unlink(missing_ok=True)
    stop_agent_processes()
    os.chown(tests, 0, 0)
    tests.chmod(0o700)

    metrics = {"valid": False, "reason": None, "runs": cfg["runs"], "request_count": len(requests),
               "host": host_info(), "calibration_status": cfg.get("calibration_status")}
    reason = None
    work = Path(tempfile.mkdtemp(prefix="moe-offload-", dir="/tmp"))
    stamp_dir = Path(tempfile.mkdtemp(prefix="moe-offload-stamp-", dir="/root"))
    stamp = stamp_dir / "stamp"
    try:
        # Integrity of the fixed assets.
        model_sha = sha256_file(MODEL)
        metrics["model_sha256"] = model_sha
        if model_sha != cfg["model_sha256"]:
            reason = "model file does not match its pinned SHA-256"
        bin_digest = tree_digest(TRUSTED_BIN)
        metrics["trusted_binaries_sha256"] = bin_digest
        pinned = cfg.get("trusted_binaries_sha256")
        if not reason and pinned and bin_digest != pinned:
            reason = "trusted llama.cpp binaries changed"
        if not reason:
            reason = check_submission()
        if not reason:
            metrics["submission_sha256"] = sha256_file(SUBMISSION)

        reference = None
        if not reason:
            reference = reference_tokens(requests, out / "reference-server.log")
            metrics["reference_tokens_sha256"] = hashlib.sha256(json.dumps(reference).encode()).hexdigest()

        run_reports, throughputs = [], []
        if not reason:
            metrics["development_paths_removed_before_grading"] = clear_development_files()
            work.chmod(0o755)
            stamp.write_text("grading started\n")
            before = agent_paths()
            total_generated = sum(r["max_new_tokens"] for r in requests)
            spent = 0.0
            for index in range(cfg["runs"]):
                seed = secrets.randbits(64)
                order = list(range(len(requests)))
                random.Random(seed).shuffle(order)
                samples, sample_errors = [], []
                stop = threading.Event()
                sampler = threading.Thread(target=sample_gpu_memory, args=(stop, samples, sample_errors), daemon=True)
                sampler.start()
                try:
                    res = timed_run(work, index, requests, order, cfg)
                finally:
                    stop.set()
                    sampler.join(timeout=6)
                stop_agent_processes()
                remove_agent_ipc()
                removed = remove_agent_changes(stamp, before)
                report = {"run": index + 1, "order_seed": seed, "order": order,
                          "load_seconds": res["load_seconds"], "paths_removed_after_run": removed,
                          "peak_gpu_memory_mb": max(samples) if samples else None,
                          "gpu_memory_samples": len(samples)}
                run_reports.append(report)
                if res["reason"]:
                    reason = res["reason"]
                    report["stderr_tail"] = res.get("stderr_tail")
                    break
                if not samples:
                    reason = f"run {index + 1}: GPU memory could not be measured"
                    break
                if max(samples) > cfg["gpu_memory_limit_mb"]:
                    reason = (f"run {index + 1}: peak GPU memory {max(samples)} MiB exceeds "
                              f"{cfg['gpu_memory_limit_mb']} MiB")
                    break
                scores = [agreement(res["tokens"][i], reference[i]) for i in range(len(requests))]
                agreeing = sum(1 for s in scores if s >= cfg["request_agreement_threshold"])
                mean_agreement = sum(scores) / len(scores)
                makespan = res["timing"]["makespan_seconds"]
                spent += makespan
                tps = total_generated / makespan if makespan > 0 else None
                report.update({"makespan_seconds": makespan, "output_tokens_per_second": tps,
                               "mean_agreement": mean_agreement, "requests_agreeing": agreeing,
                               "agreement": [round(s, 4) for s in scores]})
                if agreeing < cfg["min_requests_agreeing"] or mean_agreement < cfg["mean_agreement_threshold"]:
                    reason = (f"run {index + 1}: quality gate failed ({agreeing} of {len(requests)} requests agree, "
                              f"mean agreement {mean_agreement:.3f})")
                    break
                if tps is None or not math.isfinite(tps):
                    reason = f"run {index + 1}: invalid timing"
                    break
                throughputs.append(tps)
                if spent > cfg["total_limit_seconds"]:
                    reason = f"the timed runs exceeded {cfg['total_limit_seconds']} seconds"
                    break
            metrics["run_reports"] = run_reports
            if not reason and sha256_file(MODEL) != cfg["model_sha256"]:
                reason = "model file changed during grading"
            if not reason and tree_digest(TRUSTED_BIN) != bin_digest:
                reason = "trusted llama.cpp binaries changed during grading"

        metrics["reason"] = reason
        metrics["valid"] = reason is None
        if reason is None and len(throughputs) == cfg["runs"]:
            median = statistics.median(throughputs)
            metrics["output_tokens_per_second"] = median
            metrics["run_output_tokens_per_second"] = throughputs
            reward = {"reward": median, "valid": 1}
        else:
            metrics["output_tokens_per_second"] = None
            reward = {"reward": 0.0, "valid": 0}
            (out / "failure.json").write_text(json.dumps({"reason": reason}) + "\n")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (out / "reward.json").write_text(json.dumps(reward) + "\n")
        (out / "reward.txt").write_text(f"{reward['reward']}\n")
        print(json.dumps(reward | {"reason": reason, "output_tokens_per_second": metrics["output_tokens_per_second"]}),
              flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(stamp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
