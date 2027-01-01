"""Run the submission on example requests and compare it with the reference greedy output."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/opt/runtime")
from protocol import MODEL, LlamaServer, ProtocolError, drive  # noqa: E402

REFERENCE_ARGS = ["-ngl", "99", "--cpu-moe", "-c", "4096", "-fa", "on", "-np", "1"]


def agreement(actual, reference):
    if not reference:
        return 0.0
    return sum(1 for a, b in zip(actual, reference) if a == b) / len(reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=(8, 32), default=8)
    parser.add_argument("--submission", default="/app/submission/run")
    parser.add_argument("--skip-reference", action="store_true",
                        help="only measure throughput, do not run the reference")
    args = parser.parse_args()
    requests = json.loads(Path("/app/sample_requests.json").read_text())[:args.count]
    work = Path("/app/runs")
    work.mkdir(exist_ok=True)
    order = list(range(len(requests)))
    with open(work / "develop-stderr.log", "wb") as err:
        proc = subprocess.Popen([args.submission, "--model", MODEL], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, cwd="/app/submission")
        try:
            tokens, timing = drive(proc, requests, order)
        except ProtocolError as exc:
            proc.kill()
            raise SystemExit(f"protocol error: {exc}")
        finally:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
    generated = sum(len(tokens[i]) for i in order)
    report = {"requests": len(order), "generated_tokens": generated,
              "seconds": round(timing["makespan_seconds"], 3),
              "output_tokens_per_second": round(generated / timing["makespan_seconds"], 3)}
    if not args.skip_reference:
        ref = LlamaServer(MODEL, REFERENCE_ARGS)
        try:
            scores = [agreement(tokens[i], ref.greedy(requests[i]["prompt"], requests[i]["max_new_tokens"]))
                      for i in order]
        finally:
            ref.close()
        report["mean_agreement"] = round(sum(scores) / len(scores), 4)
        report["requests_agreeing_at_0.90"] = sum(1 for s in scores if s >= 0.90)
        report["agreement"] = [round(s, 3) for s in scores]
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
