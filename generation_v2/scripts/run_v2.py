"""Orchestrator: drives all five models through gen -> select (backfill) ->
para -> final on a pool of GPUs, one vLLM process per GPU.

Per model:  gen shards  ->  postprocess select --update-plan
            -> short cells?  yes: top-up gen (plan grew), select again
                             no:  para shards -> postprocess final
Resumable: every step skips finished work, so just rerun the same command.
A GPU is only used while nvidia-smi shows it (nearly) empty.

  nohup .venv/bin/python generation_v2/scripts/run_v2.py --gpus 2,3,4,5,6,7,8,9 \
      > generation_v2/logs/orchestrator.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PY = str(C.ROOT / ".venv" / "bin" / "python")
LOGS = C.GEN / "logs"


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def gpu_used_mib() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}


class Adopted:
    """A generate.py started by an earlier orchestrator that is still running."""
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
            return None
        except ProcessLookupError:
            return 0


def running_generators() -> list[tuple[int, int, tuple]]:
    """(pid, gpu, task) of generate.py processes already running (e.g. after a
    restart of this orchestrator), so they are adopted instead of duplicated."""
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        if "generate.py" not in line or "--stage" not in line:
            continue
        pid, *args = line.split()
        args = " ".join(args).split()
        def arg(k, d=None):
            return args[args.index(k) + 1] if k in args else d
        try:
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
            gpu = int(next(e for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")).split(b"=")[1])
        except Exception:
            continue
        found.append((int(pid), gpu, (arg("--stage"), arg("--model"), int(arg("--shard", 0)),
                                      int(arg("--nshards", 1)), int(arg("--sub", 0)),
                                      int(arg("--nsub", 1)))))
    return found


def post(stage: str, model: str, *extra) -> dict:
    r = subprocess.run([PY, str(C.SCRIPTS / "postprocess.py"), "--stage", stage,
                        "--models", model, *extra], capture_output=True, text=True)
    with open(LOGS / f"post_{model}.log", "a") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(f"postprocess {stage} {model} failed:\n{r.stderr[-2000:]}")
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpus", default="2,3,4,5,6,7,8,9")
    ap.add_argument("--models", default=",".join(C.MODELS))
    ap.add_argument("--gen-shards", type=int, default=4)
    ap.add_argument("--para-shards", type=int, default=3)
    ap.add_argument("--free-mib", type=int, default=1000, help="GPU counts as free below this")
    ap.add_argument("--gen-split", default="", help="e.g. granite3.3-8b=2: split each gen shard")
    ap.add_argument("--para-shards-for", default="", help="e.g. granite3.3-8b=8,falcon3-7b=4")
    a = ap.parse_args(argv)
    gpus = [int(g) for g in a.gpus.split(",")]
    models = a.models.split(",")
    env = dict(os.environ, HF_HOME="/tmp/hfcache", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")

    kv = lambda x: {k: int(v) for k, v in (p.split("=") for p in x.split(",") if p)}  # noqa: E731
    split, pshards = kv(a.gen_split), kv(a.para_shards_for)
    running: dict[int, tuple] = {}   # gpu -> (Popen, task, attempt)
    for pid, g, t in running_generators():
        running[g] = (Adopted(pid), t, 0)
        log(f"adopted pid={pid} gpu{g} {t}")
    adopted = {t[:4] for _, t, _ in running.values()}
    phase = {m: "gen" for m in models}
    queue: list[tuple] = []          # (stage, model, shard, nshards, sub, nsub)
    for s in range(a.gen_shards):    # round-robin over models
        for m in models:
            if ("gen", m, s, a.gen_shards) in adopted:
                continue
            n = split.get(m, 1)
            queue += [("gen", m, s, a.gen_shards, j, n) for j in range(n)]
    attempts: dict[tuple, int] = {}
    cooldown: dict[int, float] = {}
    topups = {m: 0 for m in models}

    def pending(m, stage):
        return any(t[0] == stage and t[1] == m for t in queue) or \
            any(t[0] == stage and t[1] == m for _, t, _ in running.values())

    log("start", dict(gpus=gpus, models=models))
    while True:
        # ---- reap finished tasks
        for g, (p, t, att) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[g]
            if rc != 0:
                try:
                    os.killpg(p.pid, signal.SIGKILL)       # orphaned EngineCore, if any
                except ProcessLookupError:
                    pass
                attempts[t] = att + 1
                log(f"FAIL gpu{g} {t} rc={rc} attempt={att + 1}")
                cooldown[g] = time.time() + 300
                if att + 1 < 3:
                    queue.insert(0, t)
                else:
                    log(f"GIVING UP {t}")
            else:
                log(f"done gpu{g} {t}")
        # ---- advance model phases
        for m in models:
            if phase[m] == "gen" and not pending(m, "gen"):
                try:
                    s = post("select", m, "--update-plan")
                except RuntimeError as e:
                    log(f"!! select {m} failed, model skipped: {str(e)[-300:]}")
                    phase[m] = "stuck"; continue
                short = s.get("short", {})
                log(f"select {m}: selected={s.get('selected')} short={short}")
                if not short:
                    phase[m] = "para"
                    k = pshards.get(m, a.para_shards)
                    for i in range(k):
                        queue.insert(0, ("para", m, i, k, 0, 1))
                elif topups[m] < 6:
                    topups[m] += 1
                    queue.insert(0, ("gen", m, 0, 1, 0, 1))
                else:
                    log(f"!! {m}: still short after {topups[m]} top-ups; stopping this model")
                    phase[m] = "stuck"
            elif phase[m] == "para" and not pending(m, "para"):
                try:
                    f = post("final", m)
                    log(f"final {m}: {f}")
                except RuntimeError as e:
                    log(f"!! final {m} failed, model skipped: {str(e)[-300:]}")
                    phase[m] = "stuck"; continue
                phase[m] = "done"
        if all(v in ("done", "stuck") for v in phase.values()) and not running:
            break
        # ---- launch on free GPUs
        if queue:
            used = gpu_used_mib()
            for g in gpus:
                if not queue:
                    break
                if g in running or cooldown.get(g, 0) > time.time() or used.get(g, 1e9) > a.free_mib:
                    continue
                t = queue.pop(0)
                stage, m, s, k, j, n = t
                part = f"-p{j}of{n}" if n > 1 else ""
                lf = open(LOGS / f"{stage}_{m}_s{s}of{k}{part}.log", "a")
                p = subprocess.Popen([PY, str(C.SCRIPTS / "generate.py"), "--model", m,
                                      "--stage", stage, "--shard", str(s), "--nshards", str(k),
                                      "--sub", str(j), "--nsub", str(n)],
                                     stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                                     env=dict(env, CUDA_VISIBLE_DEVICES=str(g)))
                running[g] = (p, t, attempts.get(t, 0))
                log(f"launch gpu{g} {t} pid={p.pid}")
                time.sleep(20)     # let it allocate before the next nvidia-smi check
        time.sleep(15)

    subprocess.run([PY, str(C.SCRIPTS / "postprocess.py"), "--stage", "merge"])
    log("ALL DONE", phase)


if __name__ == "__main__":
    main()
