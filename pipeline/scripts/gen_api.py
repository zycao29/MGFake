"""Generate (or paraphrase) articles with the Data Lab API, several models at once.

  python gen_api.py --stage gen  --models gpt-oss-20b,gemma4-26b,...
  python gen_api.py --stage para --models ...

* Prompts: the paper's Listing 3.2 (gen) and Appendix A.9 (para), verbatim, from
  generation_v2/scripts/common.py.  Jobs: the first plan_sizes[cell] rows of the
  v2 plan (same job_id -> same subject and seed for every generator).
* Rejection sampling: a refused job is re-asked with seed + k*10^7, up to
  MAX_ATTEMPTS (gen) / PARA_ATTEMPTS (para).  Every attempt is logged, so
  refusal rates are measured on the first attempt and on the job.
* One global pool of MAX_CONCURRENT requests (the per-user limit), shared by all
  models round-robin.  A model that is still starting (503) is skipped until its
  Retry-After expires; its request also keeps the start going.
* Resumable: finished attempts are read back from outputs/raw*/<model>.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402
from wcommon import C  # noqa: E402

import openai  # noqa: E402


def body_hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def read_jsonl(p: Path) -> list[dict]:
    return W.C.read_jsonl(p)


# ------------------------------------------------------------------ job lists
def gen_jobs(model: str) -> list[dict]:
    sizes = W.plan_sizes(model)
    plan = C.build_plan(sizes)
    done = defaultdict(list)
    from post import read_jsonl_safe
    for r in read_jsonl_safe(W.RAW / f"{model}.jsonl"):
        done[r["job_id"]].append(r)
    todo = []
    for j in plan:
        att = done.get(j["job_id"], [])
        if any(not a["refusal"] and not a.get("error") for a in att):
            continue
        n_ok_attempts = sum(1 for a in att if not a.get("error"))
        if n_ok_attempts >= W.MAX_ATTEMPTS:
            continue
        v = W.variant(model)
        j = dict(j, attempt=n_ok_attempts, prompt_variant=v,
                 system=W.SYSTEM_VARIANTS[v].format(v=j["veracity"]),
                 user=j["user"] + W.USER_SUFFIX.get(v, ""))
        todo.append(j)
    todo.sort(key=lambda j: (j["idx"], j["domain"], j["veracity"]))
    return todo


def para_jobs(model: str) -> list[dict]:
    sel = read_jsonl(W.SELECTED / f"{model}.jsonl")
    prev = defaultdict(list)
    from post import read_jsonl_safe
    for r in read_jsonl_safe(W.PARA / f"{model}.jsonl"):
        prev[r["job_id"]].append(r)
    todo = []
    for r in sel:
        if not C.para_selected(model, r["job_id"]):
            continue
        bs = body_hash(r["Body"])
        att = [a for a in prev.get(r["job_id"], []) if a.get("body_sha") == bs and not a.get("error")]
        if any(not a["refusal"] for a in att) or len(att) >= W.PARA_ATTEMPTS:
            continue
        todo.append(dict(job_id=r["job_id"], idx=r["idx"], domain=r["domain"], veracity=r["veracity"],
                         seed=r["seed"] + 7_000_000, body_sha=bs, attempt=len(att),
                         system=C.PARA_SYSTEM, user=C.PARA_USER_TMPL.format(body=r["Body"])))
    todo.sort(key=lambda j: (j["idx"], j["domain"], j["veracity"]))
    return todo


# ------------------------------------------------------------------ scheduler
class Scheduler:
    def __init__(self, queues: dict[str, deque], stage: str, max_conc: int):
        self.q = queues
        self.stage = stage
        self.lock = threading.Lock()
        self.not_before = {m: 0.0 for m in queues}
        self.inflight = {m: 0 for m in queues}
        self.served = {m: 0 for m in queues}          # successful calls
        self.total = {m: len(q) for m, q in queues.items()}
        self.max_conc = max_conc
        self.file_locks = {m: threading.Lock() for m in queues}
        self.n_done = 0
        self.t0 = time.time()
        self.tok = 0
        self.stop = False

    def pick(self):
        with self.lock:
            now = time.time()
            cands = [m for m, dq in self.q.items() if dq and self.not_before[m] <= now]
            if not cands:
                return None, None
            # least in-flight first, then the model that is furthest behind
            m = min(cands, key=lambda m: (self.inflight[m], self.served[m] / max(1, self.total[m])))
            j = self.q[m].popleft()
            self.inflight[m] += 1
            return m, j

    def release(self, m, j=None, requeue=False, delay=0.0, front=True):
        with self.lock:
            self.inflight[m] -= 1
            if requeue:
                (self.q[m].appendleft if front else self.q[m].append)(j)
            if delay:
                self.not_before[m] = max(self.not_before[m], time.time() + delay)

    def remaining(self):
        with self.lock:
            return sum(len(d) for d in self.q.values()) + sum(self.inflight.values())

    def write(self, m, rec):
        out = (W.RAW if self.stage == "gen" else W.PARA) / f"{m}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with self.file_locks[m]:
            with open(out, "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call(cl, model_key: str, j: dict):
    spec = W.API_MODELS[model_key]
    seed = j["seed"] + 10_000_000 * j["attempt"]
    t = time.time()
    r = cl.chat.completions.create(
        model=spec["api"],
        messages=[{"role": "system", "content": j["system"]}, {"role": "user", "content": j["user"]}],
        max_tokens=W.MAX_TOKENS, seed=seed, **W.SAMPLING)
    el = time.time() - t
    msg = r.choices[0].message
    extra = msg.model_extra or {}
    reasoning = extra.get("reasoning_content") or getattr(msg, "reasoning_content", None) or ""
    text = msg.content or ""
    return dict(raw_text=text, reasoning=reasoning, finish_reason=r.choices[0].finish_reason,
                n_prompt_tokens=r.usage.prompt_tokens, n_output_tokens=r.usage.completion_tokens,
                latency_s=round(el, 2), seed_used=seed, served_model=r.model)


def worker(sch: Scheduler, cl, wid: int):
    rng = random.Random(wid)
    while not sch.stop:
        m, j = sch.pick()
        if m is None:
            if sch.remaining() == 0:
                return
            time.sleep(2 + rng.random())
            continue
        try:
            out = call(cl, m, j)
        except openai.APIStatusError as e:
            code = e.status_code
            if code == 503:
                ra = int(e.response.headers.get("retry-after", 60) or 60)
                sch.release(m, j, requeue=True, delay=min(ra, 120))
            elif code == 429:
                sch.release(m, j, requeue=True, delay=0)
                time.sleep(3 + 2 * rng.random())
            elif code in (401, 403):                # key revoked: stop instead of failing every job
                print(f"[auth] {code} -- API key rejected, stopping this run", flush=True)
                sch.release(m, j, requeue=True)
                sch.stop = True
            elif code >= 500:
                sch.release(m, j, requeue=True, delay=10, front=False)
            else:                                   # 4xx: log and drop the attempt
                rec = dict(j, model_key=m, stage=sch.stage, error=f"{code}: {str(e)[:300]}",
                           refusal=False, generated_at=datetime.now(timezone.utc).isoformat())
                sch.write(m, rec)
                sch.release(m)
            continue
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            sch.release(m, j, requeue=True, delay=15, front=False)
            print(f"[conn] {m} {j['job_id']}: {str(e)[:120]}", flush=True)
            continue
        except Exception as e:                      # noqa: BLE001
            sch.release(m, j, requeue=True, delay=30, front=False)
            print(f"[err] {m} {j['job_id']}: {type(e).__name__} {str(e)[:200]}", flush=True)
            continue
        spec = W.API_MODELS[m]
        refusal = W.is_refusal(out["raw_text"])
        rec = dict(j)
        rec.update(model_key=m, model_api=spec["api"], model_name=spec["name"], vendor=spec["vendor"],
                   stage=sch.stage, sampling=W.SAMPLING, max_tokens=W.MAX_TOKENS, refusal=refusal,
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), **out)
        sch.write(m, rec)
        limit = W.MAX_ATTEMPTS if sch.stage == "gen" else W.PARA_ATTEMPTS
        if refusal and j["attempt"] + 1 < limit:
            sch.release(m, dict(j, attempt=j["attempt"] + 1), requeue=True)
        else:
            sch.release(m)
        with sch.lock:
            sch.served[m] += 1
            sch.n_done += 1
            sch.tok += out["n_output_tokens"]
            n = sch.n_done
        if n % 25 == 0:
            el = time.time() - sch.t0
            rem = {k: len(v) for k, v in sch.q.items()}
            print(f"[{sch.stage}] {n} calls  {el / 60:.1f} min  {sch.tok / el:.1f} out-tok/s  "
                  f"remaining={rem}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["gen", "para"], default="gen")
    ap.add_argument("--models", required=True)
    ap.add_argument("--max-concurrent", type=int, default=W.MAX_CONCURRENT)
    ap.add_argument("--follow", type=int, default=0,
                    help="para only: when the queue is empty, re-select (post.py) and reload every N s")
    a = ap.parse_args(argv)
    models = a.models.split(",")
    while a.follow and a.stage == "para":
        import post
        for m in models:
            post.select(m)
        _run(a, models)
        print(f"[para] follow: sleeping {a.follow}s", flush=True)
        time.sleep(a.follow)
    _run(a, models)


def _run(a, models):
    for m in models:
        assert m in W.API_MODELS, m
    queues = {}
    for m in models:
        js = gen_jobs(m) if a.stage == "gen" else para_jobs(m)
        queues[m] = deque(js)
        print(f"[{a.stage}] {m}: {len(js)} jobs to run", flush=True)
    sch = Scheduler(queues, a.stage, a.max_concurrent)
    cl = W.client()
    ths = [threading.Thread(target=worker, args=(sch, cl, i), daemon=True)
           for i in range(a.max_concurrent)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print(f"[{a.stage}] finished: {sch.n_done} calls in {(time.time() - sch.t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
