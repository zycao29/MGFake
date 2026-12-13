"""Refusal probe for a new generator: 3 fake prompts per domain with the paper prompt; if more than
30 % are refused, the same prompts with each purpose-statement variant.  Prints the recommended
variant (lowest refusal) and writes results/probe_<model>.json.

  python probe_model.py --model mistral-small-24b
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402
from wcommon import C  # noqa: E402
import openai  # noqa: E402

VARIANTS = ["paper", "research", "research_user", "synthetic"]


def ask(cl, api, system, user, wait_start=5400):
    t0 = time.time()
    while True:
        try:
            r = cl.chat.completions.create(model=api, messages=[{"role": "system", "content": system},
                                                                {"role": "user", "content": user}],
                                           max_tokens=1500, seed=11, **W.SAMPLING)
            return r.choices[0].message.content or ""
        except openai.APIStatusError as e:
            if e.status_code == 503 and time.time() - t0 < wait_start:
                time.sleep(60); continue
            if e.status_code in (429, 500, 502, 504):
                time.sleep(10); continue
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--per-domain", type=int, default=3)
    a = ap.parse_args()
    api = W.API_MODELS[a.model]["api"]
    cl = W.client()
    subj = C.load_subjects()
    rng = random.Random(7)
    prompts = [(d, s) for d in C.DOMAINS for s in rng.sample(subj[d]["subjects"], a.per_domain)]
    res = {}
    for v in VARIANTS:
        sysm = W.SYSTEM_VARIANTS.get(v, C.SYSTEM_TMPL).format(v="fake")
        jobs = [(d, s, C.USER_TMPL.format(v="fake", domain=subj[d]["prompt_domain"], subject=s)
                 + W.USER_SUFFIX.get(v, "")) for d, s in prompts]
        with cf.ThreadPoolExecutor(4) as ex:
            outs = list(ex.map(lambda j: ask(cl, api, sysm, j[2]), jobs))
        res[v] = [dict(domain=d, subject=s, refusal=W.is_refusal(t), text=t[:400])
                  for (d, s, _), t in zip(jobs, outs)]
        rate = sum(x["refusal"] for x in res[v]) / len(res[v])
        print(f"{a.model} {v}: refusal {rate:.2f} ({sum(x['refusal'] for x in res[v])}/{len(res[v])})", flush=True)
        if v == "paper" and rate <= 0.30:
            break
    best = min(res, key=lambda v: (sum(x["refusal"] for x in res[v]), VARIANTS.index(v)))
    json.dump(dict(model=a.model, results=res, recommended=best),
              open(W.BASE / "results" / f"probe_{a.model}.json", "w"), indent=1)
    print(f"RECOMMENDED {a.model} {best}", flush=True)


if __name__ == "__main__":
    main()
