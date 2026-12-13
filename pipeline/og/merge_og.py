"""Merge OrangeGrid output back into the lab copy (append-only, idempotent).

  bash og/pull_og.sh            # rsync the cluster's outputs into og/pulled/ (lab files untouched)
  python og/merge_og.py [--models ...] [--dry]

For every model and for raw/ and raw_paraphrase/: rows whose `server` starts with "orangegrid"
and that are not yet in the lab file (key: job_id, attempt, stage, seed_used, server, body_sha, generated_at) are appended
to outputs/<dir>/<model>.jsonl.  A longer cluster plan (outputs/plan_sizes/<model>.json, written by
`post.py select --update-plan` on the cluster) replaces the lab one.  Then run
`python scripts/post.py select --models ...` (and `final` once the model is complete) as usual.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

OG = Path(__file__).resolve().parent
sys.path.insert(0, str(OG.parent / "scripts"))
import wcommon as W  # noqa: E402
from post import read_jsonl_safe  # noqa: E402

MODELS = ["gpt-oss-20b", "gemma4-26b", "qwen3.6-35b", "qwen4-35b"]
PULLED = OG / "pulled" / "outputs"


def key(r):
    # body_sha + generated_at: a paraphrase-fill run re-asks attempt 0 of a job for a different
    # (API-selected) body with the same seed, so job/attempt/seed/server alone collide
    return (r["job_id"], r.get("attempt"), r.get("stage"), r.get("seed_used"), r.get("server"),
            r.get("body_sha"), r.get("generated_at"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    for m in a.models.split(","):
        for sub, lab_dir in (("raw", W.RAW), ("raw_paraphrase", W.PARA)):
            src = PULLED / sub / f"{m}.jsonl"
            if not src.exists():
                continue
            dst = lab_dir / f"{m}.jsonl"
            have = {key(r) for r in read_jsonl_safe(dst) if str(r.get("server", "")).startswith("orangegrid")}
            new = [r for r in read_jsonl_safe(src)
                   if str(r.get("server", "")).startswith("orangegrid") and key(r) not in have]
            ok = sum(1 for r in new if not r.get("error"))
            print(f"{m} {sub}: +{len(new)} rows ({ok} without error)")
            if new and not a.dry:
                # one write() per file: ext4 holds the inode lock for the whole call, so the API
                # generators appending to the same file cannot interleave inside our rows
                data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new).encode()
                fd = os.open(dst, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    n = os.write(fd, data)
                    while n < len(data):
                        n += os.write(fd, data[n:])
                finally:
                    os.close(fd)
        ps = PULLED / "plan_sizes" / f"{m}.json"
        if ps.exists():
            new_p = json.loads(ps.read_text())
            old_p = W.plan_sizes(m)
            if sum(new_p.values()) > sum(old_p.values()):
                print(f"{m} plan_sizes: {sum(old_p.values())} -> {sum(new_p.values())}")
                if not a.dry:
                    W.PLAN_SIZES.mkdir(parents=True, exist_ok=True)
                    (W.PLAN_SIZES / f"{m}.json").write_text(json.dumps(new_p, indent=1))


if __name__ == "__main__":
    main()
