"""LLM rationales for ARG (Hu et al., AAAI 2024): for every core article, the advisor LLM analyses the
news from two perspectives -- textual description and commonsense -- and ends with a judgment.

  CUDA_VISIBLE_DEVICES=0,1 python arg_rationales.py [--generators a,b]

Cache: results/arg_rationales.parquet keyed by sha1(text), so new generators only add rows.
The advisor (Qwen2.5-14B-Instruct) is not one of the corpus generators.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_common as D  # noqa: E402

ADVISOR = "Qwen/Qwen2.5-14B-Instruct"
CACHE = D.RES / "arg_rationales.parquet"
PERSPECTIVE = {
    "td": "its textual description (writing style, wording, emotional tone and structure)",
    "cs": "commonsense and world knowledge (whether the events, claims and details are plausible and "
          "consistent with what is known)",
}
PROMPT = ("Analyze the following news article from the perspective of {p}, and judge whether it is real "
          "news or fake news. Give a brief rationale of at most 80 words, then end with a final line "
          "'Judgment: real' or 'Judgment: fake'.\n\nTitle: {title}\n\n{body}")
_J = re.compile(r"judg(?:e)?ment\W*(real|fake)", re.I)


def key(t: str) -> str:
    return hashlib.sha1(t.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generators", default=None)
    ap.add_argument("--para", action="store_true", help="also the paraphrased test bodies")
    a = ap.parse_args()
    df = D.load()
    if a.generators:
        df = df[df.generator.isin(a.generators.split(","))]
    items = {key(t): (ti, b) for t, ti, b in zip(df.text, df.Title, df.Body)}
    if a.para:
        te = df[(df.split == "test") & df.Modified]
        items.update({key(t): (ti, b) for t, ti, b in zip(te.text_para, te.Title, te.Body_para)})
    done = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["key"])
    have = set(done.key)
    todo = [k for k in items if k not in have]
    print(f"{len(items)} articles, {len(todo)} to do", flush=True)
    if not todo:
        return
    import torch
    from vllm import LLM, SamplingParams
    llm = LLM(model=ADVISOR, dtype="float16", tensor_parallel_size=torch.cuda.device_count(),
              max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=200, temperature=0.0)
    for s in range(0, len(todo), 2000):
        ks = todo[s:s + 2000]
        rows = {k: dict(key=k) for k in ks}
        for pk, pdesc in PERSPECTIVE.items():
            convs = []
            for k in ks:
                ti, b = items[k]
                b = tok.decode(tok(b, add_special_tokens=False)["input_ids"][:2500])
                convs.append([{"role": "user", "content": PROMPT.format(p=pdesc, title=ti, body=b)}])
            outs = llm.chat(convs, sp, use_tqdm=False)
            for k, o in zip(ks, outs):
                t = o.outputs[0].text.strip()
                m = _J.findall(t)
                rows[k][f"{pk}_rationale"] = _J.sub("", t).strip()
                rows[k][f"{pk}_judgment"] = m[-1].lower() if m else "unknown"
        new = pd.DataFrame(list(rows.values()))
        done = pd.concat([done, new], ignore_index=True)
        done.to_parquet(CACHE, index=False)
        print(f"  {s + len(ks)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
