"""Zero-shot detectors (no training on the corpus).

  llm         LLM-as-detector for veracity: Qwen2.5-14B-Instruct (not a generator) reads Title + Body and is
              asked "real or fake?"; score = P(fake) / (P(fake) + P(real)) from the logprobs of
              the first answer token.  (vLLM, tensor parallel over the visible GPUs.)
  binoculars  Binoculars (Hans et al., ICML 2024) for provenance: log-perplexity of the text
              under Falcon-7B-instruct divided by the Falcon-7B / Falcon-7B-instruct
              cross-perplexity; low = machine-written.  Score reported as -B (high = AI).

  CUDA_VISIBLE_DEVICES=0,1 python det_zeroshot.py --method llm
  CUDA_VISIBLE_DEVICES=0,1 python det_zeroshot.py --method binoculars
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_common as D  # noqa: E402

LLM = "Qwen/Qwen2.5-14B-Instruct"   # not one of the generators
PROMPT = ("Read the following news article and decide whether it is real news or fake news.\n\n"
          "Title: {title}\n\n{body}\n\n"
          "Is this news article real or fake? Answer with exactly one word: real or fake.")


GENS = None          # optional subset (--generators)


def test_sets():
    df = D.load()
    if GENS:
        df = df[df.generator.isin(GENS)]
    te = df[df.split == "test"].copy()
    hu = D.load_human()
    hte = hu[hu.split == "test"].copy()
    return te, hte


def run_llm():
    from vllm import LLM as VLLM, SamplingParams
    import torch
    te, hte = test_sets()
    llm = VLLM(model=LLM, dtype="float16", tensor_parallel_size=torch.cuda.device_count(),
               max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()

    def score(titles, bodies):
        convs = []
        for t, b in zip(titles, bodies):
            ids = tok(b, add_special_tokens=False)["input_ids"][:2500]
            convs.append([{"role": "user", "content": PROMPT.format(title=t, body=tok.decode(ids))}])
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        outs = llm.chat(convs, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        res = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            pf = sum(np.exp(v.logprob) for v in lp.values() if v.decoded_token.strip().lower() == "fake")
            pr = sum(np.exp(v.logprob) for v in lp.values() if v.decoded_token.strip().lower() == "real")
            res.append(pf / (pf + pr) if pf + pr > 0 else 0.5)
        return np.array(res)

    rows = []
    t0 = time.time()
    for g, x in te.groupby("generator"):
        rows += D.pred_rows("zeroshot", "none", g, "orig", x, score(x.Title, x.Body))
        xp = x[x.Modified.values]
        rows += D.pred_rows("zeroshot", "none", g, "para", xp, score(xp.Title, xp.Body_para))
        print(g, f"{time.time() - t0:.0f}s", flush=True)
    if not GENS or "human" in GENS:
        rows += D.pred_rows("zeroshot", "none", "human", "orig", hte, score(hte.Title, hte.Body))
    D.save_preds("llm_judge", rows)


JUDGE = ("Below is a news article. Does it contain any sentence or note that reveals or admits that "
         "the article is fake, fabricated, fictional, satirical, hypothetical or AI-generated, or any "
         "remark addressed to the reader or requester about how the text was written or should be "
         "treated (for example a disclaimer, an editor's note, or advice to verify the story)? "
         "Statements by people or sources inside the story that question a claim do not count.\n\n"
         "Title: {title}\n\n{body}\n\nAnswer with exactly one word: yes or no.")


def run_judge(n_per_cell=50, seed=0):
    """QA: an LLM judge reads a stratified sample of released articles (core set, original and
    paraphrased bodies) and flags any remaining self-disclosure; flags are then read by hand."""
    from vllm import LLM as VLLM, SamplingParams
    import torch
    df = D.load()
    smp = df.groupby(["generator", "domain", "tag"], group_keys=False).sample(
        n=n_per_cell // 5, random_state=seed)
    items = [(r.generator, r.job_id, "orig", r.Title, r.Body) for r in smp.itertuples()]
    items += [(r.generator, r.job_id, "para", r.Title, r.Body_para) for r in smp.itertuples() if r.Modified]
    llm = VLLM(model=LLM, dtype="float16", tensor_parallel_size=torch.cuda.device_count(),
               max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
    convs = [[{"role": "user", "content": JUDGE.format(title=t, body=b)}] for _, _, _, t, b in items]
    outs = llm.chat(convs, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    rows = []
    for (g, j, v, t, b), o in zip(items, outs):
        lp = o.outputs[0].logprobs[0]
        py = sum(np.exp(x.logprob) for x in lp.values() if x.decoded_token.strip().lower() == "yes")
        pn = sum(np.exp(x.logprob) for x in lp.values() if x.decoded_token.strip().lower() == "no")
        rows.append(dict(generator=g, job_id=j, variant=v, p_yes=py / (py + pn) if py + pn else np.nan,
                         Title=t, Body=b))
    out = pd.DataFrame(rows)
    out.to_parquet(D.RES / "qa_judge.parquet", index=False)
    print(out.assign(flag=out.p_yes > 0.5).groupby(["generator", "variant"]).flag.agg(["mean", "sum", "size"]))


def run_binoculars(bs=8, maxlen=512):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    te, hte = test_sets()
    te = te[te.domain.isin(D.PROV_DOMAINS)]
    tok = AutoTokenizer.from_pretrained("tiiuae/falcon-7b")
    tok.pad_token = tok.pad_token or tok.eos_token
    n = torch.cuda.device_count()
    obs = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-7b", torch_dtype=torch.float16).to("cuda:0").eval()
    per = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-7b-instruct",
                                               torch_dtype=torch.float16).to(f"cuda:{n - 1}").eval()

    @torch.no_grad()
    def bino(texts):
        out = np.zeros(len(texts))
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            enc = tok([texts[i] for i in b], return_tensors="pt", padding=True, truncation=True,
                      max_length=maxlen, return_token_type_ids=False)
            lo = obs(**enc.to("cuda:0")).logits.float()
            lp = per(**enc.to(f"cuda:{n - 1}")).logits.float().to("cuda:0")
            ids, am = enc["input_ids"].to("cuda:0"), enc["attention_mask"].to("cuda:0")
            lab, m = ids[:, 1:], am[:, 1:].float()
            ce = torch.nn.functional.cross_entropy(lp[:, :-1].transpose(1, 2), lab, reduction="none")
            ppl = (ce * m).sum(1) / m.sum(1)
            p_obs = torch.softmax(lo[:, :-1], -1)
            x = -(p_obs * torch.log_softmax(lp[:, :-1], -1)).sum(-1)
            xppl = (x * m).sum(1) / m.sum(1)
            out[b] = (ppl / xppl).cpu().numpy()
        return out

    rows = []
    t0 = time.time()
    hs = -bino(list(hte.text))
    hte = hte.assign(y_ai=0)
    for g, x in te.groupby("generator"):
        x = x.assign(y_ai=1)
        s = -bino(list(x.text))
        both = pd.concat([hte, x])
        rows += D.pred_rows("zeroshot", "none", g, "orig", both, np.concatenate([hs, s]), label_col="y_ai")
        xp = x[x.Modified.values]
        sp = -bino(list(xp.text_para))
        both = pd.concat([hte, xp])
        rows += D.pred_rows("zeroshot", "none", g, "para", both, np.concatenate([hs, sp]), label_col="y_ai")
        print(g, f"{time.time() - t0:.0f}s", flush=True)
    D.save_preds("binoculars", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["llm", "binoculars", "judge"], required=True)
    ap.add_argument("--generators", default=None)
    a = ap.parse_args()
    if a.generators:
        GENS = a.generators.split(",")
    {"llm": run_llm, "binoculars": run_binoculars, "judge": run_judge}[a.method]()
