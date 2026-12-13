"""Independent check of the regex audit: an LLM reads a stratified random sample
of released articles and flags any remaining meta statement.  Flags are then
read by hand (results/QA_judge_flags.csv, column `verdict`).

  CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 .venv/bin/python generation_v2/scripts/qa_judge.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

JUDGE = "Qwen/Qwen3-8B"
SYSTEM = "You are a meticulous data-quality auditor for a news-article dataset."
PROMPT = """Answer YES if the article below contains ANY of the following, otherwise NO:
(a) a statement about the article itself, e.g. that it is fictional, fake, satirical, hypothetical or made up, or that it is true, real, verified or fact-checked;
(b) a disclaimer, note or message addressed to the reader or to whoever requested the article (e.g. "Note:", "Disclaimer:", "I hope this helps");
(c) a person, organisation or place explicitly labelled as fictional or fictitious;
(d) a list of sources, references, related stories or hashtags appended after the article;
(e) an unfilled template placeholder such as [date], [Name] or XYZ.
Reporting events, quoting people, or saying inside the story that some claim is false or a rumour does NOT count.
Format: first line YES or NO. If YES, second line: the exact offending phrase.

Headline: {title}

Body:
{body}"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=250, help="per model x Tag x version")
    ap.add_argument("--versions", default="original,paraphrased")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--seed", type=int, default=11, help="sampling seed (use a new one for a fresh sample)")
    a = ap.parse_args(argv)
    fr = []
    for m in C.MODELS:
        sel = C.read_jsonl(C.SELECTED / f"{m}.jsonl")
        if "original" in a.versions:
            fr.append(pd.DataFrame(dict(model=m, version="original_data", Topic=[r["domain"] for r in sel],
                                        Tag=[r["tag"] for r in sel], Job_ID=[r["job_id"] for r in sel],
                                        Title=[r["Title"] for r in sel], Body=[r["Body"] for r in sel])))
        if "paraphrased" in a.versions:
            pp = {r["job_id"]: r for r in C.read_jsonl(C.OUT / "parsed_paraphrase" / f"{m}.jsonl")
                  if r["Modified"]}
            rs = [r for r in sel if r["job_id"] in pp]
            fr.append(pd.DataFrame(dict(model=m, version="50__paraphrased_data",
                                        Topic=[r["domain"] for r in rs], Tag=[r["tag"] for r in rs],
                                        Job_ID=[r["job_id"] for r in rs], Title=[r["Title"] for r in rs],
                                        Body=[pp[r["job_id"]]["Body_paraphrased"] for r in rs])))
    pool = pd.concat(fr, ignore_index=True)
    samp = pd.concat([g.sample(min(a.n, len(g)), random_state=a.seed)
                      for _, g in pool.groupby(["model", "version", "Tag"])], ignore_index=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.92, max_model_len=4096,
              seed=C.BASE_SEED)
    convs = [[{"role": "system", "content": SYSTEM},
              {"role": "user", "content": PROMPT.format(title=t, body=b)}]
             for t, b in zip(samp.Title, samp.Body)]
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=60), use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    txt = [o.outputs[0].text.strip() for o in outs]
    samp["judge"] = [t.splitlines()[0].strip().upper().startswith("YES") if t else False for t in txt]
    samp["judge_phrase"] = [("\n".join(t.splitlines()[1:])).strip() for t in txt]
    res = C.GEN / "results"
    res.mkdir(parents=True, exist_ok=True)
    keep = ["model", "version", "Topic", "Tag", "Job_ID", "judge", "judge_phrase", "Title", "Body"]
    samp[keep].to_csv(res / f"QA_judge_sample{a.tag}.csv", index=False)
    samp[samp.judge][keep].assign(verdict="").to_csv(res / f"QA_judge_flags{a.tag}.csv", index=False)
    print(samp.groupby(["model", "version", "Tag"]).judge.agg(["mean", "sum", "size"]))


if __name__ == "__main__":
    main()
