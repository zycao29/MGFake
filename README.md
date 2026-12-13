# MGFake

Code for **MGFake (Multi-Generator Fake news corpus)**: AI-written true and fake news articles from
eleven open-weight LLMs (208,648 articles, 101,762 paired paraphrases). All the models answer one shared
prompt manifest. The pipeline adds refusal-aware rejection sampling, minimal-intervention leakage control,
and a five-detector benchmark.

* **Data:** https://huggingface.co/datasets/zycaodata/MGFake
* **License:** code MIT; data CC BY 4.0, also subject to the generating models' terms (see the dataset card).

## Layout

```
generation_v2/   job manifest, prompts, subject lists, 7-8B generation, parsing and cleaning
pipeline/
  scripts/       generation (gen_api.py, gen_local.py), leakage control (clean2.py),
                 selection (post.py), corpus build and release, detectors (det_*.py)
  og/            batch runs on an HTCondor GPU cluster
```

## Setup

```bash
pip install -r requirements.txt
```

## Generate articles

Any OpenAI-compatible server works, e.g. `vllm serve <model>`:

```bash
export MGFAKE_API_BASE=http://localhost:8000/v1 MGFAKE_API_KEY=<key>
python pipeline/scripts/gen_api.py --stage gen  --models <model>   # articles
python pipeline/scripts/post.py select --update-plan               # replace rejected jobs, then rerun gen
python pipeline/scripts/gen_api.py --stage para --models <model>   # paraphrases
python pipeline/scripts/post.py final                              # cleaned, selected corpus
```

Models are listed in `pipeline/scripts/wcommon.py`. A `job_id` (e.g. `politics-fake-00042`) fixes the
domain, subject, prompted veracity and seed, and is the same request for every model.

## Run the detectors

```bash
python pipeline/scripts/det_tfidf.py
python pipeline/scripts/det_plm.py --model mdfend
python pipeline/scripts/arg_rationales.py && python pipeline/scripts/det_arg.py
python pipeline/scripts/det_zeroshot.py --method llm
python pipeline/scripts/det_metrics.py
```

## Citation

