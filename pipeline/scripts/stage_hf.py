"""Stage the public Hugging Face release (v1.0) in publish/hf/.

v1.0 holds the eleven generators produced in this project only: the gpt-3.5 sub-corpus of the source
study and the human-written articles are not redistributed (decision 2026-12-13).

publish/hf/
  README.md                 dataset card (kept by hand in publish/hf/, not overwritten here)
  mgfake.parquet            every released article (11 generators x 18,968), cleaned, with metadata
  mgfake_core.parquet       benchmark core: first 250 accepted jobs per generator x domain x veracity
  raw/<generator>.jsonl.gz  verbatim outputs of every draw, incl. refusals        (hard links)
  paper_layout/<generator>/{original_data,50__paraphrased_data}/ai_<domain>_news.xlsx   (hard links)
  croissant.json            Croissant 1.0 metadata (make_croissant.py --release publish/hf)
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402

EXCLUDE = {"chatgpt-3.5", "human"}
OUT = W.BASE / "publish" / "hf"


def link_tree(src: Path, dst: Path):
    for p in src.rglob("*"):
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            if q.exists():
                q.unlink()
            os.link(p, q)


def main():
    rel = W.RELEASE
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("mgfake.parquet", "mgfake_core.parquet"):
        df = pd.read_parquet(rel / f)
        df = df[~df.generator.isin(EXCLUDE)].reset_index(drop=True)
        df.to_parquet(OUT / f, index=False)
        print(f, len(df), df.generator.nunique(), "generators")
    for sub in ("raw", "paper_layout"):
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
    for p in sorted((rel / "raw").glob("*.jsonl.gz")):
        if p.name.split(".jsonl")[0] not in EXCLUDE:
            (OUT / "raw").mkdir(exist_ok=True)
            os.link(p, OUT / "raw" / p.name)
    for d in sorted((rel / "paper_layout").iterdir()):
        if d.name not in EXCLUDE:
            link_tree(d, OUT / "paper_layout" / d.name)
    print("staged", OUT)


if __name__ == "__main__":
    main()
