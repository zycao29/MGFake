"""Fine-tuned detectors on RoBERTa-base.

  roberta  RoBERTa-base sequence classifier, fully fine-tuned (the standard PLM detector).
  mdfend   MDFEND (Nan et al., CIKM 2021), multi-domain fake news detection: RoBERTa token
           features (only the last layer trainable) -> 5 TextCNN experts mixed by a gate
           conditioned on a learned domain embedding and an attention-pooled text vector.

  CUDA_VISIBLE_DEVICES=0 python det_plm.py --model roberta --tasks veracity --protocols in,chatgpt
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_common as D  # noqa: E402

ENC = "FacebookAI/roberta-base"
MAXLEN = int(os.environ.get("MAXLEN", 512))
DOMAINS = ["politics", "health_and_medicine", "entertainment_and_celebrities",
           "science_and_technology", "financial_and_economic"]
TRAIN_CAP = int(os.environ.get("TRAIN_CAP", 10_000))         # per run; larger pools are subsampled (stratified by generator x label)


# ------------------------------------------------------------------ MDFEND
class MaskAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)

    def forward(self, x, mask):
        s = self.lin(x).squeeze(-1).masked_fill(mask == 0, -1e4)
        a = torch.softmax(s, dim=-1).unsqueeze(1)
        return torch.bmm(a, x).squeeze(1)


class CNNExtractor(nn.Module):
    def __init__(self, d, kernels=(1, 2, 3, 5, 10), nf=64):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(d, nf, k) for k in kernels])

    def forward(self, x):
        x = x.transpose(1, 2)
        return torch.cat([torch.max(c(x), dim=-1).values for c in self.convs], dim=1)


class MDFEND(nn.Module):
    def __init__(self, enc, n_dom=5, d=768, n_exp=5, nf=64, kernels=(1, 2, 3, 5, 10), mlp=384, drop=0.2):
        super().__init__()
        self.bert = enc
        for n, p in self.bert.named_parameters():
            p.requires_grad = n.startswith("encoder.layer.11")
        self.dom = nn.Embedding(n_dom, d)
        self.att = MaskAttention(d)
        self.experts = nn.ModuleList([CNNExtractor(d, kernels, nf) for _ in range(n_exp)])
        self.gate = nn.Sequential(nn.Linear(2 * d, mlp), nn.ReLU(), nn.Linear(mlp, n_exp), nn.Softmax(dim=1))
        fd = nf * len(kernels)
        self.cls = nn.Sequential(nn.Linear(fd, mlp), nn.BatchNorm1d(mlp), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(mlp, 1))

    def forward(self, ids, mask, dom):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        g = self.gate(torch.cat([self.dom(dom), self.att(h, mask)], dim=-1))
        z = sum(e(h) * g[:, i:i + 1] for i, e in enumerate(self.experts))
        return self.cls(z).squeeze(-1)


class RobertaCls(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.bert = enc
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, 768), nn.Tanh(), nn.Dropout(0.1),
                                  nn.Linear(768, 1))

    def forward(self, ids, mask, dom):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)


# ------------------------------------------------------------------ train / predict
class Runner:
    def __init__(self, kind: str):
        from transformers import AutoModel, AutoTokenizer
        self.kind = kind
        self.tok = AutoTokenizer.from_pretrained(ENC)
        self.AutoModel = AutoModel
        self.dev = torch.device(os.environ.get("DEVICE", "cuda"))
        self.cfg = dict(roberta=dict(epochs=2, bs=16, lr=2e-5, head_lr=2e-5),
                        mdfend=dict(epochs=3, bs=32, lr=2e-5, head_lr=5e-4))[kind]

    def encode(self, texts):
        e = self.tok(list(texts), truncation=True, max_length=MAXLEN, padding=False)
        return e["input_ids"]

    def batches(self, ids, doms, ys, bs, shuffle, seed=0):
        order = np.arange(len(ids))
        if shuffle:
            np.random.RandomState(seed).shuffle(order)
        else:                                   # length-sorted for fast inference
            order = np.argsort([len(x) for x in ids])
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            L = max(len(ids[i]) for i in b)
            pad = self.tok.pad_token_id
            x = torch.full((len(b), L), pad, dtype=torch.long)
            m = torch.zeros((len(b), L), dtype=torch.long)
            for k, i in enumerate(b):
                x[k, :len(ids[i])] = torch.tensor(ids[i])
                m[k, :len(ids[i])] = 1
            yield b, x.to(self.dev), m.to(self.dev), torch.tensor(doms[b]).to(self.dev), \
                torch.tensor(ys[b], dtype=torch.float).to(self.dev)

    def fit(self, tr: pd.DataFrame, label: str, seed=0):
        torch.manual_seed(seed)
        enc = self.AutoModel.from_pretrained(ENC)
        model = (MDFEND(enc) if self.kind == "mdfend" else RobertaCls(enc)).to(self.dev)
        ids = self.encode(tr.text)
        doms = tr.domain.map(DOMAINS.index).values
        ys = tr[label].values
        c = self.cfg
        bert_p = [p for n, p in model.named_parameters() if n.startswith("bert.") and p.requires_grad]
        head_p = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
        opt = torch.optim.AdamW([dict(params=bert_p, lr=c["lr"]), dict(params=head_p, lr=c["head_lr"])],
                                weight_decay=0.01)
        steps = c["epochs"] * math.ceil(len(ids) / c["bs"])
        warm = int(0.06 * steps)
        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (steps - s) / max(1, steps - warm)))
        scaler = torch.amp.GradScaler(self.dev.type, init_scale=2.0 ** 12, enabled=self.dev.type == "cuda")
        lossf = nn.BCEWithLogitsLoss()
        model.train()
        t0 = time.time()
        for ep in range(c["epochs"]):
            for _, x, m, d, y in self.batches(ids, doms, ys, c["bs"], True, seed + ep):
                with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                    out = model(x, m, d)
                loss = lossf(out.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
        print(f"   fit n={len(ids)} {time.time() - t0:.0f}s last_loss={loss.item():.3f}", flush=True)
        self.model = model
        return model

    @torch.no_grad()
    def predict(self, texts, domains):
        self.model.eval()
        ids = self.encode(texts)
        doms = pd.Series(list(domains)).map(DOMAINS.index).values
        out = np.zeros(len(ids))
        for b, x, m, d, _ in self.batches(ids, doms, np.zeros(len(ids)), 64, False):
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                out[b] = torch.sigmoid(self.model(x, m, d).float()).cpu().numpy()
        return out


def cap(df: pd.DataFrame, label: str, n=TRAIN_CAP, seed=0) -> pd.DataFrame:
    if len(df) <= n:
        return df
    frac = n / len(df)
    return df.groupby(["generator", label], group_keys=False).sample(frac=frac, random_state=seed)


def run(kind, tasks, protocols, only=None):
    R = Runner(kind)
    df = D.load()
    rows = []
    if "veracity" in tasks:
        for proto, trn, tr, va, tests in D.veracity_tasks(df, protocols, only):
            t0 = time.time()
            R.fit(cap(pd.concat([tr, va]), "y_fake"), "y_fake")
            for g, te in tests.items():
                rows += D.pred_rows(proto, trn, g, "orig", te, R.predict(te.text, te.domain))
                tp = te[te.Modified.values]
                rows += D.pred_rows(proto, trn, g, "para", tp, R.predict(tp.text_para, tp.domain))
            print(f"{kind} {proto} {trn} {time.time() - t0:.0f}s", flush=True)
            D.save_preds(kind, rows)
            rows = []
    if "provenance" in tasks:
        hu = D.load_human()
        pp = [p for p in protocols if p.startswith("p_")] or ["p_chatgpt", "p_logo"]
        for proto, trn, tr, va, tests in D.provenance_tasks(df, hu, pp):
            t0 = time.time()
            R.fit(cap(pd.concat([tr, va]), "y_ai"), "y_ai")
            for g, te in tests.items():
                rows += D.pred_rows(proto, trn, g, "orig", te, R.predict(te.text, te.domain), label_col="y_ai")
            print(f"{kind} {proto} {trn} {time.time() - t0:.0f}s", flush=True)
            D.save_preds(kind, rows)
            rows = []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["roberta", "mdfend"], required=True)
    ap.add_argument("--tasks", default="veracity")
    ap.add_argument("--protocols", default="in,chatgpt,small,logo")
    ap.add_argument("--gens", default=None, help="restrict in/logo to these test generators")
    a = ap.parse_args()
    run(a.model, a.tasks.split(","), a.protocols.split(","), a.gens.split(",") if a.gens else None)
