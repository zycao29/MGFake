"""ARG: Adaptive Rationale Guidance network (Hu et al., AAAI 2024, "Bad Actor, Good Advisor").

A small language model reads the news together with two LLM rationales (textual description,
commonsense; arg_rationales.py).  For each rationale:
  news->rationale and rationale->news cross-attention (interactor);
  an LLM-judgment predictor on the rationale-side feature (aux. loss: the advisor's real/fake call);
  a rationale-usefulness evaluator on the news-side feature (aux. loss: was the advisor right?),
  whose score weights the rationale feature.
An attention aggregator fuses the news feature with the two weighted rationale features.
Encoder: RoBERTa-base, last layer trainable (as in ARG).  Loss = CE + b1 * L_judge + b2 * L_useful.

  CUDA_VISIBLE_DEVICES=0 python det_arg.py --protocols in,chatgpt,small,logo
"""
from __future__ import annotations

import argparse
import hashlib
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
from det_plm import ENC, MaskAttention, cap  # noqa: E402

MAXLEN, RLEN = int(os.environ.get("MAXLEN", 512)), 160
B1, B2 = 1.0, 1.0


def key(t):
    return hashlib.sha1(t.encode()).hexdigest()


class ARG(nn.Module):
    def __init__(self, enc, d=768, heads=8, mlp=384):
        super().__init__()
        self.bert = enc
        for n, p in self.bert.named_parameters():
            p.requires_grad = n.startswith("encoder.layer.11")
        self.att_x = MaskAttention(d)
        self.x2r = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(2)])
        self.r2x = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(2)])
        self.judge = nn.ModuleList([nn.Sequential(nn.Linear(d, mlp), nn.ReLU(), nn.Linear(mlp, 1)) for _ in range(2)])
        self.useful = nn.ModuleList([nn.Sequential(nn.Linear(d, mlp), nn.ReLU(), nn.Linear(mlp, 1)) for _ in range(2)])
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.ReLU()) for _ in range(2)])
        self.agg = nn.Linear(d, 1)
        self.cls = nn.Sequential(nn.Linear(d, mlp), nn.ReLU(), nn.Dropout(0.2), nn.Linear(mlp, 1))

    @staticmethod
    def pool(h, m):
        m = m.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, x, xm, rs):
        hx = self.bert(input_ids=x, attention_mask=xm).last_hidden_state
        fx = self.att_x(hx, xm)
        feats, jl, ul = [fx], [], []
        for i, (r, rm) in enumerate(rs):
            hr = self.bert(input_ids=r, attention_mask=rm).last_hidden_state
            a, _ = self.x2r[i](hx, hr, hr, key_padding_mask=(rm == 0))
            b, _ = self.r2x[i](hr, hx, hx, key_padding_mask=(xm == 0))
            f_xr, f_rx = self.pool(a, xm), self.pool(b, rm)
            jl.append(self.judge[i](f_rx).squeeze(-1))
            u = self.useful[i](f_xr).squeeze(-1)
            ul.append(u)
            feats.append(torch.sigmoid(u).unsqueeze(-1) * self.proj[i](f_xr))
        F = torch.stack(feats, 1)
        w = torch.softmax(self.agg(F).squeeze(-1), dim=1).unsqueeze(-1)
        return self.cls((w * F).sum(1)).squeeze(-1), jl, ul


class Runner:
    def __init__(self, rationales: pd.DataFrame):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ENC)
        self.AutoModel = AutoModel
        self.dev = torch.device(os.environ.get("DEVICE", "cuda"))
        self.R = rationales.set_index("key")

    def enc(self, texts, n):
        return self.tok(list(texts), truncation=True, max_length=n, padding=False)["input_ids"]

    def prep(self, texts):
        ks = [key(t) for t in texts]
        R = self.R.reindex(ks)
        jt = R.td_judgment.map({"fake": 1, "real": 0}).fillna(-1).values
        jc = R.cs_judgment.map({"fake": 1, "real": 0}).fillna(-1).values
        return (self.enc(texts, MAXLEN), self.enc(R.td_rationale.fillna(""), RLEN),
                self.enc(R.cs_rationale.fillna(""), RLEN), jt, jc)

    def pad(self, seqs, idx):
        L = max(len(seqs[i]) for i in idx)
        x = torch.full((len(idx), L), self.tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for k, i in enumerate(idx):
            x[k, :len(seqs[i])] = torch.tensor(seqs[i])
            m[k, :len(seqs[i])] = 1
        return x.to(self.dev), m.to(self.dev)

    def fit(self, tr, label="y_fake", epochs=3, bs=16, seed=0):
        torch.manual_seed(seed)
        model = ARG(self.AutoModel.from_pretrained(ENC)).to(self.dev)
        X, T, Cc, jt, jc = self.prep(tr.text)
        y = tr[label].values.astype(float)
        bert_p = [p for n, p in model.named_parameters() if n.startswith("bert.") and p.requires_grad]
        head_p = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
        opt = torch.optim.AdamW([dict(params=bert_p, lr=2e-5), dict(params=head_p, lr=5e-4)], weight_decay=0.01)
        steps = epochs * math.ceil(len(X) / bs)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
        scaler = torch.amp.GradScaler(self.dev.type, init_scale=2.0 ** 12, enabled=self.dev.type == "cuda")
        bce = nn.BCEWithLogitsLoss(reduction="none")
        model.train()
        t0 = time.time()
        for ep in range(epochs):
            order = np.random.RandomState(seed + ep).permutation(len(X))
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                x, xm = self.pad(X, b)
                rs = [self.pad(T, b), self.pad(Cc, b)]
                yy = torch.tensor(y[b], dtype=torch.float, device=self.dev)
                with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                    out, jl, ul = model(x, xm, rs)
                loss = bce(out.float(), yy).mean()
                for i, jj in enumerate((jt, jc)):
                    j = torch.tensor(jj[b], dtype=torch.float, device=self.dev)
                    ok = (j >= 0).float()
                    loss = loss + B1 * (bce(jl[i].float(), j.clamp(min=0)) * ok).sum() / ok.sum().clamp(min=1)
                    useful = (j == yy).float()
                    loss = loss + B2 * (bce(ul[i].float(), useful) * ok).sum() / ok.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
        print(f"   fit n={len(X)} {time.time() - t0:.0f}s loss={loss.item():.3f}", flush=True)
        self.model = model

    @torch.no_grad()
    def predict(self, texts):
        self.model.eval()
        X, T, Cc, _, _ = self.prep(texts)
        out = np.zeros(len(X))
        order = np.argsort([len(x) for x in X])
        for s in range(0, len(order), 48):
            b = order[s:s + 48]
            x, xm = self.pad(X, b)
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                o, _, _ = self.model(x, xm, [self.pad(T, b), self.pad(Cc, b)])
            out[b] = torch.sigmoid(o.float()).cpu().numpy()
        return out


def run(protocols, only=None):
    rat = pd.read_parquet(D.RES / "arg_rationales.parquet")
    df = D.load()
    have = set(rat.key)
    df = df[[key(t) in have for t in df.text]]
    R = Runner(rat)
    for proto, trn, tr, va, tests in D.veracity_tasks(df, protocols, only):
        t0 = time.time()
        R.fit(cap(pd.concat([tr, va]), "y_fake"))
        rows = []
        for g, te in tests.items():
            rows += D.pred_rows(proto, trn, g, "orig", te, R.predict(te.text))
            tp = te[te.Modified.values & np.array([key(t) in have for t in te.text_para], dtype=bool)]
            if len(tp):
                rows += D.pred_rows(proto, trn, g, "para", tp, R.predict(tp.text_para))
        D.save_preds("arg", rows)
        print(f"arg {proto} {trn} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="in,chatgpt,small,logo")
    ap.add_argument("--gens", default=None, help="restrict in/logo to these test generators")
    a = ap.parse_args()
    run(a.protocols.split(","), a.gens.split(",") if a.gens else None)
