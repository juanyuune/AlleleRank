#!/usr/bin/env python3
"""EL trainer with a MUNIS-style architecture (ESM2 CLS over [MHC|mask|peptide] + BiLSTM over flanks),
for negative-definition / protein-disjoint / held-out-allele experiments.
Plain PyTorch (no Lightning). Raw data are never modified; outputs go to results/.

The architecture (model and input layout) re-implements the MUNIS model, whose code is MIT-licensed:
Copyright (c) 2024 Jeremy Wohlwend. Keep this notice and cite the MUNIS paper when this is published."""
import argparse, json, os, time, importlib.util
import numpy as np, pandas as pd, torch, torch.nn as nn
import esm
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--seqs", default="munis_code/seqs.py")
ap.add_argument("--outdir", default="results")
ap.add_argument("--tag", required=True)
ap.add_argument("--use_flanks", type=int, default=1)
ap.add_argument("--neg_ratio", type=float, default=0, help="negatives per positive; 0 keeps all negatives")
ap.add_argument("--neg_pool", default="all", choices=["all", "pos_proteins"])
ap.add_argument("--length_match", type=int, default=0, help="match negative length mix to positives")
ap.add_argument("--holdout_alleles", default="", help="comma list; removed from train AND val")
ap.add_argument("--max_train", type=int, default=0)
ap.add_argument("--max_eval", type=int, default=0)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lr_lm", type=float, default=1e-4)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--amp", type=int, default=0)
ap.add_argument("--tiny", type=int, default=0, help="random tiny ESM2 (no weight download), for smoke tests")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--split_mode", default="protein", choices=["protein", "peptide"],
                help="protein: use split column (protein-disjoint). peptide: peptide-disjoint, proteins shared (MUNIS-like)")
ap.add_argument("--esm", default="esm2_t6_8M_UR50D")
args = ap.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
os.makedirs(args.outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
MAXLEN = 15

spec = importlib.util.spec_from_file_location("seqs", args.seqs)
sq = importlib.util.module_from_spec(spec); spec.loader.exec_module(sq)
SEQUENCES, MIN_LEN = sq.SEQUENCES, sq.MIN_LEN

# ---------------- data ----------------
df = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
df["left"] = df["left"].fillna("").astype(str)
df["right"] = df["right"].fillna("").astype(str)
df["plen"] = df.pep.str.len()
if args.split_mode == "peptide":
    fold = pd.util.hash_pandas_object(df.pep, index=False).values % 10
    df["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
tr = df[df.split == "train"]
va = df[df.split == "val"]
te = df[df.split == "test"]
ho = set(a for a in args.holdout_alleles.split(",") if a)
if ho:
    tr = tr[~tr.mhc.isin(ho)]; va = va[~va.mhc.isin(ho)]

# negative definition (train only)
pos = tr[tr.label == 1]; neg = tr[tr.label == 0]
if args.neg_pool == "pos_proteins":
    neg = neg[neg.prot_has_pos == 1]
if args.neg_ratio > 0:
    n_t = int(len(pos) * args.neg_ratio)
    if args.length_match:
        frac = pos.plen.value_counts(normalize=True)
        parts = []
        for L, f in frac.items():
            pool = neg[neg.plen == L]
            k = min(len(pool), int(round(n_t * f)))
            parts.append(pool.sample(n=k, random_state=args.seed))
        neg = pd.concat(parts)
    elif n_t < len(neg):
        neg = neg.sample(n=n_t, random_state=args.seed)
tr = pd.concat([pos, neg]).sample(frac=1.0, random_state=args.seed)
if args.max_train and len(tr) > args.max_train:
    tr = tr.sample(n=args.max_train, random_state=args.seed)
if args.max_eval:
    va = va.sample(n=min(args.max_eval, len(va)), random_state=args.seed)
    te = te.sample(n=min(args.max_eval, len(te)), random_state=args.seed)
print(f"train rows {len(tr)} (pos {int(tr.label.sum())}, neg {int((tr.label == 0).sum())}); val {len(va)}; test {len(te)}", flush=True)

# length-only baseline learned from the selected training data
len_rate = tr.groupby("plen").label.mean()

# ---------------- ESM ----------------
if args.tiny:
    alphabet = esm.Alphabet.from_architecture("ESM-1b")
    lm = esm.model.esm2.ESM2(num_layers=2, embed_dim=32, attention_heads=2, alphabet=alphabet)
else:
    lm, alphabet = esm.pretrained.load_model_and_alphabet(args.esm)
t2i, unk = alphabet.tok_to_idx, alphabet.unk_idx
PAD, CLS, EOS, MASK = alphabet.padding_idx, alphabet.cls_idx, alphabet.eos_idx, alphabet.mask_idx
enc = lambda s: [t2i.get(c, unk) for c in s]
mhc_tok = {a: enc(SEQUENCES[a][:MIN_LEN]) for a in df.mhc.unique()}


class DS(torch.utils.data.Dataset):
    def __init__(self, d):
        self.mhc, self.pep, self.l, self.r = d.mhc.values, d.pep.values, d.left.values, d.right.values
        self.y = d.label.values.astype(np.float32)

    def __len__(self): return len(self.y)

    def __getitem__(self, i):
        pep, L, R = enc(self.pep[i]), enc(self.l[i]), enc(self.r[i])
        pad = MAXLEN - len(pep)
        seq = [CLS] + mhc_tok[self.mhc[i]] + [MASK] + pep + [EOS] + [PAD] * pad
        fpad = pad + 10 - len(L) - len(R)
        prot = L + pep + R + [PAD] * fpad
        ptype = [0] * len(L) + [1] * len(pep) + [0] * len(R) + [0] * fpad
        return {"seq": torch.tensor(seq), "prot": torch.tensor(prot), "ptype": torch.tensor(ptype),
                "y": torch.tensor(self.y[i])}


class Net(nn.Module):
    def __init__(self, lm, pad_id, hidden=128, node=32, use_flanks=True):
        super().__init__()
        self.lm = lm
        self.lm.contact_head = nn.Identity(); self.lm.lm_head = nn.Identity()
        self.pad_id, self.use_flanks = pad_id, use_flanks
        d = lm.embed_dim
        in_dim = d
        if use_flanks:
            self.prot_type = nn.Embedding(2, node)
            self.lstm = nn.LSTM(d + node, hidden // 2, 1, batch_first=True, bidirectional=True)
            in_dim = d + hidden
        self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, seq, prot, ptype):
        idx = self.lm.num_layers
        h = self.lm(seq, repr_layers=[idx])["representations"][idx][:, 0]
        if self.use_flanks:
            f = torch.cat([self.lm.embed_tokens(prot), self.prot_type(ptype)], dim=-1)
            lens = (prot != self.pad_id).sum(-1)
            f = nn.utils.rnn.pack_padded_sequence(f, lens.cpu(), batch_first=True, enforce_sorted=False)
            f, _ = self.lstm(f)
            f = nn.utils.rnn.pad_packed_sequence(f, batch_first=True)[0]
            f = f.sum(1) / lens.unsqueeze(-1)
            h = torch.cat([h, f], dim=-1)
        return self.fc(h).view(-1)


net = Net(lm, PAD, use_flanks=bool(args.use_flanks)).to(dev)
opt = torch.optim.Adam([
    {"params": [p for k, p in net.named_parameters() if k.startswith("lm.")], "lr": args.lr_lm},
    {"params": [p for k, p in net.named_parameters() if not k.startswith("lm.")], "lr": args.lr}])
use_amp = bool(args.amp) and dev == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
lossf = nn.BCEWithLogitsLoss()


def loader(d, shuffle):
    return torch.utils.data.DataLoader(DS(d), batch_size=args.batch_size if shuffle else args.batch_size * 2,
                                       shuffle=shuffle, num_workers=args.workers, pin_memory=(dev == "cuda"))


@torch.no_grad()
def predict(d):
    net.eval(); out = []
    for b in loader(d, False):
        with torch.autocast(dev, enabled=use_amp):
            lo = net(b["seq"].to(dev), b["prot"].to(dev), b["ptype"].to(dev))
        out.append(torch.sigmoid(lo.float()).cpu().numpy())
    return np.concatenate(out)


def ap_at(y, p, pi):
    """Average precision after reweighting negatives to a target prevalence pi."""
    npos = y.sum(); nneg = len(y) - npos
    w = np.where(y == 1, 1.0, (npos * (1 - pi)) / (nneg * pi))
    return float(average_precision_score(y, p, sample_weight=w))


def metrics(d, p):
    y = d.label.values
    r = {"n": int(len(y)), "pos": int(y.sum())}
    if 0 < y.sum() < len(y):
        hp = d.prot_has_pos.values
        r["auc"] = float(roc_auc_score(y, p)); r["ap"] = float(average_precision_score(y, p))
        h = (y == 1) | (hp == 1)
        if (y[h] == 0).any():
            r["auc_hard"] = float(roc_auc_score(y[h], p[h])); r["ap_hard"] = float(average_precision_score(y[h], p[h]))
        e = (y == 1) | (hp == 0)
        if (y[e] == 0).any():
            r["auc_easy"] = float(roc_auc_score(y[e], p[e]))
        r["ap_prev1pct"] = ap_at(y, p, 0.01); r["ap_prev0.1pct"] = ap_at(y, p, 0.001)
        k = max(1, int(0.01 * len(y)))
        r["top1pct_precision"] = float(y[np.argsort(-p)[:k]].mean())
        r["len_only_auc"] = float(roc_auc_score(y, d.plen.map(len_rate).fillna(0).values))
    return r


# ---------------- train ----------------
t0 = time.time(); step = 0
dl = loader(tr, True)
for ep in range(args.epochs):
    net.train()
    for b in dl:
        with torch.autocast(dev, enabled=use_amp):
            lo = net(b["seq"].to(dev), b["prot"].to(dev), b["ptype"].to(dev))
        loss = lossf(lo.float(), b["y"].to(dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        step += 1
        if step % 200 == 0:
            print(f"ep {ep} step {step}/{len(dl) * args.epochs} loss {loss.item():.4f} {step / (time.time() - t0):.2f} it/s", flush=True)
    pv = predict(va)
    print(f"epoch {ep} val:", json.dumps(metrics(va, pv)), flush=True)

# ---------------- evaluate ----------------
res = {"args": vars(args), "train_rows": int(len(tr)), "train_pos": int(tr.label.sum()),
       "minutes": (time.time() - t0) / 60, "val": metrics(va, pv)}
pt = predict(te)
res["test"] = metrics(te, pt)
if ho:
    m = te.mhc.isin(ho).values
    res["test_heldout"] = metrics(te[m], pt[m]); res["test_seen"] = metrics(te[~m], pt[~m])
out = te[["mhc", "pep", "prot", "label", "prot_has_pos"]].copy(); out["pred"] = pt
out.to_csv(f"{args.outdir}/preds_{args.tag}.csv.gz", index=False)
torch.save(net.state_dict(), f"{args.outdir}/model_{args.tag}.pt")
json.dump(res, open(f"{args.outdir}/run_{args.tag}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))