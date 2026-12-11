#!/usr/bin/env python3
"""EL trainer: PLM + flank BiLSTM + multi-window CNN (MCNN) head. Plain PyTorch. Raw data are never modified.

Based on train_el.py (MUNIS-style input layout: ESM2 over [CLS]+MHC+[MASK]+peptide+EOS, BiLSTM over 5-aa flanks).
The MUNIS-style layout re-implements the MUNIS model, whose code is MIT-licensed:
Copyright (c) 2024 Jeremy Wohlwend. Keep this notice and cite the MUNIS paper when this is published.

The MCNN branch follows the multi-window design (parallel convolutions with several window sizes,
max-pool over positions, concatenate, dropout, dense layer), ported from TensorFlow to PyTorch and adapted to
a single presentation logit. The design follows DeepFam (Seo et al., Bioinformatics 34(13):i254-i262, 2018, doi 10.1093/bioinformatics/bty275); the authors' own applications are refs 21-25 of the manuscript.

Model selection uses the VALIDATION split only. The test split is scored only with --eval_test 1.
Threshold-dependent metrics (sensitivity, specificity, accuracy, MCC) use the G-mean-optimal threshold chosen on validation.
"""
import argparse, copy, csv, datetime, json, math, os, pickle, time, importlib.util
import numpy as np, pandas as pd, torch, torch.nn as nn
import esm
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--seqs", default="munis_code/seqs.py")
ap.add_argument("--outdir", default="results")
ap.add_argument("--tag", required=True)
ap.add_argument("--esm", default="esm2_t6_8M_UR50D")
ap.add_argument("--tiny", type=int, default=0, help="random tiny ESM2 (no weight download), smoke tests only")
ap.add_argument("--esm_random", type=int, default=0, help="1 = ESM2 architecture with random weights (no-pretraining ablation)")
ap.add_argument("--use_flanks", type=int, default=1)
# MCNN head
ap.add_argument("--mcnn", type=int, default=1, help="0 = no MCNN branch (MUNIS-style head)")
ap.add_argument("--head_dropout", type=int, default=0, help="1 = keep dropout on the head when --mcnn 0 (ablation without the convolutions)")
ap.add_argument("--windows", type=int, nargs="+", default=[4, 6])
ap.add_argument("--filters", type=int, default=256)
ap.add_argument("--hidden", type=int, default=500, help="size of the dense layer before the logit")
ap.add_argument("--dropout", type=float, default=0.7, help="dropout on the concatenated features (0.7 in the original DeepScan code)")
ap.add_argument("--region", default="pep", choices=["pep", "all"],
                help="pep: MCNN over peptide positions of the PLM output; all: over MHC+peptide positions")
# training
ap.add_argument("--max_train", type=int, default=500000)
ap.add_argument("--max_eval", type=int, default=100000)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--patience", type=int, default=1, help="stop when val AUC has not improved for this many epochs")
ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lr_lm", type=float, default=1e-4)
ap.add_argument("--freeze_lm", type=int, default=int(__import__("os").environ.get("FREEZE_LM", "0")), help="1 = keep the language model fixed and train only the heads")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--amp", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_test", type=int, default=-1, help="-1 = auto (1 in independent mode, 0 in cross mode); 1 = score the test split; 0 = never touch it")
ap.add_argument("--loss", default="bce", choices=["bce", "rank", "both"],
                help="bce: pair-wise; rank: all-allele softmax over sampled alleles (positives only); both: bce + lambda * rank")
ap.add_argument("--rank_k", type=int, default=16, help="candidate alleles per positive peptide (1 true + k-1 sampled)")
ap.add_argument("--rank_batch", type=int, default=8, help="positive peptides per ranking step (each costs rank_k forward passes)")
ap.add_argument("--rank_accum", type=int, default=int(__import__("os").environ.get("RANK_ACCUM", "1")), help="split each ranking batch into this many chunks and accumulate gradients")
ap.add_argument("--rank_temp", type=float, default=1.0, help="temperature dividing the logits in the softmax")
ap.add_argument("--rank_lambda", type=float, default=1.0, help="weight of the ranking term when --loss both")
ap.add_argument("--select", default="auc", choices=["auc", "mrr"], help="criterion for the best epoch (mrr runs the ranking check every epoch)")
ap.add_argument("--mode", default="independent", choices=["independent", "cross"],
                help="independent: train on train, pick the epoch on val, score the held-out test split; cross: protein-grouped K-fold inside train (all folds in one call)")
ap.add_argument("--n_folds", type=int, default=0, help="K > 1: protein-grouped K-fold cross-validation inside the train split (the val split is not used)")
ap.add_argument("--fold", type=int, default=-1, help="which fold (0..K-1) is held out for validation when --n_folds > 1")
ap.add_argument("--rank_n", type=int, default=500, help="validation peptides for the allele-ranking check at the best epoch (0 = off)")
ap.add_argument("--prior_w", type=float, default=0.5, help="weight of the allele-prior term in the model+prior ranking variant")
ap.add_argument("--csv", default="", help="one CSV that collects every run (default: <outdir>/results_mcnn_all.csv)")
args = ap.parse_args()
if args.eval_test < 0:
    args.eval_test = 1 if args.mode == "independent" else 0
if args.mode == "independent":
    args.n_folds = 0
elif args.n_folds < 2:
    args.n_folds = 5

if args.mode == "cross" and args.fold < 0:
    # launcher: run every fold as its own process (own CSV rows, PKL and weights), then append mean and SD rows
    import subprocess, sys, csv as _csv
    base = [a for a in sys.argv[1:]]
    def _drop(lst, flag):
        out, skip = [], False
        for a in lst:
            if skip: skip = False; continue
            if a == flag: skip = True; continue
            if a.startswith(flag + "="): continue
            out.append(a)
        return out
    base = _drop(_drop(_drop(base, "--tag"), "--fold"), "--n_folds")
    for f in range(args.n_folds):
        cmd = [sys.executable, os.path.abspath(__file__)] + base + ["--tag", f"{args.tag}_f{f}", "--fold", str(f), "--n_folds", str(args.n_folds)]
        if os.path.exists(os.path.join(args.outdir, f"run_{args.tag}_f{f}.json")):
            print(f"skip fold {f} (already finished)", flush=True); continue
        print("RUN fold", f, flush=True)
        subprocess.run(cmd, check=True)
    csv_path = args.csv or os.path.join(args.outdir, "results_mcnn_all.csv")
    d = pd.read_csv(csv_path)
    d = d[(d.row_type == "best_val") & d.tag.isin([f"{args.tag}_f{f}" for f in range(args.n_folds)])]
    cols = [c for c in ["auc", "sensitivity", "specificity", "accuracy", "mcc", "ap", "auc_allele_mean", "mrr", "hit1", "hit5", "mrr_prior", "hit1_prior", "hit5_prior"] if c in d]
    with open(csv_path) as fh: header = fh.readline().strip().split(",")
    with open(csv_path, "a", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        for name, fn in (("cv_mean", d[cols].mean()), ("cv_sd", d[cols].std(ddof=1))):
            row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "tag": args.tag, "row_type": name, "split": "cv"}
            row.update({c: float(fn[c]) for c in cols}); row["mode"] = "cross"; row["n_folds"] = args.n_folds
            w.writerow(row)
    print(d[["tag"] + cols].to_string(index=False)); print(f"mean/sd rows added to {csv_path}")
    sys.exit(0)

torch.manual_seed(args.seed)
os.makedirs(args.outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
MAXLEN = 15

spec = importlib.util.spec_from_file_location("seqs", args.seqs)
sq = importlib.util.module_from_spec(spec); spec.loader.exec_module(sq)
SEQUENCES, MIN_LEN = sq.SEQUENCES, sq.MIN_LEN

# ---------------- data ----------------
df = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
df = df[df.is_hla.astype(str).str.lower().isin(["true", "1"])] if "is_hla" in df else df
df["left"] = df["left"].fillna("").astype(str)
df["right"] = df["right"].fillna("").astype(str)
df["plen"] = df.pep.str.len()
tr = df[df.split == "train"]
va = df[df.split == "val"]
te = df[df.split == "test"]
if args.n_folds > 1:
    assert 0 <= args.fold < args.n_folds
    pool = df[df.split == "train"]
    fid = pd.util.hash_pandas_object(pool.prot.astype(str), index=False).values % args.n_folds  # whole source proteins go to one fold
    tr, va = pool[fid != args.fold], pool[fid == args.fold]
    n0 = len(va)
    va = va[~va.pep.isin(set(tr.pep))]  # no validation peptide may occur in the training folds
    print(f"cross-validation fold {args.fold}/{args.n_folds}: train {len(tr)}, val {len(va)} (dropped {n0 - len(va)} rows whose peptide is in the training folds)", flush=True)
if args.max_train and len(tr) > args.max_train:
    tr = tr.sample(n=args.max_train, random_state=args.seed)
else:
    tr = tr.sample(frac=1.0, random_state=args.seed)
if args.max_eval:
    va = va.sample(n=min(args.max_eval, len(va)), random_state=args.seed)
    te = te.sample(n=min(args.max_eval, len(te)), random_state=args.seed)
print(f"train rows {len(tr)} (pos {int(tr.label.sum())}); val {len(va)}; test {len(te)} (scored only if --eval_test 1)", flush=True)

# ---------------- PLM ----------------
if args.tiny:
    alphabet = esm.Alphabet.from_architecture("ESM-1b")
    lm = esm.model.esm2.ESM2(num_layers=2, embed_dim=32, attention_heads=2, alphabet=alphabet)
else:
    if args.esm.startswith("ankh"):
        from ankh_backbone import load_ankh
        lm, alphabet = load_ankh(args.esm)
    else:
        lm, alphabet = esm.pretrained.load_model_and_alphabet(args.esm)
if args.esm_random:  # same ESM2 architecture, random weights (no-pretraining ablation)
    assert not args.tiny and hasattr(lm, 'num_layers') and hasattr(lm, 'attention_heads'), 'esm_random needs an ESM2 model'
    _pre = lm
    lm = esm.model.esm2.ESM2(num_layers=_pre.num_layers, embed_dim=_pre.embed_dim, attention_heads=_pre.attention_heads, alphabet=alphabet)
    del _pre
t2i, unk = alphabet.tok_to_idx, alphabet.unk_idx
PAD, CLS, EOS, MASK = alphabet.padding_idx, alphabet.cls_idx, alphabet.eos_idx, alphabet.mask_idx
enc = lambda s: [t2i.get(c, unk) for c in s]
mhc_tok = {a: enc(SEQUENCES[a][:MIN_LEN]) for a in df.mhc.unique()}
PEP0 = 1 + MIN_LEN + 1  # index of the first peptide position in the joint sequence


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


class MCNN(nn.Module):
    """Parallel Conv1d branches (one per window size), ReLU, max-pool over positions, concatenate."""
    def __init__(self, d, windows, filters):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(d, filters, w) for w in windows])
        for c in self.convs:
            nn.init.xavier_uniform_(c.weight); nn.init.constant_(c.bias, 0.1)  # as in the original code
        self.out_dim = filters * len(windows)

    def forward(self, x):  # x: (B, L, d), invalid positions already zeroed
        x = x.transpose(1, 2)
        return torch.cat([torch.relu(c(x)).amax(dim=-1) for c in self.convs], dim=-1)


class Net(nn.Module):
    def __init__(self, lm, pad_id, hidden, node=32, flank_hidden=128, use_flanks=True,
                 use_mcnn=True, windows=(4, 6), filters=256, dropout=0.7, region="pep", head_dropout=False):
        super().__init__()
        self.lm = lm
        self.lm.contact_head = nn.Identity(); self.lm.lm_head = nn.Identity()
        self.pad_id, self.use_flanks, self.use_mcnn, self.region = pad_id, use_flanks, use_mcnn, region
        d = lm.embed_dim
        in_dim = d
        if use_flanks:
            self.prot_type = nn.Embedding(2, node)
            self.lstm = nn.LSTM(d + node, flank_hidden // 2, 1, batch_first=True, bidirectional=True)
            in_dim += flank_hidden
        if use_mcnn:
            self.mcnn = MCNN(d, list(windows), filters)
            in_dim += self.mcnn.out_dim
        self.drop = nn.Dropout(dropout) if (use_mcnn or head_dropout) else nn.Identity()
        self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, seq, prot, ptype):
        idx = self.lm.num_layers
        with torch.set_grad_enabled(torch.is_grad_enabled() and not getattr(self, "freeze_lm", False)):
            hs = self.lm(seq, repr_layers=[idx])["representations"][idx]
        feats = [hs[:, 0]]
        if self.use_flanks:
            f = torch.cat([self.lm.embed_tokens(prot), self.prot_type(ptype)], dim=-1)
            lens = (prot != self.pad_id).sum(-1)
            f = nn.utils.rnn.pack_padded_sequence(f, lens.cpu(), batch_first=True, enforce_sorted=False)
            f, _ = self.lstm(f)
            f = nn.utils.rnn.pad_packed_sequence(f, batch_first=True)[0]
            feats.append(f.sum(1) / lens.unsqueeze(-1))
        if self.use_mcnn:
            if self.region == "pep":
                x, tok = hs[:, PEP0:PEP0 + MAXLEN], seq[:, PEP0:PEP0 + MAXLEN]
                valid = (tok != EOS) & (tok != PAD)
            else:
                x, tok = hs[:, 1:], seq[:, 1:]
                valid = (tok != EOS) & (tok != PAD)
            feats.append(self.mcnn(x * valid.unsqueeze(-1)))
        return self.fc(self.drop(torch.cat(feats, dim=-1))).view(-1)


net = Net(lm, PAD, hidden=args.hidden, use_flanks=bool(args.use_flanks), use_mcnn=bool(args.mcnn),
          windows=args.windows, filters=args.filters, dropout=args.dropout, region=args.region, head_dropout=bool(args.head_dropout)).to(dev)
n_params = sum(p.numel() for p in net.parameters())
print(f"parameters {n_params:,}", flush=True)
net.freeze_lm = bool(args.freeze_lm)
if net.freeze_lm:
    for p in net.lm.parameters():
        p.requires_grad_(False)
groups = [{"params": [p for k, p in net.named_parameters() if not k.startswith("lm.")], "lr": args.lr}]
if not net.freeze_lm:
    groups.insert(0, {"params": [p for k, p in net.named_parameters() if k.startswith("lm.")], "lr": args.lr_lm})
opt = torch.optim.Adam(groups)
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


def best_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(np.sqrt(tpr * (1 - fpr)))])


def confusion_metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    TP = int(((yh == 1) & (y == 1)).sum()); TN = int(((yh == 0) & (y == 0)).sum())
    FP = int(((yh == 1) & (y == 0)).sum()); FN = int(((yh == 0) & (y == 1)).sum())
    den = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return {"threshold": thr, "TP": TP, "FP": FP, "TN": TN, "FN": FN,
            "sensitivity": TP / (TP + FN) if TP + FN else 0.0, "specificity": TN / (TN + FP) if TN + FP else 0.0,
            "accuracy": (TP + TN) / len(y), "mcc": (TP * TN - FP * FN) / den if den else 0.0}


def metrics(d, p, thr=None, min_each=10):
    """AUC (pooled and mean over alleles) plus threshold metrics. thr=None -> choose on this data (validation)."""
    y = d.label.values
    r = {"n": int(len(y)), "pos": int(y.sum())}
    if not (0 < y.sum() < len(y)):
        return r
    r["auc"] = float(roc_auc_score(y, p)); r["ap"] = float(average_precision_score(y, p))
    aucs = []
    for a, g in d.assign(p=p).groupby("mhc"):
        if g.label.sum() >= min_each and (g.label == 0).sum() >= min_each:
            aucs.append(roc_auc_score(g.label, g.p))
    r["auc_allele_mean"] = float(np.mean(aucs)) if aucs else None
    r["n_alleles_auc"] = len(aucs)
    r.update(confusion_metrics(y, p, best_threshold(y, p) if thr is None else thr))
    return r


CSV_PATH = args.csv or os.path.join(args.outdir, "results_mcnn_all.csv")
METRIC_COLS = ["auc", "sensitivity", "specificity", "accuracy", "mcc", "ap", "auc_allele_mean", "n_alleles_auc",
               "threshold", "TP", "FP", "TN", "FN", "n", "pos",
               "rank_peptides", "mrr", "hit1", "hit5", "mrr_prior", "hit1_prior", "hit5_prior"]
ARG_COLS = [k for k in vars(args) if k != "tag"]  # every argument of the run is recorded
FIELDS = ["time", "tag", "row_type", "epoch", "split"] + METRIC_COLS + ["n_params", "minutes"] + ARG_COLS


def write_row(row_type, epoch, split, m, minutes):
    """Append one row to the shared CSV (header written once). row_type: epoch | best_val | test."""
    row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "tag": args.tag, "row_type": row_type,
           "epoch": epoch, "split": split, "n_params": n_params, "minutes": round(minutes, 2)}
    row.update({k: m.get(k) for k in METRIC_COLS})
    row.update({k: ("-".join(map(str, v)) if isinstance(v, list) else v) for k, v in vars(args).items() if k != "tag"})
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH) as f:
            old = f.readline().strip().split(",")
        if old != FIELDS:  # never mix layouts: keep the old file under another name
            os.rename(CSV_PATH, CSV_PATH + f".old_{int(time.time())}")
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new: w.writeheader()
        w.writerow(row)


def save_roc(y, p, split):
    """ROC data for plotting later: results/PKL/<tag>_<split>.pkl with fpr, tpr, thresholds, AUC."""
    fpr, tpr, thr = roc_curve(y, p)
    folder = os.path.join(args.outdir, "PKL"); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{args.tag}_{split}.pkl")
    with open(path, "wb") as f:
        pickle.dump({"fpr": fpr, "tpr": tpr, "thresholds": thr, "AUC": float(roc_auc_score(y, p)), "tag": args.tag, "split": split}, f)
    print(f"ROC saved: {os.path.abspath(path)}", flush=True)


def rank_check(d_val, d_train, n_pep, w, seed):
    """Peptide-centric check on validation: score each sampled peptide against all HLA alleles.
    Ground truth = alleles with a positive label for that peptide in validation (lower bound: unlabelled alleles are untested).
    Peptides that also occur in the test split are skipped. Variants: model alone and model + w*log(1+n_train_positives)."""
    pos = d_val[d_val.label == 1]
    pos = pos[~pos.pep.isin(set(te.pep))]
    peps = pos.pep.drop_duplicates()
    if len(peps) == 0: return {}
    peps = peps.sample(n=min(n_pep, len(peps)), random_state=seed)
    truth = pos[pos.pep.isin(peps)].groupby("pep").mhc.apply(set)
    first = d_val[d_val.pep.isin(peps)].drop_duplicates("pep").set_index("pep")
    alleles = sorted(d_train.mhc.unique())
    cnt = d_train[d_train.label == 1].mhc.value_counts()
    prior = np.array([np.log1p(cnt.get(a, 0)) for a in alleles])
    grid = pd.DataFrame({"mhc": np.tile(alleles, len(peps)), "pep": np.repeat(peps.values, len(alleles))})
    grid["left"] = first.left.reindex(grid.pep).values; grid["right"] = first.right.reindex(grid.pep).values
    grid["label"] = 0
    p = predict(grid).reshape(len(peps), len(alleles))
    z = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))  # logit
    out = {"rank_peptides": int(len(peps))}
    for name, sc in (("", z), ("_prior", z + w * prior)):
        rr, h1, h5 = [], [], []
        for i, pep in enumerate(peps.values):
            order = np.argsort(-sc[i]); ranks = {alleles[j]: r + 1 for r, j in enumerate(order)}
            best = min(ranks[a] for a in truth[pep] if a in ranks) if any(a in ranks for a in truth[pep]) else None
            if best is None: continue
            rr.append(1.0 / best); h1.append(best <= 1); h5.append(best <= 5)
        out["mrr" + name] = float(np.mean(rr)); out["hit1" + name] = float(np.mean(h1)); out["hit5" + name] = float(np.mean(h5))
    return out


# ---------------- all-allele ranking loss ----------------
import random


class RankDS(torch.utils.data.Dataset):
    """One item = one positive (peptide, allele) pair plus K-1 other alleles for the same peptide.
    The true allele is candidate 0. Alleles that are known positives for the peptide in TRAIN are never used as negatives
    (they may also present it); all other alleles are treated as negatives, which is an assumption: untested is not negative."""
    def __init__(self, d, alleles, pos_sets, k):
        self.mhc, self.pep, self.l, self.r = d.mhc.values, d.pep.values, d.left.values, d.right.values
        self.alleles, self.pos_sets, self.k = alleles, pos_sets, k

    def __len__(self): return len(self.pep)

    def __getitem__(self, i):
        pep, L, R = enc(self.pep[i]), enc(self.l[i]), enc(self.r[i])
        avoid = self.pos_sets[self.pep[i]]
        cands = [self.mhc[i]]
        tries = 0
        while len(cands) < self.k:
            a = random.choice(self.alleles); tries += 1
            if a in cands: continue
            if a not in avoid or tries > 200:  # after many tries accept known positives so the loop always ends
                cands.append(a)
        pad = MAXLEN - len(pep); fpad = pad + 10 - len(L) - len(R)
        prot = L + pep + R + [PAD] * fpad
        ptype = [0] * len(L) + [1] * len(pep) + [0] * len(R) + [0] * fpad
        seqs = [[CLS] + mhc_tok[a] + [MASK] + pep + [EOS] + [PAD] * pad for a in cands]
        return {"seq": torch.tensor(seqs), "prot": torch.tensor([prot] * self.k), "ptype": torch.tensor([ptype] * self.k)}


rank_iter = None
if args.loss in ("rank", "both"):
    _pos = tr[tr.label == 1]
    _alleles = sorted(tr.mhc.unique())
    args.rank_k = min(args.rank_k, len(_alleles))
    _sets = _pos.groupby("pep").mhc.apply(set).to_dict()
    rank_dl = torch.utils.data.DataLoader(RankDS(_pos, _alleles, _sets, args.rank_k), batch_size=args.rank_batch, shuffle=True,
                                          num_workers=args.workers, drop_last=True)

    def _cycle():
        while True:
            for rb in rank_dl: yield rb
    rank_iter = _cycle()
    print(f"ranking loss: {len(_pos)} positive pairs, {len(_alleles)} candidate alleles, k={args.rank_k}, batch={args.rank_batch}", flush=True)


def rank_loss(rb):
    B, K = rb["seq"].shape[:2]
    with torch.autocast(dev, enabled=use_amp):
        lo = net(rb["seq"].reshape(B * K, -1).to(dev), rb["prot"].reshape(B * K, -1).to(dev), rb["ptype"].reshape(B * K, -1).to(dev))
    lo = lo.float().view(B, K) / args.rank_temp
    return nn.functional.cross_entropy(lo, torch.zeros(B, dtype=torch.long, device=dev))


# ---------------- train ----------------
t0 = time.time(); step = 0
best_auc, best_state, best_ep, bad = -1.0, None, -1, 0
dl = loader(tr, True)
for ep in range(args.epochs):
    net.train()
    for b in dl:
        loss = 0.0
        if args.loss in ("bce", "both"):
            with torch.autocast(dev, enabled=use_amp):
                lo = net(b["seq"].to(dev), b["prot"].to(dev), b["ptype"].to(dev))
            loss = lossf(lo.float(), b["y"].to(dev))
        if rank_iter is not None and args.loss == "rank" and args.rank_accum > 1:
            rb = next(rank_iter)
            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            nb = rb["seq"].shape[0]
            for ix in torch.arange(nb).chunk(args.rank_accum):
                part = {k: rb[k][ix] for k in ("seq", "prot", "ptype")}
                li = rank_loss(part) * (len(ix) / nb)
                scaler.scale(li).backward()
                loss_val += li.item()
            scaler.step(opt); scaler.update()
            loss = torch.tensor(loss_val)
        else:
            if rank_iter is not None:
                rl = rank_loss(next(rank_iter))
                loss = rl if args.loss == "rank" else loss + args.rank_lambda * rl
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        step += 1
        if step % 200 == 0:
            print(f"ep {ep} step {step}/{len(dl) * args.epochs} loss {loss.item():.4f} {step / (time.time() - t0):.2f} it/s", flush=True)
    pv = predict(va)
    mv = metrics(va, pv)
    print(f"epoch {ep} val:", json.dumps(mv), flush=True)
    write_row("epoch", ep, "val", mv, (time.time() - t0) / 60)
    crit = mv.get("auc", -1)
    if args.select == "mrr":
        mv = {**mv, **rank_check(va, tr, args.rank_n or 500, args.prior_w, args.seed)}
        crit = mv.get("mrr", -1)
        print(f"epoch {ep} ranking:", json.dumps({k: v for k, v in mv.items() if k.startswith(("rank", "mrr", "hit"))}), flush=True)
    if crit > best_auc:
        best_auc, best_ep, bad = crit, ep, 0
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        pv_best, mv_best = pv, mv
    else:
        bad += 1
        if bad >= args.patience:
            print(f"early stop after epoch {ep}", flush=True); break

net.load_state_dict(best_state)
if args.rank_n:
    t1 = time.time()
    mv_best = {**mv_best, **rank_check(va, tr, args.rank_n, args.prior_w, args.seed)}
    print(f"ranking check ({time.time() - t1:.0f}s):", json.dumps({k: v for k, v in mv_best.items() if k.startswith(("rank", "mrr", "hit"))}), flush=True)
res = {"args": vars(args), "n_params": n_params, "train_rows": int(len(tr)), "train_pos": int(tr.label.sum()),
       "best_epoch": best_ep, "minutes": (time.time() - t0) / 60, "val": mv_best}
write_row("best_val", best_ep, "val", mv_best, res["minutes"])
save_roc(va.label.values, pv_best, "val")
if args.eval_test:
    pt = predict(te)
    res["test"] = metrics(te, pt, thr=mv_best["threshold"])  # threshold fixed on validation
    write_row("test", best_ep, "test", res["test"], res["minutes"])
    save_roc(te.label.values, pt, "test")
    out = te[["mhc", "pep", "prot", "label"]].copy(); out["pred"] = pt
    out.to_csv(f"{args.outdir}/preds_{args.tag}.csv.gz", index=False)
torch.save(best_state, f"{args.outdir}/model_{args.tag}.pt")
print(f"weights saved: {os.path.abspath(args.outdir)}/model_{args.tag}.pt (best epoch {best_ep}); CSV: {os.path.abspath(CSV_PATH)}", flush=True)
json.dump(res, open(f"{args.outdir}/run_{args.tag}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))