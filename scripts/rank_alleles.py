#!/usr/bin/env python3
"""Peptide-centric allele ranking with a trained joint model (train_el.py checkpoint).
For each test peptide, score it against every HLA allele and rank alleles; compare with non-learned baselines.
Ground truth = alleles with a MUNIS positive label for that peptide. Missing positives are NOT verified negatives,
so recall@k / MRR are lower bounds on true performance.
Model/input layout re-implements the MUNIS model (MIT, Copyright (c) 2024 Jeremy Wohlwend)."""
import argparse, json, os, time, importlib.util
import numpy as np, pandas as pd, torch, torch.nn as nn
import esm

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--seqs", default="munis_code/seqs.py")
ap.add_argument("--outdir", default="results")
ap.add_argument("--split", default="test")
ap.add_argument("--n_multi", type=int, default=1500, help="test peptides with >=2 known alleles")
ap.add_argument("--n_single", type=int, default=1500, help="test peptides with exactly 1 known allele")
ap.add_argument("--batch_size", type=int, default=256)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--n_tune", type=int, default=500, help="val peptides per stratum used to tune the prior weight")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
MAXLEN = 15
spec = importlib.util.spec_from_file_location("seqs", args.seqs)
sq = importlib.util.module_from_spec(spec); spec.loader.exec_module(sq)
SEQUENCES, MIN_LEN = sq.SEQUENCES, sq.MIN_LEN

class Net(nn.Module):  # identical to train_el.py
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


def build(tag):
    run = json.load(open(f"{args.outdir}/run_{tag}.json"))["args"]
    if run.get("tiny"):
        alphabet = esm.Alphabet.from_architecture("ESM-1b")
        lm = esm.model.esm2.ESM2(num_layers=2, embed_dim=32, attention_heads=2, alphabet=alphabet)
    else:
        lm, alphabet = esm.pretrained.load_model_and_alphabet(run["esm"])
    net = Net(lm, alphabet.padding_idx, use_flanks=bool(run["use_flanks"]))
    net.load_state_dict(torch.load(f"{args.outdir}/model_{tag}.pt", map_location="cpu"))
    return net.to(dev).eval(), alphabet


def make_ds(alphabet):
    t2i, unk = alphabet.tok_to_idx, alphabet.unk_idx
    PAD, CLS, EOS, MASK = alphabet.padding_idx, alphabet.cls_idx, alphabet.eos_idx, alphabet.mask_idx
    enc = lambda s: [t2i.get(c, unk) for c in s]
    mhc_tok = {}

    class DS(torch.utils.data.Dataset):
        def __init__(self, d):
            self.mhc, self.pep, self.l, self.r = d.mhc.values, d.pep.values, d.left.values, d.right.values
            for a in set(self.mhc):
                if a not in mhc_tok: mhc_tok[a] = enc(SEQUENCES[a][:MIN_LEN])

        def __len__(self): return len(self.pep)

        def __getitem__(self, i):
            pep, L, R = enc(self.pep[i]), enc(self.l[i]), enc(self.r[i])
            pad = MAXLEN - len(pep)
            seq = [CLS] + mhc_tok[self.mhc[i]] + [MASK] + pep + [EOS] + [PAD] * pad
            fpad = pad + 10 - len(L) - len(R)
            prot = L + pep + R + [PAD] * fpad
            ptype = [0] * len(L) + [1] * len(pep) + [0] * len(R) + [0] * fpad
            return {"seq": torch.tensor(seq), "prot": torch.tensor(prot), "ptype": torch.tensor(ptype)}
    return DS



@torch.no_grad()
def predict(net, DS, d):
    dl = torch.utils.data.DataLoader(DS(d), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    out = []; t0 = time.time(); nb = len(dl)
    for i, b in enumerate(dl):
        out.append(net(b["seq"].to(dev), b["prot"].to(dev), b["ptype"].to(dev)).float().cpu().numpy())
        if i % 200 == 0 or i == nb - 1:
            el = time.time() - t0
            print(f"  scoring batch {i+1}/{nb} ({100*(i+1)/nb:.0f}%) elapsed {el/60:.1f} min, eta {el/(i+1)*(nb-i-1)/60:.1f} min", flush=True)
    return np.concatenate(out)  # logits (ranking is identical to probabilities)


def per_peptide(S, known, ks=(1, 5)):
    """Per-peptide metrics. S: peptides x alleles scores; known: list of sets of allele column indices."""
    order = np.argsort(-S, axis=1)
    rank_of = np.empty_like(order); rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, list(c)].min() for i, c in enumerate(known)])
    out = {"mrr": 1.0 / (best + 1)}
    for k in ks:
        out[f"hit@{k}"] = (best < k).astype(float)
        out[f"recall@{k}"] = np.array([np.mean(rank_of[i, list(c)] < k) for i, c in enumerate(known)])
    return out


def select(df_split, n_multi, n_single, rng, known_src, exclude=()):
    """Peptides come from df_split; ground truth = alleles with a positive label in known_src (val+test union),
    so a peptide shared by val and test keeps all its known alleles. exclude = peptides to leave out."""
    pos = df_split[df_split.label == 1]
    pos = pos[~pos.pep.isin(set(exclude))]
    ka = known_src.groupby("pep").mhc.apply(lambda s: set(aidx[a] for a in s if a in aidx))
    ka = ka[ka.index.isin(pos.pep.unique())]
    ka = ka[ka.map(len) > 0]
    multi = ka[ka.map(len) >= 2].index.values; single = ka[ka.map(len) == 1].index.values
    pk = list(rng.choice(multi, min(n_multi, len(multi)), replace=False)) + \
         list(rng.choice(single, min(n_single, len(single)), replace=False))
    first = pos.drop_duplicates("pep").set_index("pep").loc[pk, ["left", "right"]].fillna("")
    kn = [ka[p] for p in pk]
    return pk, kn, np.array([len(k) >= 2 for k in kn]), first, len(multi), len(single)


def score_peptides(net, DS, pk, first):
    rows = pd.DataFrame({"mhc": np.tile(alleles, len(pk)), "pep": np.repeat(pk, len(alleles)),
                         "left": np.repeat(first.left.values, len(alleles)),
                         "right": np.repeat(first.right.values, len(alleles))})
    return predict(net, DS, rows).reshape(len(pk), len(alleles))


d = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).eq("True")
d = d[d.is_hla]
alleles = sorted(a for a in d.mhc.unique() if a in SEQUENCES)
aidx = {a: i for i, a in enumerate(alleles)}
prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(alleles).fillna(0).values
logprior = np.log(prior + 1.0)  # dataset prior (train positives), NOT population frequency
rng = np.random.RandomState(args.seed)
net, alphabet = build(args.tag); DS = make_ds(alphabet)

# 1) tune the weight of the log-prior on VAL peptides (never on test)
known_src = d[(d.label == 1) & d.split.isin(["val", "test"])]
test_peps = set(d[(d.split == "test") & (d.label == 1)].pep)  # peptides shared with test are kept out of the tuning set
vpk, vkn, vm, vfirst, _, _ = select(d[d.split == "val"], args.n_tune, args.n_tune, rng, known_src, exclude=test_peps)
Sv = score_peptides(net, DS, vpk, vfirst)
grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
val_mrr = {a: float(per_peptide(Sv + a * logprior[None, :], vkn)["mrr"].mean()) for a in grid}
alpha = max(val_mrr, key=val_mrr.get)
print("val MRR by prior weight:", {k: round(v, 3) for k, v in val_mrr.items()}, "-> alpha =", alpha, flush=True)

# 2) test sample
pk, kn, is_multi, first, n_multi_all, n_single_all = select(d[d.split == args.split], args.n_multi, args.n_single, rng, known_src)
print(f"{len(pk)} peptides ({is_multi.sum()} multi-allele) x {len(alleles)} alleles", flush=True)
S = score_peptides(net, DS, pk, first)
w_multi = n_multi_all / (n_multi_all + n_single_all)  # true multi-allele share in the split
methods = {"model": S, "model+prior": S + alpha * logprior[None, :],
           "freq_prior": np.tile(logprior, (len(pk), 1)), "random": rng.rand(*S.shape)}
pp = {m: per_peptide(M, kn) for m, M in methods.items()}
mets = list(pp["model"].keys())

bi = np.where(is_multi)[0]; si = np.where(~is_multi)[0]
boots = []
for _ in range(args.n_boot):
    b = np.concatenate([rng.choice(bi, len(bi)), rng.choice(si, len(si))])
    boots.append(b)

def stat(m, met, idx_fn):  # idx_fn picks the subset; 'weighted' mixes strata by true share
    return None

def val(m, met, b, grp):
    x = pp[m][met]
    if grp == "multi": return x[b[:len(bi)]].mean()
    if grp == "single": return x[b[len(bi):]].mean()
    return w_multi * x[b[:len(bi)]].mean() + (1 - w_multi) * x[b[len(bi):]].mean()

res = {"tag": args.tag, "n_alleles": len(alleles), "alpha": alpha, "val_mrr_by_alpha": val_mrr,
       "multi_share_in_split": w_multi, "n_boot": args.n_boot, "results": {}}
lines = []
for grp, label in [("weighted", "weighted by true mix"), ("multi", "multi-allele"), ("single", "single-allele")]:
    for m in methods:
        r = {}
        for met in mets:
            v = np.array([val(m, met, b, grp) for b in boots])
            r[met] = {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
        res["results"][f"{grp}/{m}"] = r
        lines.append(f"{label:22s} {m:12s} " + "  ".join(f"{k}={r[k]['mean']:.3f} [{r[k]['lo']:.3f},{r[k]['hi']:.3f}]" for k in ["hit@1", "hit@5", "mrr"]))
    for ref in ["freq_prior", "model+prior"]:  # paired difference vs baselines
        for met in ["hit@1", "mrr"]:
            dv = np.array([val("model", met, b, grp) - val(ref, met, b, grp) for b in boots])
            res["results"][f"{grp}/diff_model_minus_{ref}/{met}"] = {"mean": float(dv.mean()), "lo": float(np.percentile(dv, 2.5)), "hi": float(np.percentile(dv, 97.5))}
            lines.append(f"{label:22s} model - {ref:11s} {met}: {dv.mean():+.3f} [{np.percentile(dv,2.5):+.3f},{np.percentile(dv,97.5):+.3f}]")

# per-allele: for peptides known for allele a, is a in the model's top-5?
order = np.argsort(-S, axis=1)[:, :5]
rows = []
for a, j in aidx.items():
    ids = [i for i, k in enumerate(kn) if j in k]
    if ids: rows.append({"allele": a, "n_peptides": len(ids), "top5_hit": float(np.mean([j in order[i] for i in ids])),
                         "train_positives": int(prior[j])})
pd.DataFrame(rows).sort_values("n_peptides", ascending=False).to_csv(f"{args.outdir}/rank_per_allele_{args.tag}.csv", index=False)

json.dump(res, open(f"{args.outdir}/rank_{args.tag}.json", "w"), indent=1)
np.savez_compressed(f"{args.outdir}/rankscores_{args.tag}.npz", S=S, peptides=np.array(pk), alleles=np.array(alleles))
print("\n".join(lines))