"""POST HOC (13 December 2026). Do the test results depend on test peptides whose source protein has a homologue among the
training source proteins?

Protocol, fixed before any result was seen:
  * proteins: the HLA-positive source proteins of the train and test splits, one sequence per base accession (base accession as in
    post_accession_overlap.py; sequences from fetch_source_sequences.py, which represents isoforms and versions by the canonical
    or latest sequence).
  * clustering: CD-HIT on all these sequences together, at three identity thresholds fixed in advance:
        90% (-c 0.9 -n 5), 50% (-c 0.5 -n 3), 40% (-c 0.4 -n 2; 40% is the lowest CD-HIT supports for proteins).
  * a test source protein 'has a homologue' if its cluster contains at least one training source protein (a protein whose base
    accession is also a training base accession counts, as in the accession check).
  * test peptides are classed by their source protein (the most frequent one, as in _common.Test): has a homologue / has no
    homologue / no sequence available. Peptides without a sequence are left out of both groups and reported.
  * metric: weighted MRR (multi-allele share fixed at the test-set value, source-protein cluster bootstrap) for AlleleRank (mean of
    the seeds) and the count prior, for the peptides with a sequence, and for each of the two groups.
  * nothing is retrained and no threshold is changed after seeing results.
Caveats stated in the output: training proteins without a sequence cannot reveal a homologue, which biases the 'no homologue' group
towards looking cleaner; check the coverage lines.

  python scripts/post_hoc/post_homology_cdhit.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      | tee results/final/post_homology_cdhit.txt
Check the CD-HIT options with `cd-hit -h` for the installed version before the first run.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--fasta", default="derived/source_proteins.fasta")
ap.add_argument("--cdhit", default=shutil.which("cd-hit") or "cd-hit")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

UNIPROT = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
THRESHOLDS = [(0.9, 5), (0.5, 3), (0.4, 2)]


def base(x):
    x = re.sub(r"\.\d+$", "", str(x))
    m = re.match(r"^(.*)-\d+$", x)
    if m and UNIPROT.match(m.group(1)):
        x = m.group(1)
    return x


def read_fasta(path):
    seqs, cur = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            cur = line[1:].split()[0]; seqs[cur] = []
        elif cur and line:
            seqs[cur].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def parse_clstr(text):
    """cd-hit .clstr text -> {name: cluster index}. Names are the FASTA names (no spaces), as written by -d 0."""
    out, cid = {}, -1
    for line in text.splitlines():
        if line.startswith(">Cluster"):
            cid += 1
        else:
            m = re.search(r">(\S+?)\.\.\.", line)
            if m:
                out[m.group(1)] = cid
    return out


T = Test(a.tags, a.outdir, a.data, a.seed, a.boot)
d = T.d
tr_base = {base(x) for x in d[(d.split == "train") & (d.label == 1)].prot.dropna()}
te_base = {base(x) for x in d[(d.split == "test") & (d.label == 1)].prot.dropna()}
seqs = read_fasta(a.fasta)
use = {k: v for k, v in seqs.items() if k in tr_base | te_base and v}
print(f"sequences: train proteins {len(tr_base & set(use))}/{len(tr_base)} ({100 * len(tr_base & set(use)) / len(tr_base):.1f}%), "
      f"test proteins {len(te_base & set(use))}/{len(te_base)} ({100 * len(te_base & set(use)) / len(te_base):.1f}%)")
pb = np.array([base(p) for p in T.prot])
has_seq = np.array([b in use for b in pb])
print(f"test peptides with a sequence for their source protein: {int(has_seq.sum())} of {T.n} ({100 * has_seq.mean():.1f}%)")
M, P = T.model["mrr"], T.prior["mrr"]


def row(lab, m):
    if m.sum() < 30:
        print(f"  {lab:34s} n {int(m.sum()):6d}  too few"); return
    print(f"  {lab:34s} n {int(m.sum()):6d}  multi-allele share {T.multi[m].mean():.3f}  AlleleRank {T.fmt(M, m)}  "
          f"count prior {T.fmt(P, m)}  diff {T.fmt(M - P, m, signed=True)}")


print("\nweighted MRR (multi-allele share fixed at the test-set value; source-protein cluster bootstrap)")
print("peptides with a sequence, all"); row("all with a sequence", has_seq)
tmp = tempfile.mkdtemp()
fa = os.path.join(tmp, "all.fasta")
with open(fa, "w") as f:
    for k, v in use.items():
        f.write(f">{k}\n{v}\n")
for c, n in THRESHOLDS:
    out = os.path.join(tmp, f"c{c}")
    cmd = [a.cdhit, "-i", fa, "-o", out, "-c", str(c), "-n", str(n), "-d", "0", "-T", "0", "-M", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"cd-hit failed for -c {c}: {r.stderr[:300]} {r.stdout[-300:]}")
    cl = parse_clstr(open(out + ".clstr").read())
    if len(cl) != len(use):
        sys.exit(f"cluster file lists {len(cl)} names for {len(use)} sequences; check the .clstr parsing")
    has_train = {}
    for name, cid in cl.items():
        if name in tr_base:
            has_train[cid] = True
    hom = np.array([has_seq[i] and has_train.get(cl[pb[i]], False) for i in range(T.n)])
    nohom = has_seq & ~hom
    nclust = len(set(cl.values()))
    print(f"\nthreshold {int(c * 100)}% identity ({nclust} clusters): test source proteins with a homologue in training "
          f"{len({b for b, h in zip(pb, hom) if h})}, without {len({b for b, h in zip(pb, nohom) if h})}")
    row("has a homologue in training", hom)
    row("no homologue in training", nohom)
print("\nPOST HOC. The split itself is unchanged and nothing was retrained. Isoforms and versions are represented by one sequence,")
print("proteins without a sequence are left out, and training proteins without a sequence cannot reveal a homologue, so the")
print("'no homologue' groups may still contain peptides with a homologue. CD-HIT below about 50% identity is approximate.")
shutil.rmtree(tmp, ignore_errors=True)
