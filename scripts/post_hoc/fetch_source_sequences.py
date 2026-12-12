"""Download the sequences of the HLA-positive source proteins of the train and test splits (needed for post_homology_cdhit.py).

NETWORK SCRIPT. Run it where you have internet (for example in WSL). It changes no result file; it writes
  derived/source_proteins.fasta             one record per base accession (header = the base accession)
  derived/source_proteins_unresolved.txt    base accessions that could not be fetched, with the reason
Base accession = the accession without a trailing '.<digits>' and, for UniProt-style names, without a trailing '-<digits>'
(the same definition as post_accession_overlap.py). So an isoform or version of a protein is represented by the sequence of
the canonical UniProt entry or of the latest NCBI version; this is an approximation and is stated as such in the manuscript.

Routes (documentation read 13 December 2026; limits come from secondary sources, so test with --limit first):
  UniProt-style accessions : https://rest.uniprot.org/uniprotkb/accessions?accessions=A,B,...&format=fasta  (batches of 100)
  other NCBI-style (NP_, XP_, YP_, GenBank protein IDs) : NCBI E-utilities efetch, db=protein, rettype=fasta (batches of 200,
                             at most 3 requests per second without an API key; give --email as NCBI asks)
  anything else (for example PDB IDs) is not fetched and is listed as unresolved.

  python scripts/post_hoc/fetch_source_sequences.py --limit 200      # dry run on 200 random accessions, check the coverage line
  python scripts/post_hoc/fetch_source_sequences.py --email you@example.org
Safe to stop and restart: accessions already in the FASTA file are skipped.
"""
import argparse, os, re, sys, time
import urllib.parse, urllib.request
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--out", default="derived/source_proteins.fasta")
ap.add_argument("--unresolved", default="derived/source_proteins_unresolved.txt")
ap.add_argument("--email", default="")
ap.add_argument("--limit", type=int, default=0, help="a random sample of N accessions (dry run)")
a = ap.parse_args()

UNIPROT = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
NCBI = re.compile(r"^(?:[NXY]P_\d+|[A-Z]{3}\d{5,7})$")


def base(x):
    x = re.sub(r"\.\d+$", "", str(x))
    m = re.match(r"^(.*)-\d+$", x)
    if m and UNIPROT.match(m.group(1)):
        x = m.group(1)
    return x


def get(url, data=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "AlleleRank-homology-check/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            err = e
            time.sleep(2 * (k + 1))
    print("  request failed:", repr(err)[:200], file=sys.stderr)
    return None


def parse_fasta(txt):
    out = {}
    for rec in txt.split("\n>"):
        rec = rec.lstrip(">").strip()
        if not rec:
            continue
        head, _, seq = rec.partition("\n")
        out[head] = re.sub(r"\s+", "", seq)
    return out


d = pd.read_csv(a.data, usecols=["prot", "label", "is_hla", "split"], keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).str.lower().isin(["true", "1"])
p = d[(d.label == 1) & d.is_hla & d.prot.notna() & d.split.isin(["train", "test"])]
bases = sorted({base(x) for x in p.prot})
if a.limit:
    import random
    bases = sorted(random.Random(0).sample(bases, min(a.limit, len(bases))))   # random, so the dry run shows the real mix
print(f"{len(bases)} base accessions to fetch (train and test HLA-positive source proteins)")

have = set()
if os.path.exists(a.out):
    for line in open(a.out):
        if line.startswith(">"):
            have.add(line[1:].strip())
todo = [b for b in bases if b not in have]
print(f"{len(have)} already in {a.out}; {len(todo)} to do")
unres = {}
uni = [b for b in todo if UNIPROT.match(b)]
ncb = [b for b in todo if not UNIPROT.match(b) and NCBI.match(b)]
for b in todo:
    if not UNIPROT.match(b) and not NCBI.match(b):
        unres[b] = "not a UniProt or NCBI accession pattern"
print(f"UniProt-style {len(uni)}, NCBI-style {len(ncb)}, other {len(unres)}")
fh = open(a.out, "a")


def write(acc, seq):
    fh.write(f">{acc}\n{seq}\n")
    fh.flush()


for i in range(0, len(uni), 100):
    chunk = uni[i:i + 100]
    txt = get("https://rest.uniprot.org/uniprotkb/accessions?" + urllib.parse.urlencode({"accessions": ",".join(chunk), "format": "fasta"}))
    got = set()
    if txt:
        for head, seq in parse_fasta(txt).items():
            parts = head.split("|")
            acc = parts[1] if len(parts) > 2 else head.split()[0]
            if acc in chunk and acc not in got:
                write(acc, seq); got.add(acc)
    for b in chunk:
        if b not in got:
            unres[b] = "UniProt returned no entry under this accession (obsolete, merged or request failed)"
    if (i // 100) % 20 == 0:
        print(f"  UniProt {i + len(chunk)}/{len(uni)}")
    time.sleep(0.3)

for i in range(0, len(ncb), 200):
    chunk = ncb[i:i + 200]
    q = {"db": "protein", "id": ",".join(chunk), "rettype": "fasta", "retmode": "text", "tool": "AlleleRank"}
    if a.email:
        q["email"] = a.email
    txt = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", data=urllib.parse.urlencode(q).encode())
    got = set()
    if txt:
        for head, seq in parse_fasta(txt).items():
            acc = base(head.split()[0])
            if acc in chunk and acc not in got:
                write(acc, seq); got.add(acc)
    for b in chunk:
        if b not in got:
            unres[b] = "NCBI returned no record under this accession (replaced, suppressed or request failed)"
    if (i // 200) % 10 == 0:
        print(f"  NCBI {i + len(chunk)}/{len(ncb)}")
    time.sleep(0.4)
fh.close()

with open(a.unresolved, "w") as f:
    for b, r in sorted(unres.items()):
        f.write(f"{b}\t{r}\n")
have = {l[1:].strip() for l in open(a.out) if l.startswith(">")}
tr = {base(x) for x in p[p.split == "train"].prot}
te = {base(x) for x in p[p.split == "test"].prot}
if a.limit:
    tr, te = tr & set(bases), te & set(bases)
print(f"\ncoverage: train proteins {len(tr & have)}/{len(tr)} ({100 * len(tr & have) / max(len(tr), 1):.1f}%); "
      f"test proteins {len(te & have)}/{len(te)} ({100 * len(te & have) / max(len(te), 1):.1f}%)")
print(f"unresolved written to {a.unresolved}: {len(unres)} in this run")
