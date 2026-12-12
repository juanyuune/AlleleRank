# post_hoc: analyses added after the test split was scored (11 December 2026)

CPU only. Nothing is re-trained or re-scored. Run from the repository root; the score files `results/final/testall_*.npz` come from the
Zenodo deposit (doi 10.5281/zenodo.25011536) and `derived/el_train_dedup_split.csv` from `scripts/build_splits.py`.
First tested on synthetic data. `post_mhcflurry_heldout.py`, `post_multiallele_sensitivity.py` and `post_similarity_extended.py` were then run on the real files (11-12 December 2026); `post_tcell_antigen_cluster.py` was run on 12 December 2026 with columns 21 (parent protein) and 23 (source organism). `post_accession_overlap.py`, `fetch_source_sequences.py` and `post_homology_cdhit.py` were run on 13 December 2026 (sequences downloaded from UniProt and NCBI on that date; CD-HIT 4.8.1). Run the printed checks first and compare them with the manuscript.

| Script | Question | Checks it prints (must match the manuscript) |
|---|---|---|
| `post_mhcflurry_heldout.py` | AlleleRank vs MHCflurry on test peptides outside MHCflurry's training data | 83.0% of test peptides, 80.7% of pairs (32,028 of 39,694), 89.9% of peptides with the other tables (88.1% of pairs in scripts/mhcflurry_overlap.py) |
| `post_similarity_extended.py` | MRR by distance to the nearest training peptide beyond 2 substitutions; nested peptides | 982 / 2,644 / 28,333 at distance 1 / 2 / > 2; 0 exact matches |
| `post_multiallele_sensitivity.py` | headline MRR without the least certain multi-allele labels | 1,624 cross-locus test peptides (Table 6) |
| `post_accession_overlap.py` | MRR for test peptides whose source protein shares a base accession (version or isoform suffix removed) with a training protein | 0 exact accession overlap; 556 of 5,426 test source proteins; 4,778 of 31,959 test peptides |
| `fetch_source_sequences.py` | downloads the sequences of the HLA-positive training and test source proteins from UniProt and NCBI, one per base accession (input to the CD-HIT check; the FASTA is not committed) | train proteins 43996/45466 (96.8%), test proteins 5236/5420 (96.6%) |
| `post_homology_cdhit.py` | MRR for test peptides whose source protein has, or has no, training homologue in CD-HIT clusters at 90%, 50% and 40% identity | 31352 of 31959 test peptides classed (98.1%); test source proteins with a homologue 3251 / 4648 / 4797 at 90 / 50 / 40% |
| `post_tcell_antigen_cluster.py` | T-cell intervals that resample antigens | step 1 lists candidate columns; you choose |

Label every result "post hoc" in the Supplementary Methods with the run date. Do not change any model setting because of them.
