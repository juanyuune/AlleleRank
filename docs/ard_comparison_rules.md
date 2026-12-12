# ARDisplay-I comparison: rules fixed before scoring (written 9 December 2026)

Purpose: describe how AlleleRank and ARDisplay-I are compared. Nothing here was chosen after seeing the scores of the 3,000-peptide run. A 100-peptide pilot (scripts/ard_ties.py, ard_ties_mrr.py) was run first, only to check speed and tie structure; it is not reported as a result.

1. Peptides: test peptides of 8-11 residues (ARDisplay-I accepts 8-11 only; 28,117 of 31,959 test peptides), 3,000 drawn at random with a fixed seed. 12-15-mers are excluded for both models.
2. Alleles: all 156 alleles of AlleleRank (all 156 are present in the ARDisplay-I allele file; this shows only that the names match).
3. ARDisplay-I score: the "Presentation score" returned by the Hugging Face model ardigen/ardisplay-i, release v1.0.0, downloaded 9 December 2026. Alleles are ranked by this score per peptide.
4. Metric: weighted MRR of the best-ranked known allele, true multi-allele share 0.172, known alleles from the whole table, as in the main results (same script and definitions).
5. Ties: ARDisplay-I clips scores at 0.0 (78% of scores in the pilot). The primary value uses the expected reciprocal rank under random tie-breaking. Optimistic (true allele first among ties) and pessimistic (last) values are reported as bounds.
6. AlleleRank: the three seeds of the final model, reported as the three-seed mean and per seed, on the same peptides.
7. Intervals: paired bootstrap resampling source proteins, 2,000 resamples, fixed seed. Intervals omit training-run variation.
8. Reporting: the result is reported whichever model is ahead. No tuning of any model on these peptides.
9. Limits to state in the text: ARDisplay-I training data are proprietary, so overlap with the test peptides cannot be excluded; only 8-11-mers are compared; a sample of 3,000 peptides, not all.
10. Licence: ARDisplay-I is used under its academic non-commercial licence. Attribution in the text: "Ardigen ARDisplay-I", version v1.0.0, https://huggingface.co/ardigen/ardisplay-i, with a citation to the published paper. The model is not included in the repository.
11. NetMHCpan-4.2 was not compared; its licence requires written consent to publish benchmark results.

12. Sample: results/ard_sample.csv (columns idx, pep, len, n_known), drawn with numpy default_rng(seed 20261209) without replacement, sorted by index, from the 28,117 test peptides of 8-11 residues; script scripts/ard_make_sample.py (the file is not tracked because it lists MUNIS test peptides; the script regenerates it from `results/final/testall_full_noflank_rank_s0.npz`).
