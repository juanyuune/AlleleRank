# Reproducing the manuscript numbers

Run every command from the repository root. `Status` says how the link was established:
**stated** = written in the script's docstring; **inferred** = from file names or docstrings, to be confirmed by the authors.
Commands are filled in from the authors' original run scripts (see "Commands" at the end).

`results/rankscores_m500_prot.npz` and `results/ard_sample.csv` list MUNIS test peptides and are not tracked (manuscript Section 3.8). They are outputs of `rank_alleles.py` and `ard_make_sample.py`; run those first, after downloading the MUNIS tables (`data/README_data.md`), before any script that reads them.

| Manuscript item | Script(s) | Main inputs | Main outputs | Status |
|---|---|---|---|---|
| Table 1 splits and counts | `build_splits.py`, `stage12_report.py` | `data/el_train.csv` | `derived/el_train_dedup_split.csv`, `results/splits_report.txt` | build_splits stated; stage12_report inferred |
| Table 2 pair-wise joint model vs baselines | `train_el.py`, `rank_alleles.py`, `audit/table2_cluster_ci_v2.py` | `derived/el_train_dedup_split.csv`, model checkpoint | `results/rank_m500_prot.json`, `results/rankscores_m500_prot.npz`, `results/table2_cluster_ci.csv` | stated (v2 reads the rank files) |
| Table 3 test results, all test peptides | `train_mcnn.py`, `final_train.py`, `rank_test_all.py`, `score_test_pair.py`, `similarity_audit.py`, `score_test_mhcflurry.py`, `mhcflurry_vs_allelerank.py` | split table, trained models | `results/final/*` | inferred |
| Table 4 similarity to training peptides | `similarity_audit.py`, `rank_test_all.py`, `kmer8.py` | split table, saved scores | `results/similarity_audit/`, `results/final/kmer8.txt` | inferred |
| Table 5 IEDB T-cell peptides | `build_tcell_test.py`, `score_tcell.py`, `combine_tcell.py`, `compare_tcell.py`, `tcell_nn_baseline.py`, `tcell_mhcflurry.py` | `data/tcell_full_v3.csv` | `derived/tcell_test_*.csv`, `results/tcell/` | stated (docstrings) |
| Table 6 ranking by locus | `locus_analysis.py` | saved test scores, `derived/tcell_test_pairs.csv` | `results/final/locus_analysis.txt` | stated |
| Supertype analysis (Section 3.5) | `supertype_mrr.py`, `score_test_mhcflurry.py` | `derived/panel_supertypes.csv` | printed | stated |
| Table 7 AlleleRank vs ARDisplay-I | `ard_make_sample.py`, `ard_run.py` (ard env), `ard_score_compare.py`, `ard_tie_check.py` | `docs/ard_comparison_rules.md`, saved scores | `results/ard_*.{csv,npy,json,txt}` | stated (manuscript names these scripts) |
| Table 8 position scan (Section 3.8, post hoc) | `position_scan.py` (run inside the `train_mcnn.py` namespace; see its docstring) | `derived/el_train_dedup_split.csv`, `results/rankscores_m500_prot.npz`, models `full_noflank_rank_s0/s1/s2` | `results/final/posscan_*.npz` (not tracked), `results/final/position_scan_summary.csv` | stated (docstring) |
| Supplementary Table S1 (full-data models, seeds 0-2) | `tune_pair_prior.py`, `supplementary/tables11_12_w1.py`, `supplementary/weighted_tables.py`, `supplementary/paired_final_v2.py` | score files of the `full_*` models on the validation peptides (`results/final_list0/rescore_pp/`) | printed | inferred (mapped from the caption and the docstrings) |
| Supplementary Table S2 (ranking vs pair-wise loss, five folds) | `run/06_five_fold_comparisons.sh`, `cv_weighted_full.py`, `supplementary/weighted_tables.py`, `supplementary/prior5.py` | `rescore_pp_whole/` files of `s4_h500_f*` and `l_rank_f*` | `results/cv_weighted_S3.csv` (the file keeps its earlier label), printed | cv_weighted_full stated; rest inferred |
| Supplementary Table S3 (architecture search, four stages) | `search.py`, `cv_summary.py`, `audit/s4_*.py` | per-fold run files in `results/search/` | printed | inferred; every value of the table was checked on 13 December 2026 against `results/search/parameter_report.md` and `results_mcnn_all.csv` in the authors' work folder (not in this repository); the script that wrote the report was not identified |
| Supplementary Table S4 (backbones, folds 0 and 1) | `run/05_plm_comparison.sh`, `run/06_five_fold_comparisons.sh`, `cv_weighted_full.py` | `rescore_pp_whole/` files of `l_rank`, `nomcnn_rank`, `r8_rank_esmrand`, `e35_rank`, `fz8_rank`, `fz35_rank`, `fzank_rank` | `results/cv_weighted_S4.csv` | cv_weighted_full stated; rest inferred; the MRR and MRR + prior columns were checked against `results/cv_weighted_S4.csv` on 13 December 2026 |
| Plain head vs MCNN head, five folds (table not identified) | `supplementary/plain5.py` | `rescore_pp_whole/nomcnn_rank_f*` and `l_rank_f*` | printed | inferred |
| Counts quoted in the text | `overlap_check.py` (IEDB overlap), `multi_check.py` (multi-allele counts), `tcell_restriction_check.py` (restriction counts) | `data/*.csv` | printed | stated |

## Commands
Training commands are in `run/` (portable copies of the authors' original run scripts; see `run/README.md`):

| Step | Script | Produces |
|---|---|---|
| splits | `run/01_build_splits.sh` | `derived/el_train_dedup_split.csv`, `results/splits_report.txt` |
| pair-wise joint model (Table 2) | `run/02_train_joint_model.sh`, then `scripts/rank_alleles.py` | `results/model_m500_prot.pt`, `results/rank_m500_prot.json`, `results/rankscores_m500_prot.npz` |
| final models (Table 3 and later) | `run/03_train_final_models.sh` | tags `full_noflank_rank_s{0,1,2}` (AlleleRank) and `full_pair_s{0,1,2}` (pair-wise loss) in `results/final/` |
| hyperparameter search | `run/04_hyperparameter_search.sh` | `results/search/` |
| frozen language models | `run/05_plm_comparison.sh` | `results/plm/` |

Scoring and analysis scripts take their inputs from these outputs; each script's docstring and `--help` give the arguments.
Further commands, rebuilt from the arguments saved in each run's `run_<tag>.json` and from the docstring of `rank_test_all.py`:

| Step | Script | Produces |
|---|---|---|
| five-fold baseline, ranking loss and ablations | `run/06_five_fold_comparisons.sh` | `results/search/`, `results/loss/`, `results/plm/`, each with `rescore_pp_whole/` |
| test scoring | `run/07_test_scoring.sh` | `results/final/testall_<tag>.npz`, `results/final/testall_mhcflurry.npz` |

## Figures 3 to 5
The plotting code for Figures 3 to 5 is not included in this repository. The figures show values that are reported elsewhere: in rows of the table above or in the result files named here. This mapping was read from the figure captions and the manuscript text; it has not been traced to plotting code.

| Figure | Values shown | Where the values are |
|---|---|---|
| 3a | Weighted MRR with 95% CIs on all 31,959 test peptides | Table 3 row above |
| 3b | Paired MRR differences, validation and test | Supplementary Table S1 row above; the test comparison in Section 3.2 of the manuscript |
| 4 | Weighted test MRR by distance to the nearest training peptide | Table 4 row above |
| 5 | Test peptides with and without a training homologue (CD-HIT, post hoc) | `scripts/post_hoc/post_homology_cdhit.py`, `results/final/post_homology_cdhit.txt` |

## Notes on Table 7 (ARDisplay-I)
- ARDisplay-I is not part of this repository and is not redistributed. It is licensed by Ardigen S.A. for non-commercial use by members of publicly funded academic, education or research institutions, and the licence forbids passing the software to third parties. Obtain it yourself, accept its licence, and point `ard_run.py --model` at the local copy (default `~/tools/ardisplay-i`).
- `ard_run.py` loads the model with `trust_remote_code=True`, which executes code shipped with the model. Read that code before running it.
- `ard_run.py` reads the allele order of the score columns from `results/final/testall_full_noflank_rank_s0.npz`, the test-scoring output for the model `full_noflank_rank_s0`. That file also holds the MUNIS test peptides, so it is not committed.
- SHA-256 of the `pytorch_model.bin` used for Table 7: `64de8aaea0f76ff4e8fd6a3872f4d331721ff8543ac37e3c56e37e36c47bddd5`.
- `results/ard_scores.npy` (the merged ARDisplay-I scores) is not distributed with this repository; see the licence note above. `ard_run.py --merge` regenerates it after all shards are scored.

## Notes on the re-scoring scripts
- `rank_eval.py` scores validation peptides. A peptide's known alleles are its validation positive HLA labels, excluding peptides that also occur in the test set. It writes `rescore_pp/` and `rescore_rank.csv`, which `paired_final_v2.py`, `tune_pair_prior.py`, `report.py` and the scripts in `scripts/supplementary/` that read `rescore_pp` use for the final models.
- `rank_eval_whole.py` takes a peptide's known alleles from the whole table, any split, and also records the multi-allele share. It writes `rescore_pp_whole/` and `rescore_rank_whole.csv`, which `cv_weighted_full.py`, `cv_prior_effect.py`, `plain5.py` and `prior5.py` read for the five-fold comparisons.
- `rank_test_all.py` scores all 31,959 test peptides and writes `testall_<tag>.npz`; `rank_test.py` summarises those files.
- Test scoring (`rank_test_all.py`) takes a peptide's known alleles from its positive HLA labels in the validation and test splits together.

## Checks made so far

On 11 December 2026 every script file named in this document was confirmed to exist in the repository (file names only). No script was re-run for this check, so the rows marked "inferred" remain unconfirmed until the authors run them.

On 13 December 2026 four items were checked against saved files, without re-running scripts: the split counts of Table 1 against the split report in the authors' work folder (`results/stage12_report.txt`); the plain mean over peptides in Table 5 by reading `combine_tcell.py`; every value of Supplementary Table S3 (see its row); and the MRR columns of Supplementary Table S4 (see its row).

## Where the per-peptide score files live

The repository holds derived tables and summary outputs only. The per-peptide score files (`testall_*.npz`) and the model checkpoints (`model_*.pt`) are in the Zenodo deposit (doi 10.5281/zenodo.25011536). The rescoring tables written by `rank_eval.py` (`rescore_rank.csv`, `rescore_pp/`) are not in the repository or in the deposit; rerun `rank_eval.py` to regenerate them. Scripts that read `results/final/testall_*.npz` need the file from Zenodo placed there first.

`results/final/paired_final.txt` is the paired comparison on a sample of 2,000 validation peptides, in which 14.0% of the peptides have more than one known allele; its means are unweighted. `paired_final_w0172_full_rank.txt` and `paired_final_w0172_full_noflank_rank.txt` repeat the comparison for the full-data models on the same peptides, weighted so that the multi-allele share is 0.172, the share among the test peptides (`paired_final_v2.py --w_multi 0.172`). Their section D MRR differences are the values in Supplementary Table S1.
