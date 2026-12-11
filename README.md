# AlleleRank

Peptide-to-allele ranking for HLA class I. Given one peptide, the model ranks 156 HLA class I alleles by how likely each
is to present it. Code, derived tables and small result files for the manuscript

> *AlleleRank: peptide-to-allele ranking for HLA class I, where a ranking loss learns allele information without a count prior*
> (Bioinformatics Advances submission; see `CITATION.cff`).

**Model weights and score files:** archived on Zenodo, https://doi.org/10.5281/zenodo.25011536 (18 files, MIT licence); see `data/README_data.md`.

## What is in this repository
| Folder | Content |
|---|---|
| `scripts/` | Pipeline and analysis scripts. File names are the ones cited in the manuscript. |
| `scripts/supplementary/` | Scripts behind the supplementary tables. |
| `scripts/audit/` | Checks that trace individual manuscript numbers to saved files. |
| `munis_code/` | Sequence helper (`seqs.py`) from the MUNIS code (MIT, Copyright (c) 2024 Jeremy Wohlwend); the only file of it that the scripts use. Licence in `munis_code/LICENSE`. |
| `derived/` | Small derived tables (T-cell test peptides and pairs, supertype panel, NetMHCpan subset lists). |
| `results/` | Small result files that individual manuscript numbers were read from. |
| `docs/` | Protocol notes, including the ARDisplay-I comparison rules. |
| `tests/` | `pytest` checks (see below). |
| `requirements/` | Package versions of the three environments used. |

Not in the repository (too large, or third-party): the source tables, model weights and per-peptide score files.
See `data/README_data.md` for how to obtain or regenerate them.

## Environments
Three Python 3.11 environments were used. They are separate because their dependencies conflict.

| Environment | Used for | Key packages (as installed) |
|---|---|---|
| training (conda `pytorch-env`) | training, scoring, all analyses | torch 2.13.0 (CUDA 13.0), fair-esm 2.0.1, transformers 4.48.1, numpy 2.0.2, pandas 2.3.3, scikit-learn 1.9.0, scipy 1.17.1 |
| MHCflurry (`envs/mhcf`) | `score_test_mhcflurry.py`, `tcell_mhcflurry.py` | mhcflurry 2.5.31, torch 2.15.0, numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.17.1 |
| ARDisplay-I (`ard`) | `ard_run.py` | torch 1.13.1+cpu, transformers 4.30.1, numpy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.17.1, mhcflurry 2.0.4 |

Hardware for the reported runs: one NVIDIA GeForce RTX 5070 (12 GB).
Scripts expect to be run from the repository root and use repo-relative paths.

## Reproducing the tables and figures
See `REPRODUCE.md` (table or figure -> script -> inputs -> output).

## Randomness
Training scripts take `--seed` (`torch.manual_seed` and `random_state` for data sampling). Bootstrap scripts use fixed
`numpy` generators (seeds are stated in each script). GPU kernels can be non-deterministic, so a re-run of one training
seed may differ from the saved result in the last digits; the manuscript reports three seeds for AlleleRank.

## Third-party software and data
* **ARDisplay-I** (Ardigen, version 1.0.0, https://huggingface.co/ardigen/ardisplay-i) was used under its academic,
  non-commercial licence. It is **not** redistributed here; obtain it from the source above. Data generated with it
  carry this attribution.
* **MUNIS** data (Mendeley Data, doi 10.17632/5w2zg5jn27.1) and **IEDB** data (doi 10.1093/nar/gkae1092, downloaded
  18 November 2026) are CC BY 4.0 according to the manuscript's reading of their pages; please cite the originals.
* **MHCflurry**, **ESM-2** (fair-esm) and **Ankh** keep their own licences.

## Tests
```bash
pip install pytest pandas
pytest -q tests          # integrity checks; the split-leakage test runs only if derived/el_train_dedup_split.csv exists
```

## Licence
MIT for the code in this repository (`LICENSE`); `munis_code/` keeps its own MIT notice. The MIT licence does not cover third-party software or data, which keep their own licences. ARDisplay-I (Ardigen S.A.) is available only for non-commercial use by members of publicly funded academic, education or research institutions and is not redistributed here, so Table 7 can be reproduced only by someone entitled to use it.

## Citation
See `CITATION.cff`.
