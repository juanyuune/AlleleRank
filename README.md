# AlleleRank

Peptide-to-allele ranking for HLA class I. Given one peptide, the model ranks 156 HLA class I alleles by how likely each is to present it. Code, derived tables and small result files for the manuscript:

> *AlleleRank: peptide-to-allele ranking for HLA class I, where a ranking loss learns allele information without a count prior*
> (Bioinformatics Advances submission; see `CITATION.cff`).

**Model weights and score files:** archived on Zenodo, https://doi.org/10.5281/zenodo.25011536 (18 files, MIT licence).

## Install and test
Python 3.11. Scripts are run from the repository root and use repo-relative paths.

```bash
pip install pytest pandas
pytest -q tests     # integrity checks; the split-leakage test runs only if derived/el_train_dedup_split.csv exists
```
Options of the ranking script: `python scripts/rank_alleles.py --help` (needs `--tag`, the model tag). Package versions of the three environments used, hardware and randomness notes: `docs/ENVIRONMENTS.md`.

## Contents
| Folder | Content |
|---|---|
| `scripts/` | Pipeline and analysis scripts (file names as cited in the manuscript); `supplementary/` and `audit/` hold the supplementary-table scripts and the number checks. |
| `run/` | Numbered shell scripts for the full pipeline. |
| `derived/`, `results/` | Small derived tables and result files that manuscript numbers were read from. |
| `munis_code/` | `seqs.py` from the MUNIS code (MIT, Copyright (c) 2024 Jeremy Wohlwend), with its licence. |
| `docs/`, `tests/`, `requirements/` | Protocol notes, `pytest` checks, package versions. |

Not in the repository (too large or third-party): the source tables, model weights and per-peptide score files.

## Reproducing the tables and figures
`REPRODUCE.md` maps each table or figure to its script, inputs and output. Data sources and how to obtain them: `data/README_data.md`.

## Licence and third-party components
MIT for the code (`LICENSE`); `munis_code/` keeps its own MIT notice. MUNIS, IEDB, ARDisplay-I, MHCflurry, ESM-2 and Ankh keep their own licences; details in `docs/ENVIRONMENTS.md`. ARDisplay-I is not redistributed.

## Citation
See `CITATION.cff`.
