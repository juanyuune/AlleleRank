# Environments, randomness and third-party components

## Environments
Three Python 3.11 environments were used. They are separate because their dependencies conflict.

| Environment | Used for | Key packages (as installed) |
|---|---|---|
| training (conda `pytorch-env`) | training, scoring, all analyses | torch 2.13.0 (CUDA 13.0), fair-esm 2.0.1, transformers 4.48.1, numpy 2.0.2, pandas 2.3.3, scikit-learn 1.9.0, scipy 1.17.1 |
| MHCflurry (`envs/mhcf`) | `score_test_mhcflurry.py`, `tcell_mhcflurry.py` | mhcflurry 2.5.31, torch 2.15.0, numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.17.1 |
| ARDisplay-I (`ard`) | `ard_run.py` | torch 1.13.1+cpu, transformers 4.30.1, numpy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.17.1, mhcflurry 2.0.4 |

Hardware for the reported runs: one NVIDIA GeForce RTX 5070 (12 GB).
Scripts expect to be run from the repository root and use repo-relative paths.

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

## Licence notes
MIT for the code in this repository (`LICENSE`); `munis_code/` keeps its own MIT notice. The MIT licence does not cover third-party software or data, which keep their own licences. ARDisplay-I (Ardigen S.A.) is available only for non-commercial use by members of publicly funded academic, education or research institutions and is not redistributed here, so Table 7 can be reproduced only by someone entitled to use it.
