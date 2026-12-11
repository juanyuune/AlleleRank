# Release checklist (delete when done)
- [ ] MCNN reference added to `scripts/train_mcnn.py` header (placeholder `TODO before release`).
- [ ] `munis_code/LICENSE` compared with the upstream release (doi 10.5281/zenodo.14219509).
- [x] `requirements/*.txt` created from the import scan (the full freezes are lock files only).
- [ ] Commands filled in `REPRODUCE.md`; every `inferred` row confirmed by the authors.
- [x] Weights and score files deposited (Zenodo, doi 10.5281/zenodo.25011536) and the DOI added to `data/README_data.md`; the manuscript wording is still to be updated.
- [ ] Clean-clone test: fresh clone, fresh environment, run `pytest -q tests` and one table end to end.
- [ ] `pytest tests/test_release_gate.py` passes.
- [ ] Manuscript "Data and code availability" updated with the final URL, licence and DOI.
