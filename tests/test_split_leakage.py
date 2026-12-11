"""Leakage check on the protein-disjoint split. Runs only if derived/el_train_dedup_split.csv has been regenerated
(python scripts/build_splits.py), because that table (about 241 MB) is not in the repository."""
from pathlib import Path
import pytest

pd = pytest.importorskip("pandas")
F = Path(__file__).resolve().parent.parent / "derived" / "el_train_dedup_split.csv"
pytestmark = pytest.mark.skipif(not F.exists(), reason="derived/el_train_dedup_split.csv not present")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(F, usecols=["mhc", "pep", "prot", "split"], keep_default_na=False)


def test_split_names(df):
    assert set(df.split) == {"train", "val", "test"}


def test_proteins_disjoint(df):
    p = {s: set(df.prot[df.split == s]) - {""} for s in ("train", "val", "test")}
    assert not (p["train"] & p["val"]) and not (p["train"] & p["test"]) and not (p["val"] & p["test"])


def test_no_peptide_in_train_and_heldout(df):
    tr = set(df.pep[df.split == "train"])
    assert not (tr & set(df.pep[df.split != "train"]))


def test_no_duplicate_allele_peptide_rows(df):
    assert not df.duplicated(["mhc", "pep"]).any()
