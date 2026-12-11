"""Release gate: fails while placeholders remain. Run before tagging a release (`pytest tests/test_release_gate.py`)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAT = re.compile(r"\[CITE|TODO before release|the user's|TODO: add the manuscript DOI|TODO: record SHA-256")


def test_no_release_placeholders():
    hits = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".cff", ".txt"} and ".git" not in p.parts and p.name not in {"test_release_gate.py", "RELEASE_CHECKLIST.md"}:
            for i, l in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                if PAT.search(l):
                    hits.append(f"{p.relative_to(ROOT)}:{i}")
    assert not hits, "placeholders left: " + ", ".join(hits)
