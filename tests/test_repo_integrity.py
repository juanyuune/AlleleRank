"""Integrity checks that need only the repository contents (no data, no GPU)."""
import ast, py_compile, re
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted(p for p in ROOT.glob("scripts/**/*.py")) + sorted(ROOT.glob("munis_code/*.py"))
IDS = [str(p.relative_to(ROOT)) for p in SCRIPTS]


@pytest.mark.parametrize("path", SCRIPTS, ids=IDS)
def test_compiles(path, tmp_path):
    py_compile.compile(str(path), cfile=str(tmp_path / "x.pyc"), doraise=True)


@pytest.mark.parametrize("path", [p for p in SCRIPTS if p.parent.name != "munis_code"], ids=[i for i in IDS if not i.startswith("munis")])
def test_has_docstring(path):
    assert ast.get_docstring(ast.parse(path.read_text())), f"{path.name} has no module docstring"


@pytest.mark.parametrize("path", SCRIPTS, ids=IDS)
def test_no_machine_paths(path):
    bad = re.findall(r"/srv/|/root/|/home/|[A-Z]:\\\\", path.read_text())
    assert not bad, f"hard-coded machine path in {path.name}: {set(bad)}"


def test_cross_references_exist():
    missing = set()
    for p in SCRIPTS:
        for ref in re.findall(r"(?:scripts|munis_code)/[A-Za-z0-9_/]+\.py", p.read_text()):
            if not (ROOT / ref).exists():
                missing.add((p.name, ref))
    assert not missing, f"scripts refer to files that are not in the repository: {sorted(missing)}"


def test_licences_present():
    assert (ROOT / "LICENSE").exists() and (ROOT / "munis_code" / "LICENSE").exists()


def test_no_large_files():
    big = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.stat().st_size > 20 * 2**20]
    assert not big, f"files over 20 MB must go to the data deposit: {big}"


def test_third_party_software_not_committed():
    assert not (ROOT / "tools").exists() and not (ROOT / "ardisplay-i").exists()
