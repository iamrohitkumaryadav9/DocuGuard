import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))


def test_readme_tables_match_the_result_files():
    import make_report
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert make_report.fill(text) == text, "run: python benchmarks/make_report.py"
