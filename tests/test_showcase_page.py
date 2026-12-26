"""The published page must be the one its results produce."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "showcase"))
import page                                                                     # noqa: E402


def test_the_page_is_up_to_date_with_the_results():
    assert (ROOT / "showcase/site/index.html").read_text() == page.PAGE


def test_every_example_found_the_right_font_and_read_the_text():
    shown = [r for r in page.R.values() if "true" in r]
    assert len(shown) == 8
    for r in shown:
        assert r["font"].lower().replace(" ", "") == r["true"] and r["read"] >= 99
